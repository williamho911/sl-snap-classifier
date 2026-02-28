"""
Read-only SQL query tool for the analytics agent.

Every agent-generated query is wrapped in a CTE that pre-filters data
using the same WHERE clause logic as CommentRepository.filter_comments(),
ensuring tenant/ACL isolation at the SQL level.
"""

import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import sqlalchemy
from sqlalchemy import create_engine, text
from smolagents import Tool

from core.config import config

logger = logging.getLogger(__name__)

# Statements that must never appear in agent-generated SQL
_FORBIDDEN_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|GRANT|REVOKE|CREATE|EXECUTE|CALL|COPY|DO|LOCK|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)

_MAX_RESULT_ROWS = 1000

# Schema description provided to the agent so it knows what columns are available
COMMENTS_SCHEMA_DESCRIPTION = """\
The `filtered_comments` CTE contains pre-filtered rows from the `comments` table joined with `datasets`.
Available columns:
  - id (UUID): primary key
  - dataset_id (UUID): FK to datasets
  - dataset_name (TEXT): name of the dataset
  - uid (TEXT): unique tracking identifier from original data
  - original_post_title (TEXT)
  - original_sentiment (TEXT): raw sentiment from the source
  - comment_message (TEXT): the full comment text
  - commenter_name (TEXT)
  - comment_date (TIMESTAMP)
  - comment_id (BIGINT)
  - country (TEXT)
  - brand_name (JSONB array): e.g. ["Brand A", "Brand B"]. Use `brand_name::jsonb ?| ARRAY['Brand A']` or `jsonb_array_elements_text(brand_name::jsonb)`.
  - category_classification (JSONB): either an array like [{"category_name": "X", ...}] or object {"category_name": "X", ...}.
    Access: `jsonb_array_elements(category_classification::jsonb)->>'category_name'` for array format.
  - product_classification (JSONB): same structure as category_classification but with "product_name".
    Access: `jsonb_array_elements(product_classification::jsonb)->>'product_name'` for array format.
  - sentiment_classification (JSONB): either an array like [{"main_sentiment": "Positive", "sentiment_score": 0.85, ...}] or object.
    Main sentiment: `COALESCE(sentiment_classification->0->>'main_sentiment', sentiment_classification->>'main_sentiment')`.
    Sentiment score: `COALESCE((sentiment_classification->0->>'sentiment_score')::float, (sentiment_classification->>'sentiment_score')::float)`.
  - row_number (BIGINT)
  - has_error (BOOLEAN): always false in filtered_comments
  - created_at, updated_at (TIMESTAMP)

All queries run against `filtered_comments`, never the raw `comments` table.
The CTE already filters by the user's selected datasets, brands, sentiments, categories, products, and date range.
"""


def _build_sync_database_url() -> str:
    """Build a synchronous (psycopg2) database URL from config."""
    return (
        f"postgresql+psycopg2://{config.DB_USERNAME}:{config.DB_PASSWORD}"
        f"@{config.DB_HOST}:{config.DB_PORT}/{config.DB_DATABASE}"
    )


def _build_cte_sql(filters: Dict[str, Any], tenant_slug: str = "default") -> tuple[str, Dict[str, Any]]:
    """Build the CTE WHERE clause mirroring CommentRepository.filter_comments().

    Returns (cte_sql_fragment, bind_params).
    """
    where_conditions = ["c.has_error = false"]
    params: Dict[str, Any] = {}

    # Tenant isolation — filter via the datasets table (already JOINed in CTE)
    where_conditions.append("d.tenant_slug = :tenant_slug")
    params["tenant_slug"] = tenant_slug

    datasets = filters.get("datasets")
    if datasets:
        where_conditions.append("d.name = ANY(:datasets)")
        params["datasets"] = datasets

    start_date = filters.get("start_date")
    if start_date:
        if isinstance(start_date, str):
            start_date = datetime.fromisoformat(start_date)
        where_conditions.append("c.comment_date >= :start_date")
        params["start_date"] = start_date

    end_date = filters.get("end_date")
    if end_date:
        if isinstance(end_date, str):
            end_date = datetime.fromisoformat(end_date)
        if end_date.hour == 0 and end_date.minute == 0 and end_date.second == 0:
            end_date = end_date.replace(hour=23, minute=59, second=59)
        where_conditions.append("c.comment_date <= :end_date")
        params["end_date"] = end_date

    brands = filters.get("brands")
    if brands:
        where_conditions.append("c.brand_name::jsonb ?| :brands")
        params["brands"] = brands

    sentiments = filters.get("sentiments")
    if sentiments:
        capitalized = [s.capitalize() for s in sentiments]
        where_conditions.append(
            "(COALESCE("
            "c.sentiment_classification->0->>'main_sentiment', "
            "c.sentiment_classification->>'main_sentiment'"
            ") = ANY(:sentiments))"
        )
        params["sentiments"] = capitalized

    categories = filters.get("categories")
    if categories:
        where_conditions.append(
            "("
            "(jsonb_typeof(c.category_classification::jsonb) = 'array' AND EXISTS ("
            "SELECT 1 FROM jsonb_array_elements(c.category_classification::jsonb) AS cat "
            "WHERE cat->>'category_name' = ANY(:categories)"
            ")) OR "
            "(jsonb_typeof(c.category_classification::jsonb) = 'object' AND "
            "c.category_classification->>'category_name' = ANY(:categories))"
            ")"
        )
        params["categories"] = [c.strip() for c in categories]

    products = filters.get("products")
    if products:
        where_conditions.append(
            "("
            "(jsonb_typeof(c.product_classification::jsonb) = 'array' AND EXISTS ("
            "SELECT 1 FROM jsonb_array_elements(c.product_classification::jsonb) AS prod "
            "WHERE prod->>'product_name' = ANY(:products)"
            ")) OR "
            "(jsonb_typeof(c.product_classification::jsonb) = 'object' AND "
            "c.product_classification->>'product_name' = ANY(:products))"
            ")"
        )
        params["products"] = [p.strip() for p in products]

    where_clause = " AND ".join(where_conditions)

    cte_sql = (
        "WITH filtered_comments AS (\n"
        "  SELECT c.*, d.name AS dataset_name\n"
        "  FROM comments c\n"
        "  LEFT JOIN datasets d ON c.dataset_id = d.id\n"
        f"  WHERE {where_clause}\n"
        ")\n"
    )
    return cte_sql, params


class AnalyticsSQLTool(Tool):
    """Execute read-only SQL queries against pre-filtered comment data.

    The query runs inside a CTE that applies the user's active filters
    (datasets, brands, sentiments, categories, products, date range)
    so the agent can only see data the user is allowed to see.
    """

    name = "sql_query"
    description = (
        "Execute a read-only SQL SELECT query against the filtered comments database. "
        "The data is pre-filtered by the user's active filters. "
        "Returns a plain-text string. Format: first line is 'N rows returned:', "
        "second line is comma-separated column headers, remaining lines are "
        "comma-separated values. For a single-value result like COUNT(*), "
        "parse by splitting on newlines and reading the last line.\n\n"
        + COMMENTS_SCHEMA_DESCRIPTION
    )
    inputs = {
        "query": {
            "type": "string",
            "description": (
                "A SQL SELECT query to run against `filtered_comments`. "
                "Must be a SELECT statement only. Example: "
                "`SELECT COUNT(*) AS total FROM filtered_comments`"
            ),
        }
    }
    output_type = "string"

    def __init__(self, filters: Dict[str, Any], engine=None, tenant_slug: str = "default", **kwargs):
        super().__init__(**kwargs)
        self._filters = filters
        self._cte_sql, self._cte_params = _build_cte_sql(filters, tenant_slug)
        self._owns_engine = engine is None
        self._engine = engine or create_engine(
            _build_sync_database_url(),
            pool_size=1,
            max_overflow=0,
            pool_pre_ping=True,
        )
        # Accumulate UIDs seen across all queries for related-data linking
        self._collected_uids: List[str] = []

    def forward(self, query: str) -> str:
        """Execute the agent's SQL query wrapped in the filter CTE."""
        query = query.strip().rstrip(";")

        # Validate: must be a SELECT
        if not query.upper().lstrip().startswith("SELECT"):
            return "Error: Only SELECT queries are allowed."

        if _FORBIDDEN_PATTERN.search(query):
            return "Error: Query contains forbidden statements. Only SELECT is allowed."

        # Enforce LIMIT
        if not re.search(r"\bLIMIT\b", query, re.IGNORECASE):
            query += f" LIMIT {_MAX_RESULT_ROWS}"

        full_sql = self._cte_sql + query

        try:
            with self._engine.connect() as conn:
                # Read-only transaction + timeout
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text("SET statement_timeout = '30s'"))

                result = conn.execute(text(full_sql), self._cte_params)
                columns = list(result.keys())
                rows = result.fetchall()

                if not rows:
                    return "Query returned 0 rows."

                # Collect UIDs if the result contains a uid column
                uid_col_idx = None
                for i, col in enumerate(columns):
                    if col.lower() == "uid":
                        uid_col_idx = i
                        break
                if uid_col_idx is not None:
                    for row in rows:
                        val = row[uid_col_idx]
                        if val is not None:
                            self._collected_uids.append(str(val))

                # Format as readable table string
                lines = [", ".join(columns)]
                for row in rows:
                    lines.append(", ".join(str(v) for v in row))

                return f"{len(rows)} rows returned:\n" + "\n".join(lines)

        except Exception as e:
            error_msg = str(e)
            # Truncate very long error messages
            if len(error_msg) > 500:
                error_msg = error_msg[:500] + "..."
            logger.warning(f"Analytics SQL error: {error_msg}")
            return f"SQL Error: {error_msg}"

    @property
    def collected_uids(self) -> List[str]:
        """Return unique UIDs collected from query results."""
        return list(dict.fromkeys(self._collected_uids))  # dedupe preserving order

    def fetch_sample_uids(self, limit: int = 50) -> List[str]:
        """Fetch sample UIDs from the filtered data for the related-data section."""
        if self._collected_uids:
            return self.collected_uids[:limit]
        # Fallback: run a quick query to grab UIDs from filtered data
        try:
            sample_sql = self._cte_sql + "SELECT uid FROM filtered_comments WHERE uid IS NOT NULL LIMIT :uid_limit"
            params = {**self._cte_params, "uid_limit": limit}
            with self._engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text("SET statement_timeout = '10s'"))
                result = conn.execute(text(sample_sql), params)
                return [str(row[0]) for row in result.fetchall()]
        except Exception as e:
            logger.warning(f"Failed to fetch sample UIDs: {e}")
            return []

    def cleanup(self):
        """Dispose of the engine when done (only if we created it)."""
        if self._engine and self._owns_engine:
            self._engine.dispose()

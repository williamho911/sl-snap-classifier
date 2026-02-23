"""
Read-only SQL query tool for the analytics agent.

Provides two backends:
- **OpenSearch** (primary): Uses the SQL plugin with DSL filters.
- **PostgreSQL** (fallback): Uses SQLAlchemy with a CTE that mirrors
  CommentRepository.filter_comments().

Both expose the same smolagents Tool interface so the agent is unaware
of which backend is active.
"""

import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import create_engine, text
from smolagents import Tool

from core.config import config
from core.services.opensearch_service import get_opensearch_service, OpenSearchService

logger = logging.getLogger(__name__)

# Statements that must never appear in agent-generated SQL
_FORBIDDEN_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|GRANT|REVOKE|CREATE|EXECUTE|CALL|COPY|DO|LOCK|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)

_MAX_RESULT_ROWS = 1000

_DB_ERROR_HINT = (
    " Do not guess or fabricate data — inform the user that data is "
    "temporarily unavailable and suggest trying again shortly."
)

_SYNTAX_ERROR_HINT = (
    " The query uses unsupported SQL syntax. "
    "Retry with standard SQL: use LIKE (not ILIKE), no MATCH...AGAINST, "
    "no CTEs. For case-insensitive search use LOWER(column) LIKE LOWER('%term%')."
)

_CONNECTIVITY_ERROR_HINT = _DB_ERROR_HINT

# ---------------------------------------------------------------------------
# Schema descriptions — the agent sees the one matching the active backend.
# ---------------------------------------------------------------------------

OS_COMMENTS_SCHEMA_DESCRIPTION = """\
The `comments` table contains pre-filtered customer comment data stored in OpenSearch.
Available columns:
  - id (keyword): primary key
  - dataset_name (keyword): name of the dataset
  - uid (keyword): unique tracking identifier
  - original_post_title (text): title of original post
  - comment_message (text): the full comment text
  - commenter_name (keyword)
  - comment_date (date): comment timestamp
  - country (keyword)
  - brand_name (keyword): multi-value keyword field (arrays) — filter with = or IN
  - main_sentiment (keyword): Positive/Negative/Neutral/Mixed — denormalized, use directly
  - main_category (keyword): denormalized category name — use directly
  - main_product (keyword): denormalized product name — use directly
  - original_sentiment (keyword): raw sentiment from the source
  - has_error (boolean): always false in filtered data

Important SQL notes:
  - Text search: use `LIKE '%term%'` — this is the ONLY supported text search syntax
  - For case-insensitive search: `WHERE LOWER(comment_message) LIKE LOWER('%term%')`
  - DO NOT USE: ILIKE (not supported), MATCH...AGAINST (not supported), full-text functions
  - No CTEs (WITH clauses) — not supported by OpenSearch SQL
  - No subqueries — not supported by OpenSearch SQL
  - No JSONB operators — data is denormalized, use main_sentiment/main_category/main_product directly
  - Index name uses backtick quoting: `comments` (automatically rewritten)
  - Supported SQL: SELECT, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, COUNT, SUM, AVG, MIN, MAX, DISTINCT, CASE WHEN, LIKE, LOWER, AND, OR, IN, BETWEEN, IS NULL, IS NOT NULL
  - All filters (datasets, brands, sentiments, categories, products, date range) are pre-applied automatically — do NOT add extra WHERE clauses for them unless you need to sub-filter further.
"""

PG_COMMENTS_SCHEMA_DESCRIPTION = """\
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

# Backward-compatible alias (OpenSearch is the primary backend)
COMMENTS_SCHEMA_DESCRIPTION = OS_COMMENTS_SCHEMA_DESCRIPTION


def _build_dsl_filter(filters: Dict[str, Any]) -> Dict[str, Any]:
    """Build an OpenSearch DSL filter dict from the user's active filters.

    Returns a ``{"bool": {"must": [...]}}`` structure suitable for use as
    the ``filter`` parameter of the OpenSearch SQL plugin, or as a query
    in native search requests.

    This is the OpenSearch equivalent of the old ``_build_cte_sql()`` CTE
    approach — it enforces the same tenant/ACL scoping at the query level.
    """
    must_clauses: List[Dict[str, Any]] = [{"term": {"has_error": False}}]

    datasets = filters.get("datasets")
    if datasets:
        must_clauses.append({"terms": {"dataset_name": datasets}})

    brands = filters.get("brands")
    if brands:
        must_clauses.append({"terms": {"brand_name": brands}})

    sentiments = filters.get("sentiments")
    if sentiments:
        capitalized = [s.capitalize() for s in sentiments]
        must_clauses.append({"terms": {"main_sentiment": capitalized}})

    categories = filters.get("categories")
    if categories:
        must_clauses.append({"terms": {"main_category": categories}})

    products = filters.get("products")
    if products:
        must_clauses.append({"terms": {"main_product": products}})

    # Date range
    date_range: Dict[str, str] = {}
    start_date = filters.get("start_date")
    if start_date:
        date_range["gte"] = str(start_date)
    end_date = filters.get("end_date")
    if end_date:
        date_range["lte"] = str(end_date)
    if date_range:
        must_clauses.append({"range": {"comment_date": date_range}})

    return {"bool": {"must": must_clauses}}


class AnalyticsSQLTool(Tool):
    """Execute read-only SQL queries against pre-filtered comment data.

    The query runs through OpenSearch's SQL plugin with a DSL filter that
    applies the user's active filters (datasets, brands, sentiments,
    categories, products, date range) so the agent can only see data the
    user is allowed to see.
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
                "A SQL SELECT query to run against `comments`. "
                "Must be a SELECT statement only. Example: "
                "`SELECT COUNT(*) AS total FROM comments`"
            ),
        }
    }
    output_type = "string"

    def __init__(self, filters: Dict[str, Any], tenant_slug: str = "default",
                 pg_engine=None, **kwargs):
        super().__init__(**kwargs)
        self._filters = filters
        self._os_service: OpenSearchService = get_opensearch_service()
        self._index_name = self._os_service.get_index_name(tenant_slug)
        self._dsl_filter = _build_dsl_filter(filters)
        # PG fallback for queries that fail OS SQL syntax validation
        self._pg_engine = pg_engine
        if pg_engine is not None:
            self._cte_sql, self._cte_params = _build_cte_sql(filters)
        else:
            self._cte_sql, self._cte_params = None, None
        # Accumulate UIDs seen across all queries for related-data linking
        self._collected_uids: List[str] = []

    def _rewrite_table_name(self, query: str) -> str:
        """Replace table references with the backtick-quoted OpenSearch index name.

        Handles:
          - FROM filtered_comments
          - FROM comments
          - JOIN filtered_comments
          - JOIN comments
        """
        # Backtick-quote the index name for OpenSearch SQL (hyphens in name)
        quoted = f"`{self._index_name}`"
        # Replace FROM/JOIN variants (case-insensitive)
        query = re.sub(
            r"\b(FROM|JOIN)\s+`?filtered_comments`?",
            rf"\1 {quoted}",
            query,
            flags=re.IGNORECASE,
        )
        query = re.sub(
            r"\b(FROM|JOIN)\s+`?comments`?",
            rf"\1 {quoted}",
            query,
            flags=re.IGNORECASE,
        )
        return query

    def forward(self, query: str) -> str:
        """Execute the agent's SQL query with DSL filter applied."""
        query = query.strip().rstrip(";")

        # Validate: must be a SELECT
        if not query.upper().lstrip().startswith("SELECT"):
            return "Error: Only SELECT queries are allowed."

        if _FORBIDDEN_PATTERN.search(query):
            return "Error: Query contains forbidden statements. Only SELECT is allowed."

        # Enforce LIMIT
        if not re.search(r"\bLIMIT\b", query, re.IGNORECASE):
            query += f" LIMIT {_MAX_RESULT_ROWS}"

        # Rewrite table names to use the actual OpenSearch index
        query = self._rewrite_table_name(query)

        try:
            response = self._os_service.client.transport.perform_request(
                "POST",
                "/_plugins/_sql",
                params={"format": "jdbc"},
                body={
                    "query": query,
                    "filter": self._dsl_filter,
                },
            )

            schema = response.get("schema", [])
            datarows = response.get("datarows", [])

            if not datarows:
                return "Query returned 0 rows."

            columns = [col.get("name", f"col_{i}") for i, col in enumerate(schema)]

            # Collect UIDs if the result contains a uid column
            uid_col_idx = None
            for i, col in enumerate(columns):
                if col.lower() == "uid":
                    uid_col_idx = i
                    break
            if uid_col_idx is not None:
                for row in datarows:
                    val = row[uid_col_idx]
                    if val is not None:
                        self._collected_uids.append(str(val))

            # Format as readable table string
            lines = [", ".join(columns)]
            for row in datarows:
                lines.append(", ".join(str(v) for v in row))

            return f"{len(datarows)} rows returned:\n" + "\n".join(lines)

        except Exception as e:
            error_msg = str(e)
            is_syntax_error = any(
                kw in error_msg
                for kw in ("Invalid SQL query", "ParserException", "SqlParseException")
            )
            # Truncate very long error messages
            if len(error_msg) > 500:
                error_msg = error_msg[:500] + "..."
            logger.warning(f"Analytics SQL error: {error_msg}")

            # Try PG fallback for syntax errors
            if is_syntax_error and self._pg_engine is not None:
                pg_result = self._pg_fallback(query)
                if pg_result is not None:
                    return pg_result

            hint = _SYNTAX_ERROR_HINT if is_syntax_error else _CONNECTIVITY_ERROR_HINT
            return f"SQL Error: {error_msg}" + hint

    def _pg_fallback(self, original_query: str) -> Optional[str]:
        """Try to execute the query against PostgreSQL when OS SQL fails."""
        try:
            # Rewrite table name: backtick-quoted index or `comments` → filtered_comments
            pg_query = re.sub(
                r"`[^`]+`",
                "filtered_comments",
                original_query,
            )
            pg_query = re.sub(
                r"\b(FROM|JOIN)\s+comments\b",
                r"\1 filtered_comments",
                pg_query,
                flags=re.IGNORECASE,
            )

            full_sql = self._cte_sql + pg_query
            logger.info("OS SQL failed with syntax error, falling back to PG")

            with self._pg_engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text("SET statement_timeout = '30s'"))
                result = conn.execute(text(full_sql), self._cte_params)
                columns = list(result.keys())
                rows = result.fetchall()

                if not rows:
                    return "Query returned 0 rows."

                # Collect UIDs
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

                lines = [", ".join(columns)]
                for row in rows:
                    lines.append(", ".join(str(v) for v in row))

                return f"{len(rows)} rows returned:\n" + "\n".join(lines)

        except Exception as pg_err:
            logger.warning(f"PG fallback also failed: {pg_err}")
            return None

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
            quoted = f"`{self._index_name}`"
            sample_sql = f"SELECT uid FROM {quoted} WHERE uid IS NOT NULL LIMIT {limit}"
            response = self._os_service.client.transport.perform_request(
                "POST",
                "/_plugins/_sql",
                params={"format": "jdbc"},
                body={
                    "query": sample_sql,
                    "filter": self._dsl_filter,
                },
            )
            datarows = response.get("datarows", [])
            return [str(row[0]) for row in datarows if row[0] is not None]
        except Exception as e:
            logger.warning(f"Failed to fetch sample UIDs: {e}")
            return []

    def cleanup(self):
        """No-op — OpenSearch client is a shared singleton."""
        pass


# ===========================================================================
# PostgreSQL backend (fallback)
# ===========================================================================

def _build_sync_database_url() -> str:
    """Build a synchronous (psycopg2) database URL from config."""
    return (
        f"postgresql+psycopg2://{config.DB_USERNAME}:{config.DB_PASSWORD}"
        f"@{config.DB_HOST}:{config.DB_PORT}/{config.DB_DATABASE}"
    )


def _build_cte_sql(filters: Dict[str, Any]) -> tuple:
    """Build the CTE WHERE clause mirroring CommentRepository.filter_comments().

    Returns ``(cte_sql_fragment, bind_params)``.
    """
    where_conditions = ["c.has_error = false"]
    params: Dict[str, Any] = {}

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
        params["categories"] = categories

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
        params["products"] = products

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


class PGAnalyticsSQLTool(Tool):
    """PostgreSQL fallback: execute read-only SQL against a CTE-filtered view."""

    name = "sql_query"
    description = (
        "Execute a read-only SQL SELECT query against the filtered comments database. "
        "The data is pre-filtered by the user's active filters. "
        "Returns rows as a list of dictionaries.\n\n"
        + PG_COMMENTS_SCHEMA_DESCRIPTION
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

    def __init__(self, filters: Dict[str, Any], engine=None, **kwargs):
        super().__init__(**kwargs)
        self._filters = filters
        self._cte_sql, self._cte_params = _build_cte_sql(filters)
        self._owns_engine = engine is None
        self._engine = engine or create_engine(
            _build_sync_database_url(),
            pool_size=1,
            max_overflow=0,
            pool_pre_ping=True,
        )
        self._collected_uids: List[str] = []

    def forward(self, query: str) -> str:
        """Execute the agent's SQL query wrapped in the filter CTE."""
        query = query.strip().rstrip(";")

        if not query.upper().lstrip().startswith("SELECT"):
            return "Error: Only SELECT queries are allowed."

        if _FORBIDDEN_PATTERN.search(query):
            return "Error: Query contains forbidden statements. Only SELECT is allowed."

        if not re.search(r"\bLIMIT\b", query, re.IGNORECASE):
            query += f" LIMIT {_MAX_RESULT_ROWS}"

        full_sql = self._cte_sql + query

        try:
            with self._engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text("SET statement_timeout = '30s'"))

                result = conn.execute(text(full_sql), self._cte_params)
                columns = list(result.keys())
                rows = result.fetchall()

                if not rows:
                    return "Query returned 0 rows."

                # Collect UIDs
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

                lines = [", ".join(columns)]
                for row in rows:
                    lines.append(", ".join(str(v) for v in row))

                return f"{len(rows)} rows returned:\n" + "\n".join(lines)

        except Exception as e:
            error_msg = str(e)
            if len(error_msg) > 500:
                error_msg = error_msg[:500] + "..."
            logger.warning(f"PG Analytics SQL error: {error_msg}")
            return f"Database connection error: {error_msg}" + _DB_ERROR_HINT

    @property
    def collected_uids(self) -> List[str]:
        return list(dict.fromkeys(self._collected_uids))

    def fetch_sample_uids(self, limit: int = 50) -> List[str]:
        """Fetch sample UIDs from the filtered data."""
        if self._collected_uids:
            return self.collected_uids[:limit]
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

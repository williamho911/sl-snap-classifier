"""
Read-only SQL query tool for the analytics agent.

Uses OpenSearch's SQL plugin with a DSL filter that pre-filters data
using the same logic as the old CTE approach, ensuring tenant/ACL
isolation at the query level.
"""

import logging
import re
from typing import Any, Dict, List

from smolagents import Tool

from core.services.opensearch_service import get_opensearch_service, OpenSearchService

logger = logging.getLogger(__name__)

# Statements that must never appear in agent-generated SQL
_FORBIDDEN_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|GRANT|REVOKE|CREATE|EXECUTE|CALL|COPY|DO|LOCK|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)

_MAX_RESULT_ROWS = 1000

# Schema description provided to the agent so it knows what columns are available
COMMENTS_SCHEMA_DESCRIPTION = """\
The `comments` table contains pre-filtered customer comment data stored in OpenSearch.
Available columns:
  - id (keyword): primary key
  - dataset_name (keyword): name of the dataset
  - uid (keyword): unique tracking identifier
  - original_post_title (text): title of original post — use MATCH() or LIKE for searching
  - comment_message (text): the full comment text — use MATCH() or LIKE for searching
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
  - No CTEs (WITH clauses) — not supported by OpenSearch SQL
  - No JSONB operators — data is denormalized, use main_sentiment/main_category/main_product directly
  - Full-text search: use MATCH(field, 'query'), MATCH_PHRASE(field, 'query'), or LIKE
  - Index name uses backtick quoting: `comments` (automatically rewritten)
  - Standard SQL: SELECT, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, COUNT, SUM, AVG, MIN, MAX, DISTINCT, CASE WHEN
  - All filters (datasets, brands, sentiments, categories, products, date range) are pre-applied automatically — do NOT add extra WHERE clauses for them unless you need to sub-filter further.
"""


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

    def __init__(self, filters: Dict[str, Any], tenant_slug: str = "default", **kwargs):
        super().__init__(**kwargs)
        self._filters = filters
        self._os_service: OpenSearchService = get_opensearch_service()
        self._index_name = self._os_service.get_index_name(tenant_slug)
        self._dsl_filter = _build_dsl_filter(filters)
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

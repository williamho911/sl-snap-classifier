"""
Full-text search tool for the AMA agent.

Searches customer comments by topic using PostgreSQL full-text search,
with ILIKE fallback when full-text returns no results.

Reuses the same CTE filter scoping as AnalyticsSQLTool so the agent
can only see data the user is allowed to see.
"""

import logging
from typing import Any, Dict, List

from sqlalchemy import create_engine, text
from smolagents import Tool

from core.services.analytics.sql_tool import _build_cte_sql, _build_sync_database_url

logger = logging.getLogger(__name__)

_DEFAULT_LIMIT = 50
_MAX_LIMIT = 200

# Column selection for search results — defined at module level so it is
# not recreated on every forward() call.
_SELECT_COLS = (
    "SELECT uid, "
    "COALESCE(sentiment_classification->0->>'main_sentiment', "
    "  sentiment_classification->>'main_sentiment') AS sentiment, "
    "comment_date::date AS date, "
    "LEFT(comment_message, 500) AS comment "
    "FROM filtered_comments "
)


class SearchCommentsTool(Tool):
    """Search customer comments by topic using full-text search.

    Results are scoped by the same CTE filter as the SQL tool, so the
    agent only sees data matching the user's active filters.
    """

    name = "search_comments"
    description = (
        "Search customer comments by topic or keyword. "
        "Uses full-text search to find relevant comments matching a query. "
        "Returns comment UID, sentiment, date, and text. "
        "Use this when you need to read actual customer voices, find themes, "
        "understand 'why' behind numbers, or quote representative comments.\n\n"
        "Parameters:\n"
        "- query: search terms (e.g. 'delivery delays', 'customer service rude')\n"
        "- limit: max comments to return (default 50, max 200)"
    )
    inputs = {
        "query": {
            "type": "string",
            "description": (
                "Search terms to find relevant comments. "
                "Example: 'shipping delays', 'product quality issues'"
            ),
        },
        "limit": {
            "type": "integer",
            "description": (
                "Maximum number of comments to return (default 50, max 200)."
            ),
            "nullable": True,
        },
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
        self._collected_uids: List[str] = []

    def forward(self, query: str, limit: int = None) -> str:
        """Search comments matching the query."""
        if not query or not query.strip():
            return "Error: search query cannot be empty."

        limit = max(1, min(int(limit), _MAX_LIMIT)) if limit and int(limit) > 0 else _DEFAULT_LIMIT
        query = query.strip()

        try:
            with self._engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text("SET statement_timeout = '30s'"))

                # Phase 1: combined full-text (simple config for multilingual)
                # + ILIKE to catch Chinese and partial matches in one pass
                combined_sql = (
                    self._cte_sql
                    + _SELECT_COLS
                    + "WHERE ("
                    "to_tsvector('simple', COALESCE(comment_message, '')) "
                    "  @@ plainto_tsquery('simple', :search_query) "
                    "OR comment_message ILIKE :ilike_pattern"
                    ") "
                    "ORDER BY ("
                    "  CASE WHEN to_tsvector('simple', COALESCE(comment_message, '')) "
                    "    @@ plainto_tsquery('simple', :search_query) THEN 1 ELSE 0 END"
                    ") DESC, comment_date DESC "
                    "LIMIT :search_limit"
                )
                # Escape ILIKE special characters to prevent wildcard injection
                escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                params = {
                    **self._cte_params,
                    "search_query": query,
                    "ilike_pattern": f"%{escaped}%",
                    "search_limit": limit,
                }
                result = conn.execute(text(combined_sql), params)
                rows = result.fetchall()

                if not rows:
                    return f"No comments found matching '{query}'."

                # Collect UIDs
                for row in rows:
                    if row[0] is not None:
                        self._collected_uids.append(str(row[0]))

                # Format output
                lines = []
                for row in rows:
                    uid, sentiment, date, comment = row
                    lines.append(
                        f"[UID: {uid}] [{sentiment or 'Unknown'}] [{date}]\n{comment}\n"
                    )

                return f"{len(rows)} comments found:\n\n" + "\n".join(lines)

        except Exception as e:
            error_msg = str(e)
            if len(error_msg) > 500:
                error_msg = error_msg[:500] + "..."
            logger.warning(f"Search tool error: {error_msg}")
            return f"Search Error: {error_msg}"

    @property
    def collected_uids(self) -> List[str]:
        """Return unique UIDs collected from search results."""
        return list(dict.fromkeys(self._collected_uids))

    def cleanup(self):
        """Dispose of the engine when done (only if we created it)."""
        if self._engine and self._owns_engine:
            self._engine.dispose()

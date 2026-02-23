"""
Full-text search tool for the AMA agent.

Searches customer comments using OpenSearch's native search API with
multi_match queries and fuzzy matching. The DSL filter from sql_tool
ensures the agent can only see data the user is allowed to see.
"""

import logging
from typing import Any, Dict, List

from smolagents import Tool

from core.services.analytics.sql_tool import _build_dsl_filter
from core.services.opensearch_service import get_opensearch_service, OpenSearchService

logger = logging.getLogger(__name__)

_DEFAULT_LIMIT = 50
_MAX_LIMIT = 200


class SearchCommentsTool(Tool):
    """Search customer comments by topic using OpenSearch full-text search.

    Results are scoped by the same DSL filter as the SQL tool, so the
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

    def __init__(self, filters: Dict[str, Any], tenant_slug: str = "default", **kwargs):
        super().__init__(**kwargs)
        self._filters = filters
        self._os_service: OpenSearchService = get_opensearch_service()
        self._index_name = self._os_service.get_index_name(tenant_slug)
        self._dsl_filter = _build_dsl_filter(filters)
        self._collected_uids: List[str] = []

    def forward(self, query: str, limit: int = None) -> str:
        """Search comments matching the query using OpenSearch native search."""
        if not query or not query.strip():
            return "Error: search query cannot be empty."

        limit = max(1, min(int(limit), _MAX_LIMIT)) if limit and int(limit) > 0 else _DEFAULT_LIMIT
        search_query = query.strip()

        try:
            # Build the search body with multi_match for relevance and
            # DSL filter clauses in the bool filter (not must) to avoid
            # affecting relevance scoring.
            dsl_filter_clauses = self._dsl_filter.get("bool", {}).get("must", [])

            body = {
                "query": {
                    "bool": {
                        "must": [
                            {
                                "multi_match": {
                                    "query": search_query,
                                    "fields": ["comment_message", "original_post_title"],
                                    "type": "best_fields",
                                    "fuzziness": "AUTO",
                                }
                            }
                        ],
                        "filter": dsl_filter_clauses,
                    }
                },
                "size": limit,
                "sort": [{"comment_date": {"order": "desc"}}],
                "_source": ["uid", "main_sentiment", "comment_date", "comment_message"],
            }

            response = self._os_service.client.search(
                index=self._index_name, body=body
            )

            hits = response.get("hits", {}).get("hits", [])

            if not hits:
                return f"No comments found matching '{search_query}'."

            # Collect UIDs and format output
            lines = []
            for hit in hits:
                src = hit["_source"]
                uid = src.get("uid")
                sentiment = src.get("main_sentiment", "Unknown")
                date = src.get("comment_date", "")
                # Truncate date to date-only if it's a full timestamp
                if date and "T" in str(date):
                    date = str(date).split("T")[0]
                comment = (src.get("comment_message") or "")[:500]

                if uid is not None:
                    self._collected_uids.append(str(uid))

                lines.append(
                    f"[UID: {uid}] [{sentiment}] [{date}]\n{comment}\n"
                )

            return f"{len(hits)} comments found:\n\n" + "\n".join(lines)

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
        """No-op — OpenSearch client is a shared singleton."""
        pass

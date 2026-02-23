"""
Deep analysis tool for the AMA agent.

Provides two backends:
- **OpenSearch** (primary): Fetches comments via the scroll API.
- **PostgreSQL** (fallback): Fetches comments via CTE-filtered SQL.

Both chunk the results and run parallel LLM analysis identically.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from sqlalchemy import create_engine, text
from smolagents import Tool

from core.services.analytics.sql_tool import (
    _build_dsl_filter,
    _build_cte_sql,
    _build_sync_database_url,
    _DB_ERROR_HINT,
)
from core.services.opensearch_service import get_opensearch_service, OpenSearchService

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 400          # comments per chunk (matches old RAG pipeline)
_MAX_COMMENTS = 50_000     # hard cap — matches old RAG pipeline's MAX_ROWS_LIMIT
_MAX_PARALLEL = 5          # concurrent LLM calls

_CHUNK_PROMPT = """\
You are analyzing a segment of customer feedback data.
Analyze this data and answer the user's question: {question}

Rules:
- Identify key themes, patterns, and sentiments in this segment.
- Quote specific comments (with UIDs) that best illustrate each theme.
- Note the sentiment breakdown if relevant.
- Be concise — this is one segment of many that will be combined.
- If data contains Chinese text, translate key quotes to English.

Data (uid, sentiment, comment):
{chunk_csv}"""


def _analyze_one_chunk(
    chunk_csv: str,
    chunk_idx: int,
    question: str,
    model: str,
) -> str:
    """Analyze a single chunk of comments with an LLM call."""
    from core.services.litellm_client import llm_completion, resolve_model_alias

    prompt_text = (
        _CHUNK_PROMPT
        .replace("{question}", question)
        .replace("{chunk_csv}", chunk_csv)
    )

    try:
        response = llm_completion(
            model=resolve_model_alias(model),
            prompt=prompt_text,
            system_prompt="You are a customer feedback analyst. Analyze the data and answer the question concisely.",
            temperature=0.7,
            enable_thinking=False,
        )
        return response or f"No response for segment {chunk_idx + 1}"
    except Exception as e:
        logger.warning(f"Chunk {chunk_idx} analysis error: {e}")
        return f"Error in segment {chunk_idx + 1}: {str(e)[:200]}"


class AnalyzeCommentsTool(Tool):
    """Deep analysis of ALL comments matching the user's active filters.

    Internally fetches up to 50,000 comments from OpenSearch using the
    scroll API, chunks them, runs parallel LLM analysis on each chunk,
    and returns a combined summary with themes, patterns, and
    representative quotes.
    """

    name = "analyze_comments"
    description = (
        "Deep qualitative analysis over ALL customer comments in the filtered dataset. "
        "Fetches up to 50,000 comments, chunks them into ~400-comment segments, and uses "
        "parallel LLM calls to analyze each chunk — then combines the results into a "
        "comprehensive summary. Use this for questions that need to cover the FULL breadth "
        "of customer feedback: theme extraction, root-cause analysis, 'why' questions, "
        "comprehensive sentiment drivers, or when search_comments' 200-comment limit is "
        "too small.\n\n"
        "Returns a combined analysis with themes, patterns, and representative quotes with UIDs."
    )
    inputs = {
        "question": {
            "type": "string",
            "description": (
                "The analysis question to answer across the full dataset. "
                "Example: 'What are the main complaints and why are customers negative?'"
            ),
        },
    }
    output_type = "string"

    def __init__(self, filters: Dict[str, Any], model_alias: str = "Fast",
                 tenant_slug: str = "default", **kwargs):
        super().__init__(**kwargs)
        self._filters = filters
        self._model_alias = model_alias
        self._os_service: OpenSearchService = get_opensearch_service()
        self._index_name = self._os_service.get_index_name(tenant_slug)
        self._dsl_filter = _build_dsl_filter(filters)
        self._collected_uids: List[str] = []
        self._invocation_count = 0

    def forward(self, question: str) -> str:
        """Run deep chunked analysis over the full filtered dataset."""
        if not question or not question.strip():
            return "Error: question cannot be empty."

        self._invocation_count += 1
        if self._invocation_count > 1:
            return (
                "analyze_comments can only be called once per query to manage costs. "
                "Please use the results from the previous call."
            )

        question = question.strip()

        try:
            # -- Phase 1: Fetch comments -----------------------------------
            rows = self._fetch_comments()
            if not rows:
                return "No comments found in the filtered dataset."

            total = len(rows)

            # Collect UIDs (cap at 200 to avoid unbounded growth)
            for uid, _, _ in rows:
                if uid is not None and len(self._collected_uids) < 200:
                    self._collected_uids.append(str(uid))

            # -- Phase 2: Chunk --------------------------------------------
            chunks = []
            for i in range(0, total, _CHUNK_SIZE):
                chunk_rows = rows[i : i + _CHUNK_SIZE]
                csv_lines = []
                for uid, sentiment, comment in chunk_rows:
                    # Escape commas in comment text
                    safe_comment = (comment or "").replace("\n", " ").replace(",", ";")
                    csv_lines.append(f"{uid},{sentiment or 'Unknown'},{safe_comment}")
                chunks.append("\n".join(csv_lines))

            num_chunks = len(chunks)

            # -- Phase 3: Parallel LLM analysis ----------------------------
            chunk_results: List[str] = [""] * num_chunks
            workers = min(_MAX_PARALLEL, num_chunks)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_analyze_one_chunk, csv, idx, question, self._model_alias): idx
                    for idx, csv in enumerate(chunks)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        chunk_results[idx] = future.result()
                    except Exception as e:
                        chunk_results[idx] = f"Error in segment {idx + 1}: {str(e)[:200]}"

            # -- Phase 4: Combine ------------------------------------------
            combined = []
            for idx, result in enumerate(chunk_results):
                if result and "Error in segment" not in result:
                    combined.append(f"=== Segment {idx + 1}/{num_chunks} ===\n{result}")

            if not combined:
                return f"Analyzed {total} comments in {num_chunks} segments but all segments failed."

            header = (
                f"Deep analysis of {total:,} comments across {num_chunks} segments:\n\n"
            )
            return header + "\n\n".join(combined)

        except Exception as e:
            error_msg = str(e)
            if len(error_msg) > 500:
                error_msg = error_msg[:500] + "..."
            logger.warning(f"Analyze tool error: {error_msg}")
            return f"Analysis Error: {error_msg}" + _DB_ERROR_HINT

    def _fetch_comments(self) -> List[tuple]:
        """Fetch comments from OpenSearch using the scroll API."""
        # Add an extra filter for non-empty comment_message
        dsl_must = list(self._dsl_filter.get("bool", {}).get("must", []))
        dsl_must.append({"exists": {"field": "comment_message"}})
        query = {"bool": {"must": dsl_must}}

        body = {
            "query": query,
            "size": 10000,  # batch size for scroll
            "sort": [{"comment_date": {"order": "desc"}}],
            "_source": ["uid", "main_sentiment", "comment_message"],
        }

        try:
            results: List[tuple] = []

            # Initial search with scroll
            response = self._os_service.client.search(
                index=self._index_name, body=body, scroll="2m"
            )
            scroll_id = response.get("_scroll_id")
            hits = response.get("hits", {}).get("hits", [])

            # Process initial batch
            for hit in hits:
                if len(results) >= _MAX_COMMENTS:
                    break
                src = hit["_source"]
                comment = src.get("comment_message", "")
                if comment:  # skip empty strings
                    results.append((
                        src.get("uid"),
                        src.get("main_sentiment"),
                        comment[:500],
                    ))

            # Continue scrolling
            while hits and len(results) < _MAX_COMMENTS:
                response = self._os_service.client.scroll(
                    scroll_id=scroll_id, scroll="2m"
                )
                scroll_id = response.get("_scroll_id")
                hits = response.get("hits", {}).get("hits", [])

                for hit in hits:
                    if len(results) >= _MAX_COMMENTS:
                        break
                    src = hit["_source"]
                    comment = src.get("comment_message", "")
                    if comment:
                        results.append((
                            src.get("uid"),
                            src.get("main_sentiment"),
                            comment[:500],
                        ))

            # Clear scroll context
            try:
                if scroll_id:
                    self._os_service.client.clear_scroll(scroll_id=scroll_id)
            except Exception:
                pass

            return results

        except Exception as e:
            logger.warning(f"Failed to fetch comments for analysis: {e}")
            return []

    @property
    def collected_uids(self) -> List[str]:
        """Return unique UIDs collected from analyzed comments."""
        return list(dict.fromkeys(self._collected_uids))

    def cleanup(self):
        """No-op — OpenSearch client is a shared singleton."""
        pass


# ===========================================================================
# PostgreSQL backend (fallback)
# ===========================================================================

class PGAnalyzeCommentsTool(Tool):
    """PostgreSQL fallback: deep analysis using CTE-filtered SQL fetch."""

    name = "analyze_comments"
    description = (
        "Deep qualitative analysis over ALL customer comments in the filtered dataset. "
        "Fetches up to 50,000 comments, chunks them into ~400-comment segments, and uses "
        "parallel LLM calls to analyze each chunk — then combines the results into a "
        "comprehensive summary. Use this for questions that need to cover the FULL breadth "
        "of customer feedback: theme extraction, root-cause analysis, 'why' questions, "
        "comprehensive sentiment drivers, or when search_comments' 200-comment limit is "
        "too small.\n\n"
        "Returns a combined analysis with themes, patterns, and representative quotes with UIDs."
    )
    inputs = {
        "question": {
            "type": "string",
            "description": (
                "The analysis question to answer across the full dataset. "
                "Example: 'What are the main complaints and why are customers negative?'"
            ),
        },
    }
    output_type = "string"

    def __init__(self, filters: Dict[str, Any], model_alias: str = "Fast",
                 engine=None, **kwargs):
        super().__init__(**kwargs)
        self._filters = filters
        self._model_alias = model_alias
        self._cte_sql, self._cte_params = _build_cte_sql(filters)
        self._owns_engine = engine is None
        self._engine = engine or create_engine(
            _build_sync_database_url(),
            pool_size=1,
            max_overflow=0,
            pool_pre_ping=True,
        )
        self._collected_uids: List[str] = []
        self._invocation_count = 0

    def forward(self, question: str) -> str:
        """Run deep chunked analysis over the full filtered dataset."""
        if not question or not question.strip():
            return "Error: question cannot be empty."

        self._invocation_count += 1
        if self._invocation_count > 1:
            return (
                "analyze_comments can only be called once per query to manage costs. "
                "Please use the results from the previous call."
            )

        question = question.strip()

        try:
            rows = self._fetch_comments()
            if not rows:
                return "No comments found in the filtered dataset."

            total = len(rows)

            for uid, _, _ in rows:
                if uid is not None and len(self._collected_uids) < 200:
                    self._collected_uids.append(str(uid))

            chunks = []
            for i in range(0, total, _CHUNK_SIZE):
                chunk_rows = rows[i : i + _CHUNK_SIZE]
                csv_lines = []
                for uid, sentiment, comment in chunk_rows:
                    safe_comment = (comment or "").replace("\n", " ").replace(",", ";")
                    csv_lines.append(f"{uid},{sentiment or 'Unknown'},{safe_comment}")
                chunks.append("\n".join(csv_lines))

            num_chunks = len(chunks)

            chunk_results: List[str] = [""] * num_chunks
            workers = min(_MAX_PARALLEL, num_chunks)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_analyze_one_chunk, csv, idx, question, self._model_alias): idx
                    for idx, csv in enumerate(chunks)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        chunk_results[idx] = future.result()
                    except Exception as e:
                        chunk_results[idx] = f"Error in segment {idx + 1}: {str(e)[:200]}"

            combined = []
            for idx, result in enumerate(chunk_results):
                if result and "Error in segment" not in result:
                    combined.append(f"=== Segment {idx + 1}/{num_chunks} ===\n{result}")

            if not combined:
                return f"Analyzed {total} comments in {num_chunks} segments but all segments failed."

            header = (
                f"Deep analysis of {total:,} comments across {num_chunks} segments:\n\n"
            )
            return header + "\n\n".join(combined)

        except Exception as e:
            error_msg = str(e)
            if len(error_msg) > 500:
                error_msg = error_msg[:500] + "..."
            logger.warning(f"PG Analyze tool error: {error_msg}")
            return f"Database connection error: {error_msg}" + _DB_ERROR_HINT

    def _fetch_comments(self) -> List[tuple]:
        """Fetch comments from DB using the CTE filter."""
        fetch_sql = (
            self._cte_sql
            + "SELECT uid, "
            "COALESCE(sentiment_classification->0->>'main_sentiment', "
            "  sentiment_classification->>'main_sentiment') AS sentiment, "
            "LEFT(comment_message, 500) AS comment "
            "FROM filtered_comments "
            "WHERE comment_message IS NOT NULL AND comment_message != '' "
            "ORDER BY comment_date DESC "
            "LIMIT :max_comments"
        )
        params = {**self._cte_params, "max_comments": _MAX_COMMENTS}
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text("SET statement_timeout = '30s'"))
                result = conn.execute(text(fetch_sql), params)
                return result.fetchall()
        except Exception as e:
            logger.warning(f"Failed to fetch comments for analysis: {e}")
            return []

    @property
    def collected_uids(self) -> List[str]:
        return list(dict.fromkeys(self._collected_uids))

    def cleanup(self):
        """Dispose of the engine when done (only if we created it)."""
        if self._engine and self._owns_engine:
            self._engine.dispose()

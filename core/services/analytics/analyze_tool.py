"""
Deep analysis tool for the AMA agent.

Fetches a stratified sample of comments matching the active filters, chunks
them, runs parallel LLM analysis on each chunk, and returns a combined summary.
Sampling keeps latency low (~20-30s) while still capturing all major themes.
"""

import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import create_engine, text
from smolagents import Tool

from core.services.analytics.sql_tool import _build_cte_sql, _build_sync_database_url

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 800          # comments per chunk (fewer chunks = fewer LLM calls)
_MAX_PARALLEL = 10         # concurrent LLM calls
_COMMENT_MAX_CHARS = 250   # truncate each comment to keep LLM prompts small
_SAMPLE_SIZE = 5_000       # max comments to analyze (stratified sample)
_MAX_COMMENTS = 50_000     # hard cap for the DB fetch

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
    usage_collector: Optional[list] = None,
) -> str:
    """Analyze a single chunk of comments with an LLM call."""
    from core.services.litellm_client import llm_completion, resolve_model_alias

    prompt_text = (
        _CHUNK_PROMPT
        .replace("{question}", question)
        .replace("{chunk_csv}", chunk_csv)
    )

    try:
        t0 = time.monotonic()
        logger.warning(f"[analyze] chunk {chunk_idx} starting LLM call")
        response = llm_completion(
            model=resolve_model_alias(model),
            prompt=prompt_text,
            system_prompt="You are a customer feedback analyst. Analyze the data and answer the question concisely.",
            temperature=0.7,
            enable_thinking=False,
            usage_collector=usage_collector,
        )
        elapsed = time.monotonic() - t0
        logger.warning(f"[analyze] chunk {chunk_idx} done in {elapsed:.1f}s")
        return response or f"No response for segment {chunk_idx + 1}"
    except Exception as e:
        logger.warning(f"Chunk {chunk_idx} analysis error: {e}")
        return f"Error in segment {chunk_idx + 1}: {str(e)[:200]}"


def _stratified_sample(rows: List[tuple], sample_size: int) -> List[tuple]:
    """Take a stratified sample preserving sentiment distribution.

    Groups rows by sentiment (index 1) and samples proportionally from
    each group so that the sample reflects the original distribution.
    """
    if len(rows) <= sample_size:
        return rows

    # Group by sentiment
    groups: Dict[str, List[tuple]] = {}
    for row in rows:
        sentiment = row[1] or "Unknown"
        groups.setdefault(sentiment, []).append(row)

    sampled: List[tuple] = []
    total = len(rows)
    for sentiment, group_rows in groups.items():
        # Proportional allocation
        n = max(1, round(len(group_rows) / total * sample_size))
        n = min(n, len(group_rows))
        sampled.extend(random.sample(group_rows, n))

    # Shuffle so chunks aren't sentiment-homogeneous
    random.shuffle(sampled)
    return sampled[:sample_size]


class AnalyzeCommentsTool(Tool):
    """Deep analysis of customer comments matching the user's active filters.

    Fetches comments, takes a stratified sample (preserving sentiment
    distribution), chunks them, runs parallel LLM analysis, and returns
    a combined summary with themes, patterns, and representative quotes.
    """

    name = "analyze_comments"
    description = (
        "Deep qualitative analysis over customer comments in the filtered dataset. "
        "Takes a representative sample (up to 3,000 comments, stratified by sentiment) "
        "and uses parallel LLM calls to analyze them — then combines the results into a "
        "comprehensive summary. Use this for questions that need broad qualitative insight: "
        "theme extraction, root-cause analysis, 'why' questions, or comprehensive sentiment "
        "drivers.\n\n"
        "Returns a combined analysis with themes, patterns, and representative quotes with UIDs."
    )
    inputs = {
        "question": {
            "type": "string",
            "description": (
                "The analysis question to answer across the dataset. "
                "Example: 'What are the main complaints and why are customers negative?'"
            ),
        },
    }
    output_type = "string"

    def __init__(
        self,
        filters: Dict[str, Any],
        model_alias: str = "Fast",
        engine=None,
        on_progress: Optional[Callable[[str], None]] = None,
        **kwargs,
    ):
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
        self.usage_collector: List[dict] = []
        self._on_progress = on_progress

    def forward(self, question: str) -> str:
        """Run deep chunked analysis over a stratified sample of the dataset."""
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
            import time

            # ── Phase 1: Fetch comments ────────────────────────────────────
            t0 = time.monotonic()
            rows = self._fetch_comments()
            if not rows:
                return "No comments found in the filtered dataset."

            total_in_db = len(rows)
            logger.warning(f"[analyze] fetched {total_in_db} comments in {time.monotonic() - t0:.1f}s")

            # ── Phase 1b: Stratified sample ────────────────────────────────
            rows = _stratified_sample(rows, _SAMPLE_SIZE)
            sample_size = len(rows)
            sampled = sample_size < total_in_db

            if sampled:
                logger.warning(f"[analyze] sampled {sample_size} from {total_in_db} (stratified by sentiment)")
            if self._on_progress:
                logger.warning(f"[analyze] sending progress: Analyzing {total_in_db:,} comments...")
                self._on_progress(f"Analyzing {total_in_db:,} comments...")
                logger.warning(f"[analyze] progress sent OK")

            # Collect UIDs (cap at 200 to avoid unbounded growth)
            for uid, _, _ in rows:
                if uid is not None and len(self._collected_uids) < 200:
                    self._collected_uids.append(str(uid))

            # ── Phase 2: Chunk ─────────────────────────────────────────────
            chunks = []
            for i in range(0, sample_size, _CHUNK_SIZE):
                chunk_rows = rows[i : i + _CHUNK_SIZE]
                csv_lines = []
                for uid, sentiment, comment in chunk_rows:
                    safe_comment = (comment or "").replace("\n", " ").replace(",", ";")
                    csv_lines.append(f"{uid},{sentiment or 'Unknown'},{safe_comment}")
                chunks.append("\n".join(csv_lines))

            num_chunks = len(chunks)
            logger.warning(f"[analyze] {sample_size} comments → {num_chunks} chunks of {_CHUNK_SIZE}, max {_MAX_PARALLEL} parallel")

            # ── Phase 3: Parallel LLM analysis ─────────────────────────────
            t1 = time.monotonic()
            chunk_results: List[str] = [""] * num_chunks
            workers = min(_MAX_PARALLEL, num_chunks)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_analyze_one_chunk, csv, idx, question, self._model_alias, self.usage_collector): idx
                    for idx, csv in enumerate(chunks)
                }
                done_count = 0
                for future in as_completed(futures):
                    idx = futures[future]
                    done_count += 1
                    try:
                        chunk_results[idx] = future.result()
                    except Exception as e:
                        chunk_results[idx] = f"Error in segment {idx + 1}: {str(e)[:200]}"
                    if self._on_progress:
                        logger.warning(f"[analyze] sending progress: chunk {done_count}/{num_chunks}")
                        try:
                            self._on_progress(f"Analyzing comments... ({done_count}/{num_chunks} segments)")
                            logger.warning(f"[analyze] progress sent OK: chunk {done_count}/{num_chunks}")
                        except Exception as prog_err:
                            logger.warning(f"[analyze] progress send FAILED: {prog_err}")

            logger.warning(f"[analyze] all chunks done in {time.monotonic() - t1:.1f}s total")

            if self._on_progress:
                logger.warning(f"[analyze] sending progress: Generating insights...")
                try:
                    self._on_progress("Generating insights from analysis...")
                    logger.warning(f"[analyze] progress sent OK: insights")
                except Exception as prog_err:
                    logger.warning(f"[analyze] progress send FAILED: {prog_err}")

            # ── Phase 4: Synthesize segments into a single summary ─────────
            combined = []
            for idx, result in enumerate(chunk_results):
                if result and "Error in segment" not in result:
                    combined.append(f"=== Segment {idx + 1}/{num_chunks} ===\n{result}")

            if not combined:
                return f"Analyzed {sample_size} comments in {num_chunks} segments but all segments failed."

            # For small numbers of segments, return raw concatenation
            if len(combined) <= 3:
                header = (
                    f"Deep analysis of {total_in_db:,} comments "
                    f"across {num_chunks} segments:\n\n"
                )
                return header + "\n\n".join(combined)

            # For many segments, synthesize with a fast LLM call to reduce
            # the token load on the agent's next step
            try:
                from core.services.litellm_client import llm_completion
                from core.services.llm_utils import resolve_model_alias

                raw_combined = "\n\n".join(combined)
                synthesis_prompt = (
                    f"You analyzed {total_in_db:,} customer comments across "
                    f"{num_chunks} segments to answer: {question}\n\n"
                    f"Below are the per-segment results. Synthesize them into a "
                    f"single comprehensive answer. Preserve specific UIDs and "
                    f"quotes. Do NOT lose any key themes or data points.\n\n"
                    f"{raw_combined}"
                )

                t_synth = time.monotonic()
                logger.warning(f"[analyze] synthesizing {len(combined)} segments...")
                summary = llm_completion(
                    model=resolve_model_alias(self._model_alias),
                    prompt=synthesis_prompt,
                    system_prompt="Synthesize the analysis segments into one cohesive, detailed answer. Keep all UIDs and specific examples.",
                    temperature=0.5,
                    enable_thinking=False,
                )
                logger.warning(f"[analyze] synthesis done in {time.monotonic() - t_synth:.1f}s ({len(summary)} chars)")
                return summary or "\n\n".join(combined)
            except Exception as synth_err:
                logger.warning(f"[analyze] synthesis failed, returning raw: {synth_err}")
                header = (
                    f"Deep analysis of {total_in_db:,} comments "
                    f"across {num_chunks} segments:\n\n"
                )
                return header + "\n\n".join(combined)

        except Exception as e:
            error_msg = str(e)
            if len(error_msg) > 500:
                error_msg = error_msg[:500] + "..."
            logger.warning(f"Analyze tool error: {error_msg}")
            return f"Analysis Error: {error_msg}"

    def _fetch_comments(self) -> List[tuple]:
        """Fetch comments from DB using the CTE filter."""
        fetch_sql = (
            self._cte_sql
            + "SELECT uid, "
            "COALESCE(sentiment_classification->0->>'main_sentiment', "
            "  sentiment_classification->>'main_sentiment') AS sentiment, "
            f"LEFT(comment_message, {_COMMENT_MAX_CHARS}) AS comment "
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
        """Return unique UIDs collected from analyzed comments."""
        return list(dict.fromkeys(self._collected_uids))

    def cleanup(self):
        """Dispose of the engine when done (only if we created it)."""
        if self._engine and self._owns_engine:
            self._engine.dispose()

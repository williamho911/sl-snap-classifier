"""
Analytics Agent Service.

Orchestrates a smolagents ToolCallingAgent with read-only tools to answer
data questions. The agent uses structured tool calling (no Python code
execution, no sandbox needed) — all computation happens via SQL queries
and tool invocations scoped to the client's dataset ACL.

The agent has no fixed step limit — it runs until it produces a final answer
or hits the 5-minute task timeout enforced by the Celery worker.
"""

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional

from smolagents import ToolCallingAgent
from smolagents.memory import ActionStep

from sqlalchemy import create_engine

from core.config import config
from core.services.analytics.litellm_model import RotatingKeyLiteLLMModel
from core.services.analytics.sql_tool import (
    AnalyticsSQLTool,
    PGAnalyticsSQLTool,
    OS_COMMENTS_SCHEMA_DESCRIPTION,
    PG_COMMENTS_SCHEMA_DESCRIPTION,
    COMMENTS_SCHEMA_DESCRIPTION,
    _build_sync_database_url,
)
from core.services.analytics.search_tool import SearchCommentsTool, PGSearchCommentsTool
from core.services.analytics.analyze_tool import AnalyzeCommentsTool, PGAnalyzeCommentsTool
from core.services.analytics.think_tool import ThinkTool

_TOOL_LABELS = {
    "think": "Thinking",
    "sql_query": "Running queries",
    "search_comments": "Searching comments",
    "analyze_comments": "Analyzing comments",
    "final_answer": "Preparing answer",
}


def _describe_step(step) -> str:
    """Extract a human-readable status from a smolagents ActionStep."""
    # Check which tool was called
    if step.tool_calls:
        tool_name = step.tool_calls[0].name
        label = _TOOL_LABELS.get(tool_name, f"Using {tool_name}")
        return f"{label}..."

    # Extract first meaningful line from model output (the LLM's thinking)
    if step.model_output:
        text = step.model_output if isinstance(step.model_output, str) else str(step.model_output)
        # Get the first non-empty line that isn't code
        for line in text.split("\n"):
            line = line.strip()
            if line and not line.startswith(("```", "<code>", "import ", "from ", "#")):
                # Truncate long lines
                if len(line) > 120:
                    line = line[:117] + "..."
                return line

    return f"Thinking (step {step.step_number})..."

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dynamic system prompt — assembled per-request from schema, filters, and
# the user's chosen answering style.
# ---------------------------------------------------------------------------
_ANALYTICS_BASE_PROMPT = """\
You are the SNAP by CMRS AI analytics agent developed in partnership with OOZOU.
You have access to a SQL tool that queries pre-filtered customer comments data.
Take as many steps as you need to answer thoroughly — run multiple queries, \
cross-check numbers, and iterate until you are confident in the result.

## Database Schema
{schema}

## Active Filters
{active_filters}

## Answering Style
{answering_style}

## Your Job
1. Run SQL queries to compute exact statistics that answer the user's question.
2. Write a markdown-formatted analytical summary with exact numbers and percentages.
3. Embed charts inline at contextually relevant positions using ```chart code fences.

Each chart fence contains a single JSON chart object:
```chart
{{"title": "Chart Title", "type": "bar", "data": {{"labels": ["Label1 (XX.X%)", "Label2 (YY.Y%)"], "data": [count1, count2], "colors": ["#hex1", "#hex2"], "total": total_count}}}}
```

Color palette:
- Positive sentiment: #28a745 (green)
- Negative sentiment: #dc3545 (red)
- Neutral sentiment: #6c757d (gray)
- Mixed sentiment: #fd7e14 (orange)
- General: #007bff, #6f42c1, #17a2b8, #ffc107, #20c997, #e83e8c

Rules:
- Place each ```chart fence right after the paragraph that discusses that data
- Include percentage labels, e.g. "Positive (52.3%)"
- Bar charts for >4 categories, pie charts for <=4
- Round percentages to 1 decimal place
- Reference exact numbers in the narrative
- If data is empty, say so clearly
- If any tool returns an error about database connectivity, do NOT make up data. \
Tell the user clearly that data is temporarily unavailable and suggest trying again.
- Your FINAL step must call `final_answer(markdown_string)` where `markdown_string` \
is the full markdown text with embedded ```chart fences. Do NOT return a dict — \
call `final_answer()` with a plain string.
"""

_DEFAULT_ANSWERING_STYLE = """\
Follow the CMRS default style:
- Executive summary with headline number / trend, main insight, and implication.
- Tell a clear story: **data → insight → implication**.
- Use approximate values with `~` unless exact numbers are needed.
- End with 1–2 consultative suggested next questions."""


def _build_answering_style(answer_styles: Optional[List[str]] = None) -> str:
    """Translate the user-selected answer styles into agent instructions."""
    if not answer_styles:
        return _DEFAULT_ANSWERING_STYLE

    parts: list[str] = []
    for style in answer_styles:
        lower = style.lower()
        if "cmrs" in lower or "guideline" in lower:
            parts.append(_DEFAULT_ANSWERING_STYLE)
        elif "concise" in lower or "brief" in lower:
            parts.append("Be very concise — bullet points and short paragraphs only.")
        elif "detailed" in lower or "comprehensive" in lower:
            parts.append("Be thorough and detailed — include all supporting data.")
        elif "executive" in lower:
            parts.append("Write an executive summary suitable for C-level stakeholders.")
        else:
            parts.append(f"Follow the '{style}' answering style.")

    return "\n".join(parts) if parts else _DEFAULT_ANSWERING_STYLE


def _describe_active_filters(filters: Dict[str, Any], backend: str = "opensearch") -> str:
    """Build a human-readable summary of which filters the user has applied."""
    parts: list[str] = []

    datasets = filters.get("datasets")
    if datasets:
        parts.append(f"Datasets: {', '.join(datasets)}")

    brands = filters.get("brands")
    if brands:
        parts.append(f"Brands: {', '.join(brands)}")

    sentiments = filters.get("sentiments")
    if sentiments:
        parts.append(f"Sentiments: {', '.join(sentiments)}")

    categories = filters.get("categories")
    if categories:
        parts.append(f"Categories: {', '.join(categories)}")

    products = filters.get("products")
    if products:
        parts.append(f"Products: {', '.join(products)}")

    start_date = filters.get("start_date")
    end_date = filters.get("end_date")
    if start_date or end_date:
        date_str = f"{start_date or 'beginning'} to {end_date or 'now'}"
        parts.append(f"Date range: {date_str}")

    if not parts:
        return "No filters applied — querying all available comments."

    if backend == "postgresql":
        table_name = "filtered_comments"
        mechanism = "the CTE"
    else:
        table_name = "comments"
        mechanism = "automatic filtering"

    return (
        f"The following filters are pre-applied via {mechanism}. "
        f"Your queries against `{table_name}` already respect these filters — "
        "do NOT add extra WHERE clauses for them unless you need to sub-filter further.\n"
        + "\n".join(f"- {p}" for p in parts)
    )


_UNIFIED_BASE_PROMPT = """\
You are the SNAP by CMRS AI agent developed in partnership with OOZOU.
You have access to the following tools to answer questions about customer comments data.

## Tools

### sql_query — for exact stats, counts, distributions, trends, chart data
Use this when you need precise numbers: counts, percentages, sentiment distributions, \
brand comparisons, trends over time, or any data that should be in a chart or table.

### search_comments — for finding specific comments by keyword (small sample)
Use this for targeted lookups: finding comments that mention a specific term, \
getting a handful of representative quotes, or checking if a topic appears in the data. \
Returns up to 200 raw comments. Good for spot-checks and specific keyword searches.

### analyze_comments — for deep qualitative analysis over the FULL dataset
Use this when you need comprehensive theme extraction, root-cause analysis, or to \
understand WHY customers feel a certain way across ALL the data. It processes up to \
50,000 comments in parallel chunks (~400 each) with LLM analysis and returns a combined \
summary with themes, patterns, and representative quotes. Use this for broad "why" \
questions, theme extraction, or any analysis that needs to cover more than 200 comments.

## Multilingual Data
The comment data is multilingual — it contains English AND Chinese (Cantonese/Mandarin). \
The UI users are primarily English-speaking, so ALWAYS write your narrative in English. \
However, when searching or counting, you MUST cover BOTH languages:
{text_search_hint}
- For `search_comments`: call it ONCE with English terms, then AGAIN with Chinese \
equivalents, and combine the results in your narrative.
- When quoting Chinese comments in your narrative, include an English translation in \
parentheses so the user can understand them.
- Common Chinese translations to consider: sentiment words (正面/負面/中性), \
financial terms (信用/貸款/利率/積分/獎賞), service terms (服務/投訴/等待).

## Strategy
- **Quantitative questions** (how many, what percentage, distribution) → use `sql_query`
- **Targeted search** (find comments mentioning X, spot-check a topic) → use `search_comments`
- **Deep qualitative** (why are customers negative, what are the main themes, \
root-cause analysis) → use `analyze_comments`
- **Comprehensive questions** (what's happening AND why) → use `sql_query` for numbers, \
then `analyze_comments` for deep qualitative understanding

Take as many steps as you need — run multiple queries, cross-check numbers, \
and iterate until you are confident in the result.

## Database Schema
{schema}

## Active Filters
{active_filters}

## Answering Style
{answering_style}

{charts_instruction}

## Output
Write a markdown-formatted analytical summary. Include exact numbers when available \
and quote representative customer comments when relevant. Embed charts inline at \
contextually relevant positions using ```chart code fences.

Each chart fence contains a single JSON chart object:
```chart
{{"title": "Chart Title", "type": "bar", "data": {{"labels": ["Label1 (XX.X%)", "Label2 (YY.Y%)"], "data": [count1, count2], "colors": ["#hex1", "#hex2"], "total": total_count}}}}
```

Color palette:
- Positive sentiment: #28a745 (green)
- Negative sentiment: #dc3545 (red)
- Neutral sentiment: #6c757d (gray)
- Mixed sentiment: #fd7e14 (orange)
- General: #007bff, #6f42c1, #17a2b8, #ffc107, #20c997, #e83e8c

Rules:
- Place each ```chart fence right after the paragraph that discusses that data
- Include percentage labels, e.g. "Positive (52.3%)"
- Bar charts for >4 categories, pie charts for <=4
- Round percentages to 1 decimal place
- Reference exact numbers in the narrative
- When quoting customer comments, use blockquotes (> ) and include the sentiment
- If data is empty, say so clearly
- If any tool returns an error about database connectivity, do NOT make up data. \
Tell the user clearly that data is temporarily unavailable and suggest trying again.
- Your FINAL step must call `final_answer(markdown_string)` where `markdown_string` \
is the full markdown text with embedded ```chart fences. Do NOT return a dict — \
call `final_answer()` with a plain string.
"""

_OS_TEXT_SEARCH_HINT = """\
- For `sql_query` text searches: use LIKE with OR conditions for English AND Chinese terms. \
LIKE is already case-insensitive on text fields — do NOT wrap with LOWER(). \
Example: `WHERE comment_message LIKE '%credit%' OR comment_message LIKE '%信用%'`
- IMPORTANT: Do NOT use ILIKE, MATCH...AGAINST, or LOWER() — none are supported. Use LIKE only."""

_PG_TEXT_SEARCH_HINT = """\
- For `sql_query` text searches: use ILIKE with OR conditions for English AND Chinese terms. \
Example: `WHERE comment_message ILIKE '%credit%' OR comment_message ILIKE '%信用%'`"""

_CHARTS_ENABLED_INSTRUCTION = """\
## Charts
The user has charts enabled. Include chart data in your response whenever the data \
supports visual representation (distributions, comparisons, trends). \
Prefer bar charts for >4 categories, pie charts for <=4."""

_CHARTS_DISABLED_INSTRUCTION = """\
## Charts
Focus on narrative analysis. Only include charts if the user explicitly asks for them."""


_DATA_UNAVAILABLE_MSG = (
    "I'm unable to access the data right now. The system is experiencing "
    "connectivity issues with the database. Please try again in a few moments, "
    "or contact support if the problem persists."
)


def _create_os_tools(
    filters: Dict[str, Any],
    model_alias: str,
    tenant_slug: str,
    include_search: bool,
    include_analyze: bool,
    pg_engine=None,
) -> tuple:
    """Create OpenSearch-backed agent tools.

    ``pg_engine`` is optional — when provided the SQL tool will fall back
    to PostgreSQL on OpenSearch SQL syntax errors (hybrid mode).
    """
    from core.services.opensearch_service import get_opensearch_service
    os_service = get_opensearch_service()
    health = os_service.health_check()
    if health.get("status") == "error":
        raise ConnectionError(f"OpenSearch unhealthy: {health.get('error')}")

    tools = [AnalyticsSQLTool(
        filters=filters, tenant_slug=tenant_slug, pg_engine=pg_engine,
    )]
    if include_search:
        tools.append(SearchCommentsTool(filters=filters, tenant_slug=tenant_slug))
    if include_analyze:
        tools.append(AnalyzeCommentsTool(
            filters=filters, model_alias=model_alias, tenant_slug=tenant_slug,
        ))

    return tools, OS_COMMENTS_SCHEMA_DESCRIPTION, "opensearch"


def _create_pg_tools(
    filters: Dict[str, Any],
    model_alias: str,
    include_search: bool,
    include_analyze: bool,
    shared_engine=None,
) -> tuple:
    """Create PostgreSQL-backed agent tools."""
    from sqlalchemy import text as sa_text

    if shared_engine is None:
        shared_engine = create_engine(
            _build_sync_database_url(),
            pool_size=1, max_overflow=0, pool_pre_ping=True,
        )
    # Quick connectivity check
    with shared_engine.connect() as conn:
        conn.execute(sa_text("SELECT 1"))

    tools = [PGAnalyticsSQLTool(filters=filters, engine=shared_engine)]
    if include_search:
        tools.append(PGSearchCommentsTool(filters=filters, engine=shared_engine))
    if include_analyze:
        tools.append(PGAnalyzeCommentsTool(
            filters=filters, model_alias=model_alias, engine=shared_engine,
        ))

    return tools, PG_COMMENTS_SCHEMA_DESCRIPTION, "postgresql", shared_engine


def _create_tools(
    filters: Dict[str, Any],
    model_alias: str,
    tenant_slug: str,
    include_search: bool = True,
    include_analyze: bool = True,
) -> tuple:
    """Create agent tools based on the QUERY_TOOL config setting.

    QUERY_TOOL values:
      - ``hybrid``     — OpenSearch primary with per-query PG fallback (default)
      - ``opensearch`` — OpenSearch only, no PG fallback
      - ``postgres``   — PostgreSQL only, skip OpenSearch entirely

    Returns:
        ``(tools_list, schema_description, backend_name, shared_engine_or_None)``
    """
    from core.config import QueryToolBackend
    mode = config.QUERY_TOOL

    # --- postgres-only mode ---
    if mode == QueryToolBackend.POSTGRES:
        try:
            tools, schema, backend, engine = _create_pg_tools(
                filters, model_alias, include_search, include_analyze,
            )
            logger.info("Using PostgreSQL backend for agent tools (QUERY_TOOL=postgres)")
            return tools, schema, backend, engine
        except Exception as pg_err:
            logger.error(f"PostgreSQL unavailable: {pg_err}")
            raise ConnectionError(
                "PostgreSQL is unavailable. Cannot create agent tools."
            ) from pg_err

    # --- opensearch-only mode ---
    if mode == QueryToolBackend.OPENSEARCH:
        try:
            tools, schema, backend = _create_os_tools(
                filters, model_alias, tenant_slug,
                include_search, include_analyze,
                pg_engine=None,  # no PG fallback
            )
            logger.info("Using OpenSearch backend for agent tools (QUERY_TOOL=opensearch)")
            return tools, schema, backend, None
        except Exception as os_err:
            logger.error(f"OpenSearch unavailable: {os_err}")
            raise ConnectionError(
                "OpenSearch is unavailable. Cannot create agent tools."
            ) from os_err

    # --- hybrid mode (default) ---
    if config.OPENSEARCH_ENABLED:
        try:
            # Create PG engine for query-level fallback (lazy — no connection until used)
            pg_engine = create_engine(
                _build_sync_database_url(),
                pool_size=1, max_overflow=0,
            )
            tools, schema, backend = _create_os_tools(
                filters, model_alias, tenant_slug,
                include_search, include_analyze,
                pg_engine=pg_engine,
            )
            logger.info("Using OpenSearch backend for agent tools (hybrid, with PG query fallback)")
            return tools, schema, backend, pg_engine
        except Exception as e:
            logger.warning(f"OpenSearch unavailable, falling back to PostgreSQL: {e}")

    # Hybrid fallback to PG (or OPENSEARCH_ENABLED=false)
    try:
        tools, schema, backend, engine = _create_pg_tools(
            filters, model_alias, include_search, include_analyze,
        )
        logger.info("Using PostgreSQL backend for agent tools (fallback)")
        return tools, schema, backend, engine
    except Exception as pg_err:
        logger.error(f"PostgreSQL also unavailable: {pg_err}")
        raise ConnectionError(
            "Both OpenSearch and PostgreSQL are unavailable. "
            "Cannot create agent tools."
        ) from pg_err


class AnalyticsAgentService:
    """Service that runs a smolagents ToolCallingAgent for analytics queries."""

    def _run_agent_inner(
        self,
        question: str,
        filters: Dict[str, Any],
        tools: List[Any],
        instructions: str,
        model_alias: str = "Fast",
        history: Optional[List[Dict]] = None,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Shared core: build prompt, create agent, run, parse result.

        Both ``run_analytics`` and ``run_agent`` delegate here after they
        have assembled their tool lists and instruction strings.

        Args:
            question: The user's question
            filters: Active filter context
            tools: List of smolagents Tool instances to give the agent
            instructions: Fully-formatted system prompt
            model_alias: Model alias to use
            history: Chat history for context
            on_step: Callback invoked with status text for each agent step

        Returns:
            Dict with "narrative" (str) and "charts" (list) keys.
            Callers add "uids" themselves after this returns.
        """
        llm_model = RotatingKeyLiteLLMModel(model_alias=model_alias)

        def _step_callback(step: ActionStep):
            if on_step:
                on_step(_describe_step(step))

        agent = ToolCallingAgent(
            tools=tools,
            model=llm_model,
            instructions=instructions,
            max_steps=100,  # High cap; 5-min Celery timeout is the real limit
            step_callbacks=[_step_callback],
        )

        # Build prompt with history context if available
        prompt = question
        if history:
            history_text = "\n".join(
                f"{msg.get('role', 'user')}: {msg.get('content', '')}"
                for msg in history[-5:]
            )
            prompt = f"Recent conversation:\n{history_text}\n\nCurrent question: {question}"

        prompt += (
            "\n\nRemember: call final_answer() with a plain markdown string. "
            "Embed any charts inline as ```chart code fences."
        )

        if on_step:
            on_step("Starting analysis...")

        result = agent.run(prompt)
        return self._parse_result(result)

    def run_analytics(
        self,
        question: str,
        filters: Dict[str, Any],
        model_alias: str = "Fast",
        history: Optional[List[Dict]] = None,
        answer_styles: Optional[List[str]] = None,
        on_step: Optional[Callable[[str], None]] = None,
        tenant_slug: str = "default",
    ) -> Dict[str, Any]:
        """Run the analytics agent and return structured results.

        Args:
            question: The user's analytics question
            filters: Active filter context (datasets, brands, sentiments, etc.)
            model_alias: Model alias to use (e.g. "Fast", "Thinking")
            history: Chat history for context
            answer_styles: User-selected answering styles
            on_step: Callback invoked with status text for each agent step
            tenant_slug: Tenant identifier for OpenSearch index resolution

        Returns:
            Dict with "narrative" (str), "charts" (list), and "uids" (list) keys
        """
        try:
            tools, schema_desc, backend, shared_engine = _create_tools(
                filters, model_alias, tenant_slug,
                include_search=False, include_analyze=False,
            )
        except ConnectionError:
            return {"narrative": _DATA_UNAVAILABLE_MSG, "charts": [], "uids": []}

        sql_tool = tools[0]

        try:
            instructions = _ANALYTICS_BASE_PROMPT.format(
                schema=schema_desc,
                active_filters=_describe_active_filters(filters, backend=backend),
                answering_style=_build_answering_style(answer_styles),
            )

            think_tool = ThinkTool()

            parsed = self._run_agent_inner(
                question=question,
                filters=filters,
                tools=[sql_tool, think_tool],
                instructions=instructions,
                model_alias=model_alias,
                history=history,
                on_step=on_step,
            )

            parsed["uids"] = sql_tool.fetch_sample_uids(limit=50)

            return parsed

        except Exception as e:
            logger.exception("Analytics agent failed")
            return {
                "narrative": f"I encountered an error while analyzing the data: {str(e)}",
                "charts": [],
                "uids": [],
            }
        finally:
            sql_tool.cleanup()
            if shared_engine:
                shared_engine.dispose()

    # Regex to match ```chart\n{...}\n``` blocks
    _CHART_FENCE_RE = re.compile(
        r"```chart\s*\n(.*?)\n\s*```",
        re.DOTALL,
    )

    def _extract_chart_fences(self, text: str) -> List[Dict[str, Any]]:
        """Extract chart objects from ```chart code fences in text.

        Returns a list of validated chart dicts (AnalyticsChartItem shape).
        Malformed fences are logged and skipped (left in text as-is).
        """
        charts: List[Dict[str, Any]] = []
        for match in self._CHART_FENCE_RE.finditer(text):
            raw = match.group(1).strip()
            try:
                obj = json.loads(raw)
                if (
                    isinstance(obj, dict)
                    and "title" in obj
                    and "type" in obj
                    and "data" in obj
                ):
                    charts.append(obj)
                else:
                    logger.warning(
                        "Chart fence missing required keys (title/type/data): %s",
                        raw[:120],
                    )
            except (json.JSONDecodeError, TypeError) as exc:
                logger.warning("Malformed chart fence JSON: %s — %s", raw[:120], exc)
        return charts

    def _parse_result(self, result: Any) -> Dict[str, Any]:
        """Parse the agent's output into structured format.

        New format (string with chart fences): extract charts from fences,
        return narrative with fences intact.
        Legacy format (dict with narrative/charts keys): pass through.
        """
        # ── Dict input (legacy format) ────────────────────────────────
        if isinstance(result, dict):
            narrative = result.get("narrative", str(result))
            charts = list(result.get("charts", []))
            # Also check narrative for embedded chart fences and merge
            fence_charts = self._extract_chart_fences(narrative)
            if fence_charts:
                charts.extend(fence_charts)
            return {"narrative": narrative, "charts": charts}

        result_str = str(result)

        # ── String with chart fences (new format) ─────────────────────
        fence_charts = self._extract_chart_fences(result_str)
        if fence_charts:
            return {
                "narrative": result_str,
                "charts": fence_charts,
            }

        # ── Legacy: try JSON parse for old-format responses ───────────
        try:
            parsed = json.loads(result_str)
            if isinstance(parsed, dict) and "narrative" in parsed:
                return {
                    "narrative": parsed.get("narrative", ""),
                    "charts": parsed.get("charts", []),
                }
        except (json.JSONDecodeError, TypeError):
            pass

        # Try JSON in markdown code fences
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", result_str, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                if isinstance(parsed, dict) and "narrative" in parsed:
                    return {
                        "narrative": parsed.get("narrative", ""),
                        "charts": parsed.get("charts", []),
                    }
            except (json.JSONDecodeError, TypeError):
                pass

        # Try brace-matching for nested JSON
        start = result_str.find('{"narrative"')
        if start == -1:
            start = result_str.find("{'narrative'")
        if start >= 0:
            depth = 0
            for i in range(start, len(result_str)):
                if result_str[i] == "{":
                    depth += 1
                elif result_str[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            parsed = json.loads(result_str[start:i + 1])
                            if isinstance(parsed, dict) and "narrative" in parsed:
                                return {
                                    "narrative": parsed.get("narrative", ""),
                                    "charts": parsed.get("charts", []),
                                }
                        except (json.JSONDecodeError, TypeError):
                            pass

        # Fallback: treat entire result as narrative
        logger.warning(
            "Failed to parse agent result as structured output — using raw text. "
            "Result starts with: %s",
            result_str[:200],
        )
        return {
            "narrative": result_str,
            "charts": [],
        }

    def run_agent(
        self,
        question: str,
        filters: Dict[str, Any],
        model_alias: str = "Fast",
        history: Optional[List[Dict]] = None,
        answer_styles: Optional[List[str]] = None,
        charts_enabled: bool = False,
        on_step: Optional[Callable[[str], None]] = None,
        tenant_slug: str = "default",
    ) -> Dict[str, Any]:
        """Run the agent with SQL, search, and analysis tools.

        Uses OpenSearch when available, falls back to PostgreSQL otherwise.

        Args:
            question: The user's question
            filters: Active filter context (datasets, brands, sentiments, etc.)
            model_alias: Model alias to use (e.g. "Fast", "Thinking")
            history: Chat history for context
            answer_styles: User-selected answering styles
            charts_enabled: Whether to encourage chart generation
            on_step: Callback invoked with status text for each agent step
            tenant_slug: Tenant identifier for OpenSearch index resolution

        Returns:
            Dict with "narrative" (str), "charts" (list), and "uids" (list) keys
        """
        try:
            tools, schema_desc, backend, shared_engine = _create_tools(
                filters, model_alias, tenant_slug,
                include_search=True, include_analyze=True,
            )
        except ConnectionError:
            return {"narrative": _DATA_UNAVAILABLE_MSG, "charts": [], "uids": []}

        # tools = [sql_tool, search_tool, analyze_tool]
        sql_tool, search_tool, analyze_tool = tools[0], tools[1], tools[2]

        try:
            charts_instruction = (
                _CHARTS_ENABLED_INSTRUCTION if charts_enabled
                else _CHARTS_DISABLED_INSTRUCTION
            )

            text_search_hint = (
                _OS_TEXT_SEARCH_HINT if backend == "opensearch"
                else _PG_TEXT_SEARCH_HINT
            )
            instructions = _UNIFIED_BASE_PROMPT.format(
                schema=schema_desc,
                active_filters=_describe_active_filters(filters, backend=backend),
                answering_style=_build_answering_style(answer_styles),
                charts_instruction=charts_instruction,
                text_search_hint=text_search_hint,
            )

            think_tool = ThinkTool()

            parsed = self._run_agent_inner(
                question=question,
                filters=filters,
                tools=[sql_tool, search_tool, analyze_tool, think_tool],
                instructions=instructions,
                model_alias=model_alias,
                history=history,
                on_step=on_step,
            )

            # Merge UIDs from all three tools
            all_uids: List[str] = []
            seen: set = set()
            for uid in (
                sql_tool.fetch_sample_uids(limit=50)
                + search_tool.collected_uids
                + analyze_tool.collected_uids
            ):
                if uid not in seen:
                    all_uids.append(uid)
                    seen.add(uid)
            parsed["uids"] = all_uids[:100]

            return parsed

        except Exception as e:
            logger.exception("Agent failed")
            return {
                "narrative": f"I encountered an error while analyzing the data: {str(e)}",
                "charts": [],
                "uids": [],
            }
        finally:
            sql_tool.cleanup()
            search_tool.cleanup()
            analyze_tool.cleanup()
            if shared_engine:
                shared_engine.dispose()

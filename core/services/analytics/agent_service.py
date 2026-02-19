"""
Analytics Agent Service.

Orchestrates a smolagents CodeAgent with the AnalyticsSQLTool to answer
data questions with exact statistics and optional chart data.
"""

import json
import logging
from typing import Any, Callable, Dict, List, Optional

from smolagents import CodeAgent

from core.services.analytics.litellm_model import RotatingKeyLiteLLMModel
from core.services.analytics.sql_tool import AnalyticsSQLTool

logger = logging.getLogger(__name__)

ANALYTICS_SYSTEM_PROMPT = """\
You are a data analytics agent for a consumer comment analysis system (CMRS).
You have access to a SQL tool that queries pre-filtered customer comments data.

Your job:
1. Run one or more SQL queries to compute exact statistics that answer the user's question.
2. Return a JSON object with two keys:
   - "narrative": A markdown-formatted analytical summary with exact numbers and percentages.
   - "charts": An array of chart objects for visual display (can be empty if no chart is needed).

Each chart object must have:
{
  "title": "Chart Title",
  "type": "bar" or "pie",
  "data": {
    "labels": ["Label1 (XX.X%)", "Label2 (YY.Y%)", ...],
    "data": [count1, count2, ...],
    "colors": ["#hex1", "#hex2", ...],
    "total": total_count
  }
}

Color guidelines:
- Positive sentiment: #28a745 (green)
- Negative sentiment: #dc3545 (red)
- Neutral sentiment: #6c757d (gray)
- Mixed sentiment: #fd7e14 (orange)
- General categories: use distinct colors like #007bff, #6f42c1, #17a2b8, #ffc107, #20c997, #e83e8c

Important rules:
- Always include percentage labels in chart labels, e.g. "Positive (52.3%)"
- Use bar charts for distributions with many categories (>4)
- Use pie charts for proportional breakdowns with few categories (<=4)
- Round percentages to 1 decimal place
- The narrative should reference exact numbers from your queries
- If the data is empty or has 0 rows, say so clearly
- ALWAYS print your final answer as a JSON object with the keys "narrative" and "charts"
"""


class AnalyticsAgentService:
    """Service that runs a smolagents CodeAgent for analytics queries."""

    def run_analytics(
        self,
        question: str,
        filters: Dict[str, Any],
        model_alias: str = "Fast",
        history: Optional[List[Dict]] = None,
        on_step: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Run the analytics agent and return structured results.

        Args:
            question: The user's analytics question
            filters: Active filter context (datasets, brands, sentiments, etc.)
            model_alias: Model alias to use (e.g. "Fast", "Thinking")
            history: Chat history for context
            on_step: Optional callback invoked with status text for each agent step

        Returns:
            Dict with "narrative" (str) and "charts" (list) keys
        """
        sql_tool = AnalyticsSQLTool(filters=filters)

        try:
            llm_model = RotatingKeyLiteLLMModel(model_alias=model_alias)

            agent = CodeAgent(
                tools=[sql_tool],
                model=llm_model,
                max_steps=10,
                additional_authorized_imports=["json", "math", "statistics", "collections"],
            )

            # Build prompt with history context if available
            prompt = question
            if history:
                history_text = "\n".join(
                    f"{msg.get('role', 'user')}: {msg.get('content', '')}"
                    for msg in history[-5:]  # Last 5 messages for context
                )
                prompt = f"Recent conversation:\n{history_text}\n\nCurrent question: {question}"

            prompt += (
                "\n\nRemember: your final answer must be a JSON object with "
                '"narrative" (markdown string) and "charts" (array) keys. '
                "Print it as your final answer."
            )

            if on_step:
                on_step("Analytics agent starting analysis...")

            result = agent.run(prompt, additional_notes=ANALYTICS_SYSTEM_PROMPT)

            return self._parse_result(result)

        except Exception as e:
            logger.exception("Analytics agent failed")
            return {
                "narrative": f"I encountered an error while analyzing the data: {str(e)}",
                "charts": [],
            }
        finally:
            sql_tool.cleanup()

    def _parse_result(self, result: Any) -> Dict[str, Any]:
        """Parse the agent's output into structured format."""
        if isinstance(result, dict):
            return {
                "narrative": result.get("narrative", str(result)),
                "charts": result.get("charts", []),
            }

        result_str = str(result)

        # Try to extract JSON from the result
        try:
            # Try direct parse
            parsed = json.loads(result_str)
            if isinstance(parsed, dict) and "narrative" in parsed:
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass

        # Try to find JSON block in markdown code fences
        import re
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", result_str, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                if isinstance(parsed, dict) and "narrative" in parsed:
                    return parsed
            except (json.JSONDecodeError, TypeError):
                pass

        # Try to find raw JSON object in the text
        brace_match = re.search(r"\{[^{}]*\"narrative\"[^{}]*\}", result_str, re.DOTALL)
        if not brace_match:
            # Try a more permissive search for nested JSON
            start = result_str.find('{"narrative"')
            if start == -1:
                start = result_str.find("{'narrative'")
            if start >= 0:
                # Find the matching closing brace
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
                                    return parsed
                            except (json.JSONDecodeError, TypeError):
                                pass
                            break

        # Fallback: treat entire result as narrative
        return {
            "narrative": result_str,
            "charts": [],
        }

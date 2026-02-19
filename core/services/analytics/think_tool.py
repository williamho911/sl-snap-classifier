"""
Think tool for the AMA agent.

Gives the agent a scratchpad to reason through complex problems
without taking any external action. The agent calls this tool to
organize its thoughts, plan multi-step strategies, or work through
calculations before deciding which data tool to use next.
"""

from smolagents import Tool


class ThinkTool(Tool):
    """Use this tool to think, reflect, and plan your next steps.

    Call this when you need to reason through a complex question,
    break down a multi-part problem, or decide which tools to use.
    Your thought is recorded and returned to you for reference.
    """

    name = "think"
    description = (
        "Use this tool to think and reason about the problem before acting. "
        "Call it to break down complex questions, plan your approach, "
        "interpret results from previous tool calls, or decide what to do next. "
        "Your thought is returned back to you — it does not query any data."
    )
    inputs = {
        "thought": {
            "type": "string",
            "description": "Your reasoning, analysis, or plan.",
        },
    }
    output_type = "string"

    def forward(self, thought: str) -> str:
        return thought

"""
End-to-end tests for the AMA agent flow.

Covers:
  - Tool-level behavior (SQL, search, analyze)
  - Agent service orchestration (run_agent)
  - Celery task flow (process_ama_agent)
  - SSE event ordering & content
  - Regression tests for known bugs

All external dependencies (DB, Redis, LLM) are mocked.
"""

import json
import os
import pytest
from unittest.mock import MagicMock, patch, call, PropertyMock

# Pre-import the worker module with validate_llm_providers() mocked out.
# This is needed because worker/__init__.py calls config.validate_llm_providers()
# at import time, and the _parse_api_keys mock-detection hack returns [] for all
# API keys when called from a unittest.mock stack frame — causing validation to
# fail even when real keys are present.  By pre-importing here, the module is
# cached and @patch decorators on worker.tasks.* won't trigger a re-import.
from unittest.mock import patch as _patch
with _patch("core.config.Config.validate_llm_providers"):
    import worker  # noqa: F401
    import worker.tasks.ama_agent  # noqa: F401


# ============================================================================
# Helpers
# ============================================================================

SAMPLE_FILTERS = {
    "datasets": ["Dataset A"],
    "brands": ["Brand X"],
    "start_date": "2025-01-01",
    "end_date": "2025-12-31",
}


def _make_mock_engine():
    """Create a mock SQLAlchemy engine + connection that returns rows."""
    engine = MagicMock()
    conn = MagicMock()
    conn.__enter__ = MagicMock(return_value=conn)
    conn.__exit__ = MagicMock(return_value=False)
    engine.connect.return_value = conn
    return engine, conn


def _make_db_result(columns, rows):
    """Create a mock SQLAlchemy result object."""
    result = MagicMock()
    result.keys.return_value = columns
    result.fetchall.return_value = rows
    return result


# ============================================================================
# 1. SQL Tool Tests
# ============================================================================

class TestAnalyticsSQLTool:
    """Tests for the sql_query tool."""

    @patch("core.services.analytics.sql_tool.create_engine")
    @patch("core.services.analytics.sql_tool._build_sync_database_url", return_value="postgresql://test")
    def _make_tool(self, mock_url, mock_engine_factory):
        engine, conn = _make_mock_engine()
        mock_engine_factory.return_value = engine
        from core.services.analytics.sql_tool import AnalyticsSQLTool
        tool = AnalyticsSQLTool(filters=SAMPLE_FILTERS)
        return tool, engine, conn

    def test_rejects_non_select(self):
        tool, _, _ = self._make_tool()
        assert "Error: Only SELECT" in tool.forward("DELETE FROM comments")

    def test_rejects_forbidden_statements(self):
        tool, _, _ = self._make_tool()
        result = tool.forward("SELECT * FROM filtered_comments; DROP TABLE comments")
        assert "forbidden" in result.lower()

    def test_auto_appends_limit(self):
        tool, engine, conn = self._make_tool()
        conn.execute.side_effect = [None, None, _make_db_result(["cnt"], [(42,)])]

        tool.forward("SELECT COUNT(*) AS cnt FROM filtered_comments")

        # The third execute call is the actual query
        actual_sql = conn.execute.call_args_list[2][0][0].text
        assert "LIMIT" in actual_sql

    def test_does_not_double_limit(self):
        tool, engine, conn = self._make_tool()
        conn.execute.side_effect = [None, None, _make_db_result(["cnt"], [(42,)])]

        tool.forward("SELECT COUNT(*) AS cnt FROM filtered_comments LIMIT 10")

        actual_sql = conn.execute.call_args_list[2][0][0].text
        # Should NOT have two LIMIT clauses
        assert actual_sql.upper().count("LIMIT") == 1

    def test_returns_csv_format(self):
        tool, engine, conn = self._make_tool()
        rows = [("uid1", "Positive"), ("uid2", "Negative")]
        conn.execute.side_effect = [None, None, _make_db_result(["uid", "sentiment"], rows)]

        result = tool.forward("SELECT uid, sentiment FROM filtered_comments LIMIT 10")

        assert "2 rows returned:" in result
        assert "uid, sentiment" in result
        assert "uid1, Positive" in result
        assert "uid2, Negative" in result

    def test_collects_uids(self):
        tool, engine, conn = self._make_tool()
        rows = [("uid1", "Positive"), ("uid2", "Negative")]
        conn.execute.side_effect = [None, None, _make_db_result(["uid", "sentiment"], rows)]

        tool.forward("SELECT uid, sentiment FROM filtered_comments LIMIT 10")

        assert tool.collected_uids == ["uid1", "uid2"]

    def test_empty_result(self):
        tool, engine, conn = self._make_tool()
        conn.execute.side_effect = [None, None, _make_db_result(["cnt"], [])]

        result = tool.forward("SELECT COUNT(*) FROM filtered_comments LIMIT 10")
        assert "0 rows" in result

    def test_read_only_transaction(self):
        tool, engine, conn = self._make_tool()
        conn.execute.side_effect = [None, None, _make_db_result(["cnt"], [(1,)])]

        tool.forward("SELECT COUNT(*) FROM filtered_comments LIMIT 10")

        # First two calls should be SET TRANSACTION READ ONLY and SET statement_timeout
        first_call_sql = conn.execute.call_args_list[0][0][0].text
        assert "READ ONLY" in first_call_sql

    def test_statement_timeout(self):
        tool, engine, conn = self._make_tool()
        conn.execute.side_effect = [None, None, _make_db_result(["cnt"], [(1,)])]

        tool.forward("SELECT COUNT(*) FROM filtered_comments LIMIT 10")

        second_call_sql = conn.execute.call_args_list[1][0][0].text
        assert "statement_timeout" in second_call_sql

    def test_cleanup_disposes_engine(self):
        tool, engine, _ = self._make_tool()
        tool.cleanup()
        engine.dispose.assert_called_once()


# ============================================================================
# 2. Search Tool Tests
# ============================================================================

class TestSearchCommentsTool:
    """Tests for the search_comments tool."""

    @patch("core.services.analytics.search_tool.create_engine")
    @patch("core.services.analytics.search_tool._build_sync_database_url", return_value="postgresql://test")
    def _make_tool(self, mock_url, mock_engine_factory):
        engine, conn = _make_mock_engine()
        mock_engine_factory.return_value = engine
        from core.services.analytics.search_tool import SearchCommentsTool
        tool = SearchCommentsTool(filters=SAMPLE_FILTERS)
        return tool, engine, conn

    def test_empty_query_rejected(self):
        tool, _, _ = self._make_tool()
        assert "Error" in tool.forward("")

    def test_uses_fulltext_and_ilike(self):
        tool, engine, conn = self._make_tool()
        rows = [("uid1", "Positive", "2025-03-01", "credit card issue")]
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "date", "comment"], rows
        )]

        tool.forward("credit")

        # The query SQL should contain both tsvector and ILIKE
        query_sql = conn.execute.call_args_list[2][0][0].text
        assert "to_tsvector" in query_sql
        assert "ILIKE" in query_sql

    def test_uses_simple_text_config(self):
        """Regression: must use 'simple' config for multilingual support, not 'english'."""
        tool, engine, conn = self._make_tool()
        rows = [("uid1", "Positive", "2025-03-01", "test comment")]
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "date", "comment"], rows
        )]

        tool.forward("test")

        query_sql = conn.execute.call_args_list[2][0][0].text
        assert "'simple'" in query_sql
        # Must NOT use 'english' config
        assert "'english'" not in query_sql

    def test_respects_max_limit(self):
        tool, engine, conn = self._make_tool()
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "date", "comment"], []
        )]

        # Request more than max
        tool.forward("test", limit=999)

        # Params are passed as 2nd positional arg: conn.execute(text(sql), params_dict)
        params = conn.execute.call_args_list[2][0][1]
        assert params["search_limit"] <= 200

    def test_collects_uids(self):
        tool, engine, conn = self._make_tool()
        rows = [
            ("uid1", "Positive", "2025-03-01", "comment 1"),
            ("uid2", "Negative", "2025-03-02", "comment 2"),
        ]
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "date", "comment"], rows
        )]

        tool.forward("test")
        assert tool.collected_uids == ["uid1", "uid2"]

    def test_no_results_message(self):
        tool, engine, conn = self._make_tool()
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "date", "comment"], []
        )]

        result = tool.forward("nonexistent_term_xyz")
        assert "No comments found" in result

    def test_output_format(self):
        tool, engine, conn = self._make_tool()
        rows = [("uid42", "Negative", "2025-06-15", "terrible service")]
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "date", "comment"], rows
        )]

        result = tool.forward("terrible")
        assert "[UID: uid42]" in result
        assert "[Negative]" in result
        assert "terrible service" in result

    def test_cleanup_disposes_engine(self):
        tool, engine, _ = self._make_tool()
        tool.cleanup()
        engine.dispose.assert_called_once()


# ============================================================================
# 3. Analyze Tool Tests
# ============================================================================

class TestAnalyzeCommentsTool:
    """Tests for the analyze_comments deep analysis tool."""

    @patch("core.services.analytics.analyze_tool.create_engine")
    @patch("core.services.analytics.analyze_tool._build_sync_database_url", return_value="postgresql://test")
    def _make_tool(self, mock_url, mock_engine_factory):
        engine, conn = _make_mock_engine()
        mock_engine_factory.return_value = engine
        from core.services.analytics.analyze_tool import AnalyzeCommentsTool
        tool = AnalyzeCommentsTool(filters=SAMPLE_FILTERS, model_alias="Fast")
        return tool, engine, conn

    def test_empty_question_rejected(self):
        tool, _, _ = self._make_tool()
        assert "Error" in tool.forward("")

    def test_no_comments_returns_message(self):
        tool, engine, conn = self._make_tool()
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "comment"], []
        )]

        result = tool.forward("Why are customers negative?")
        assert "No comments found" in result

    @patch("core.services.analytics.analyze_tool._analyze_one_chunk")
    def test_chunks_comments_correctly(self, mock_analyze_chunk):
        tool, engine, conn = self._make_tool()

        # Generate 1000 rows — should produce ceil(1000/400) = 3 chunks
        rows = [(f"uid{i}", "Positive", f"comment {i}") for i in range(1000)]
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "comment"], rows
        )]
        mock_analyze_chunk.return_value = "Chunk analysis result"

        result = tool.forward("What are the main themes?")

        # Should have called _analyze_one_chunk 3 times (1000 / 400 = 2.5 → 3)
        assert mock_analyze_chunk.call_count == 3
        assert "1,000 comments" in result
        assert "3 segments" in result

    @patch("core.services.analytics.analyze_tool._analyze_one_chunk")
    def test_collects_all_uids(self, mock_analyze_chunk):
        tool, engine, conn = self._make_tool()

        rows = [(f"uid{i}", "Positive", f"comment {i}") for i in range(5)]
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "comment"], rows
        )]
        mock_analyze_chunk.return_value = "Analysis result"

        tool.forward("Question?")
        assert len(tool.collected_uids) == 5
        assert "uid0" in tool.collected_uids
        assert "uid4" in tool.collected_uids

    @patch("core.services.analytics.analyze_tool._analyze_one_chunk")
    def test_handles_chunk_failure(self, mock_analyze_chunk):
        tool, engine, conn = self._make_tool()

        rows = [(f"uid{i}", "Positive", f"comment {i}") for i in range(5)]
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "comment"], rows
        )]
        mock_analyze_chunk.side_effect = Exception("LLM error")

        result = tool.forward("Question?")
        # Should handle gracefully, not crash
        assert "Error in segment" in result or "segments" in result

    @patch("core.services.analytics.analyze_tool._analyze_one_chunk")
    def test_rate_limit_second_call(self, mock_analyze_chunk):
        """analyze_comments should only allow one invocation per agent run."""
        tool, engine, conn = self._make_tool()

        rows = [(f"uid{i}", "Positive", f"comment {i}") for i in range(5)]
        conn.execute.side_effect = [None, None, _make_db_result(
            ["uid", "sentiment", "comment"], rows
        )]
        mock_analyze_chunk.return_value = "Analysis result"

        # First call should succeed
        result1 = tool.forward("What are the themes?")
        assert "Analysis result" in result1 or "comments" in result1

        # Second call should be rate-limited
        result2 = tool.forward("What else?")
        assert "can only be called once" in result2

    def test_chunk_size_is_400(self):
        """Regression: chunk size must match old RAG pipeline (~400 rows)."""
        from core.services.analytics.analyze_tool import _CHUNK_SIZE
        assert _CHUNK_SIZE == 400

    def test_max_comments_is_50k(self):
        """Regression: max comments must match old RAG pipeline (50K)."""
        from core.services.analytics.analyze_tool import _MAX_COMMENTS
        assert _MAX_COMMENTS == 50_000

    def test_cleanup_disposes_engine(self):
        tool, engine, _ = self._make_tool()
        tool.cleanup()
        engine.dispose.assert_called_once()


# ============================================================================
# 4. CTE Filter Builder Tests
# ============================================================================

class TestBuildCteSQL:
    """Tests for the shared CTE filter builder."""

    def test_empty_filters(self):
        from core.services.analytics.sql_tool import _build_cte_sql
        cte_sql, params = _build_cte_sql({})
        assert "WITH filtered_comments AS" in cte_sql
        assert "c.has_error = false" in cte_sql
        assert params == {}

    def test_datasets_filter(self):
        from core.services.analytics.sql_tool import _build_cte_sql
        cte_sql, params = _build_cte_sql({"datasets": ["DS1", "DS2"]})
        assert "d.name = ANY(:datasets)" in cte_sql
        assert params["datasets"] == ["DS1", "DS2"]

    def test_brands_filter(self):
        from core.services.analytics.sql_tool import _build_cte_sql
        cte_sql, params = _build_cte_sql({"brands": ["Brand A"]})
        assert "brand_name" in cte_sql
        assert params["brands"] == ["Brand A"]

    def test_sentiments_capitalized(self):
        from core.services.analytics.sql_tool import _build_cte_sql
        _, params = _build_cte_sql({"sentiments": ["positive", "negative"]})
        assert params["sentiments"] == ["Positive", "Negative"]

    def test_categories_filter(self):
        from core.services.analytics.sql_tool import _build_cte_sql
        cte_sql, params = _build_cte_sql({"categories": ["Service"]})
        assert "category_name" in cte_sql
        assert params["categories"] == ["Service"]

    def test_products_filter(self):
        from core.services.analytics.sql_tool import _build_cte_sql
        cte_sql, params = _build_cte_sql({"products": ["Product X"]})
        assert "product_name" in cte_sql
        assert params["products"] == ["Product X"]

    def test_date_range_filter(self):
        from core.services.analytics.sql_tool import _build_cte_sql
        cte_sql, params = _build_cte_sql({
            "start_date": "2025-01-01",
            "end_date": "2025-12-31",
        })
        assert "comment_date >= :start_date" in cte_sql
        assert "comment_date <= :end_date" in cte_sql

    def test_end_date_set_to_end_of_day(self):
        from core.services.analytics.sql_tool import _build_cte_sql
        _, params = _build_cte_sql({"end_date": "2025-06-15"})
        end = params["end_date"]
        assert end.hour == 23
        assert end.minute == 59
        assert end.second == 59

    def test_all_filters_combined(self):
        from core.services.analytics.sql_tool import _build_cte_sql
        cte_sql, params = _build_cte_sql({
            "datasets": ["DS1"],
            "brands": ["B1"],
            "sentiments": ["positive"],
            "categories": ["Cat1"],
            "products": ["Prod1"],
            "start_date": "2025-01-01",
            "end_date": "2025-12-31",
        })
        assert "d.name = ANY(:datasets)" in cte_sql
        assert "brand_name" in cte_sql
        assert "main_sentiment" in cte_sql
        assert "category_name" in cte_sql
        assert "product_name" in cte_sql
        assert "comment_date >=" in cte_sql
        assert "comment_date <=" in cte_sql


# ============================================================================
# 5. Agent Service Tests
# ============================================================================

class TestAgentServiceRunAgent:
    """Tests for AnalyticsAgentService.run_agent()."""

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_creates_all_three_tools(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        service.run_agent(question="test", filters=SAMPLE_FILTERS)

        shared_engine = MockCreateEngine.return_value
        MockSQL.assert_called_once_with(filters=SAMPLE_FILTERS, engine=shared_engine)
        MockSearch.assert_called_once_with(filters=SAMPLE_FILTERS, engine=shared_engine)
        MockAnalyze.assert_called_once_with(filters=SAMPLE_FILTERS, model_alias="Fast", engine=shared_engine)

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_passes_all_tools_to_agent(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        sql_inst = MockSQL.return_value
        search_inst = MockSearch.return_value
        analyze_inst = MockAnalyze.return_value
        sql_inst.fetch_sample_uids.return_value = []
        search_inst.collected_uids = []
        analyze_inst.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        service.run_agent(question="test", filters=SAMPLE_FILTERS)

        # ToolCallingAgent should receive all 4 tools (sql, search, analyze, think)
        agent_kwargs = MockAgent.call_args
        tools = agent_kwargs.kwargs.get("tools") or agent_kwargs[1].get("tools")
        assert len(tools) == 4
        assert sql_inst in tools
        assert search_inst in tools
        assert analyze_inst in tools
        # Think tool is created inline, just check it's there by name
        tool_names = [getattr(t, "name", None) for t in tools]
        assert "think" in tool_names

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_charts_enabled_prompt(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        service.run_agent(
            question="test", filters=SAMPLE_FILTERS, charts_enabled=True,
        )

        instructions = MockAgent.call_args.kwargs.get("instructions", "")
        assert "charts enabled" in instructions.lower() or "include chart data" in instructions.lower()

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_charts_disabled_prompt(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        service.run_agent(
            question="test", filters=SAMPLE_FILTERS, charts_enabled=False,
        )

        instructions = MockAgent.call_args.kwargs.get("instructions", "")
        assert "focus on narrative" in instructions.lower() or "only include charts if" in instructions.lower()

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_merges_uids_from_all_tools(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        MockSQL.return_value.fetch_sample_uids.return_value = ["uid1", "uid2"]
        MockSearch.return_value.collected_uids = ["uid3", "uid2"]  # uid2 is duplicate
        MockAnalyze.return_value.collected_uids = ["uid4", "uid1"]  # uid1 is duplicate

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        result = service.run_agent(question="test", filters=SAMPLE_FILTERS)

        uids = result["uids"]
        # Should be deduplicated, order preserved
        assert uids == ["uid1", "uid2", "uid3", "uid4"]

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_cleanup_called_on_success(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        service.run_agent(question="test", filters=SAMPLE_FILTERS)

        MockSQL.return_value.cleanup.assert_called_once()
        MockSearch.return_value.cleanup.assert_called_once()
        MockAnalyze.return_value.cleanup.assert_called_once()
        # Shared engine should also be disposed
        MockCreateEngine.return_value.dispose.assert_called_once()

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_cleanup_called_on_error(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.side_effect = RuntimeError("Agent crashed")
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        result = service.run_agent(question="test", filters=SAMPLE_FILTERS)

        # Should not raise, should return error narrative
        assert "error" in result["narrative"].lower()
        # Cleanup still called
        MockSQL.return_value.cleanup.assert_called_once()
        MockSearch.return_value.cleanup.assert_called_once()
        MockAnalyze.return_value.cleanup.assert_called_once()

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_parses_dict_result(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = {
            "narrative": "## Analysis\nFound 42 mentions.",
            "charts": [{"title": "Sentiment", "type": "pie", "data": {"labels": ["Pos"], "data": [42]}}],
        }
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        result = service.run_agent(question="test", filters=SAMPLE_FILTERS)

        assert "42 mentions" in result["narrative"]
        assert len(result["charts"]) == 1
        assert result["charts"][0]["title"] == "Sentiment"

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_parses_json_string_result(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = json.dumps({
            "narrative": "Found 10 results.",
            "charts": [],
        })
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        result = service.run_agent(question="test", filters=SAMPLE_FILTERS)

        assert "Found 10 results" in result["narrative"]

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_plain_text_fallback(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        """When agent returns plain text (not JSON), it becomes the narrative."""
        MockAgent.return_value.run.return_value = "Just a plain text answer."
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        result = service.run_agent(question="test", filters=SAMPLE_FILTERS)

        assert result["narrative"] == "Just a plain text answer."
        assert result["charts"] == []

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_prompt_contains_multilingual_instructions(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        """Regression: prompt must include Chinese search instructions."""
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        service.run_agent(question="test", filters=SAMPLE_FILTERS)

        instructions = MockAgent.call_args.kwargs.get("instructions", "")
        assert "Chinese" in instructions or "Cantonese" in instructions
        assert "信用" in instructions or "multilingual" in instructions.lower()

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_prompt_uses_final_answer(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        """Regression: prompt must instruct agent to use final_answer(), not print JSON."""
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        service.run_agent(question="test", filters=SAMPLE_FILTERS)

        instructions = MockAgent.call_args.kwargs.get("instructions", "")
        assert "final_answer" in instructions
        assert "Do NOT return a dict" in instructions or "Do NOT print JSON" in instructions

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_prompt_describes_all_three_tools(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        service.run_agent(question="test", filters=SAMPLE_FILTERS)

        instructions = MockAgent.call_args.kwargs.get("instructions", "")
        assert "sql_query" in instructions
        assert "search_comments" in instructions
        assert "analyze_comments" in instructions

    @patch("core.services.analytics.agent_service.create_engine")
    @patch("core.services.analytics.agent_service.AnalyzeCommentsTool")
    @patch("core.services.analytics.agent_service.SearchCommentsTool")
    @patch("core.services.analytics.agent_service.AnalyticsSQLTool")
    @patch("core.services.analytics.agent_service.RotatingKeyLiteLLMModel")
    @patch("core.services.analytics.agent_service.ToolCallingAgent")
    def test_history_included_in_prompt(self, MockAgent, MockLLM, MockSQL, MockSearch, MockAnalyze, MockCreateEngine):
        MockAgent.return_value.run.return_value = {"narrative": "test", "charts": []}
        MockSQL.return_value.fetch_sample_uids.return_value = []
        MockSearch.return_value.collected_uids = []
        MockAnalyze.return_value.collected_uids = []

        from core.services.analytics.agent_service import AnalyticsAgentService
        service = AnalyticsAgentService()
        history = [
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"},
        ]
        service.run_agent(question="follow up", filters=SAMPLE_FILTERS, history=history)

        prompt = MockAgent.return_value.run.call_args[0][0]
        assert "Previous question" in prompt
        assert "follow up" in prompt


# ============================================================================
# 6. Celery Task Tests (process_ama_agent)
# ============================================================================

class TestProcessAmaAgent:
    """Tests for the AMA agent Celery task."""

    def _get_task(self):
        """Get the Celery task with a mocked request context.
        Returns the .run bound method so we can call it with just the task kwargs
        (self is already bound to the task instance)."""
        from worker.tasks.ama_agent import process_ama_agent
        process_ama_agent.request.id = "task-12345678"
        return process_ama_agent.run

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.ai_processing_service.stream_synthesis_with_gemini")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_full_success_flow(self, MockRedis, mock_synth, MockService, mock_asyncio, mock_time):
        """Test the happy path: agent → synthesis → complete."""
        mock_time.time.side_effect = [100.0, 130.0, 130.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.return_value = None
        mock_loop.run_until_complete.side_effect = [
            None,  # get_query_status
            None,  # set_query_status
            None,  # set_query_status completed
            None,  # add_message
        ]

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False
        service_inst = MockService.return_value
        service_inst.run_agent.return_value = {
            "narrative": "Found 42 mentions of credits.",
            "charts": [{"title": "Credits", "type": "pie", "data": {"labels": ["Yes"], "data": [42]}}],
            "uids": ["uid1", "uid2"],
        }
        mock_synth.return_value = "## Credits Analysis\nThere were ~42 mentions."

        run = self._get_task()

        result = run(
            query_id="q-123",
            question="How many mentions of credits?",
            filters=SAMPLE_FILTERS,
            model="Fast",
            charts_enabled=True,
            chat_id="chat-1",
            message_sequence=2,
            user_id="user-1",
        )

        assert result["status"] == "completed"

        # Verify SSE event types present
        publish_calls = [c[0] for c in stream_mgr.publish_message.call_args_list]
        event_types = [c[1] for c in publish_calls]
        assert "segment_progress" in event_types
        assert "analysis_complete" in event_types
        assert "raw_data_complete" in event_types
        assert "answer_start" in event_types
        assert "chart_data" in event_types
        assert "complete" in event_types

        # Verify chart_data payload
        chart_call = [c for c in stream_mgr.publish_message.call_args_list
                      if c[0][1] == "chart_data"]
        assert len(chart_call) == 1
        chart_payload = json.loads(chart_call[0][0][2])
        assert chart_payload[0]["title"] == "Credits"

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.ai_processing_service.stream_synthesis_with_gemini")
    @patch("core.services.ai_processing_service.determine_model_complexity_and_route")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_auto_routing_uses_complexity_router(self, MockRedis, mock_route, mock_synth, MockService, mock_asyncio, mock_time):
        """Auto Routing must call the complexity router and use the routed model."""
        mock_time.time.side_effect = [100.0, 130.0, 130.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.return_value = None
        mock_loop.run_until_complete.side_effect = [None, None, None]

        # Router returns "Thinking" for a complex query
        mock_route.return_value = (
            "gemini/gemini-3-flash-preview", "Thinking",
            "Deep analysis needed", "Needs full data", True
        )

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False
        service_inst = MockService.return_value
        service_inst.run_agent.return_value = {
            "narrative": "test", "charts": [], "uids": [],
        }
        mock_synth.return_value = "Synthesized answer."

        run = self._get_task()

        run(
            query_id="q-123",
            question="Analyze the root causes of negative sentiment",
            filters=SAMPLE_FILTERS,
            model="Auto Routing",
        )

        # Router should have been called
        mock_route.assert_called_once()

        # Agent should receive "Thinking" (from router), not hardcoded "Fast"
        agent_call = service_inst.run_agent.call_args
        assert agent_call.kwargs.get("model_alias") == "Thinking"

        # Synthesis should also receive "Thinking"
        synth_call = mock_synth.call_args
        synth_model = synth_call[0][4]  # 5th positional arg is model_name
        assert synth_model == "Thinking"

        # routing_info SSE event should have been published
        publish_calls = [c[0] for c in stream_mgr.publish_message.call_args_list]
        routing_events = [c for c in publish_calls if c[1] == "routing_info"]
        assert len(routing_events) == 1
        routing_payload = json.loads(routing_events[0][2])
        assert routing_payload["model_alias"] == "Thinking"
        assert routing_payload["requires_data"] is True

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.litellm_client.llm_completion_stream")
    @patch("core.services.ai_processing_service.determine_model_complexity_and_route")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_auto_routing_chat_only_skips_agent(self, MockRedis, mock_route, mock_stream, mock_asyncio, mock_time):
        """When router says requires_data=False, skip agent and use chat-only path."""
        mock_time.time.side_effect = [100.0, 105.0, 105.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.return_value = None
        mock_loop.run_until_complete.side_effect = [None, None, None]

        # Router says this is a greeting — no data needed
        mock_route.return_value = (
            "gemini/gemini-2.5-flash-lite", "Basic",
            "Simple greeting", "No data needed", False
        )

        # LLM stream returns greeting chunks
        mock_stream.return_value = iter(["Hello! ", "I can help you ", "analyze your data."])

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False
        run = self._get_task()

        result = run(
            query_id="q-123",
            question="Hello",
            filters=SAMPLE_FILTERS,
            model="Auto Routing",
            history=[],
        )

        assert result["status"] == "completed"

        # Verify the agent was NOT called (no AnalyticsAgentService import)
        publish_calls = [c[0] for c in stream_mgr.publish_message.call_args_list]
        event_types = [c[1] for c in publish_calls]

        # Should still have complete SSE flow
        assert "analysis_complete" in event_types
        assert "raw_data_complete" in event_types
        assert "answer_start" in event_types
        assert "answer_chunk" in event_types
        assert "complete" in event_types

        # raw_data_complete should be empty (no UIDs)
        raw_data_call = [c for c in publish_calls if c[1] == "raw_data_complete"]
        assert json.loads(raw_data_call[0][2]) == []

        # answer_chunk should contain the greeting
        answer_chunks = [c for c in stream_mgr.publish_message.call_args_list if c[0][1] == "answer_chunk"]
        full_answer = "".join(c[0][2] for c in answer_chunks)
        assert "Hello" in full_answer or "help" in full_answer

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.ai_processing_service.stream_synthesis_with_gemini")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_raw_data_contains_uids(self, MockRedis, mock_synth, MockService, mock_asyncio, mock_time):
        mock_time.time.side_effect = [100.0, 130.0, 130.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.return_value = None
        mock_loop.run_until_complete.side_effect = [None, None, None]

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False
        service_inst = MockService.return_value
        service_inst.run_agent.return_value = {
            "narrative": "test", "charts": [], "uids": ["uid1", "uid2", "uid3"],
        }
        mock_synth.return_value = "answer"

        run = self._get_task()

        run(query_id="q-123", question="test", filters=SAMPLE_FILTERS)

        raw_data_call = [c for c in stream_mgr.publish_message.call_args_list
                         if c[0][1] == "raw_data_complete"]
        assert len(raw_data_call) == 1
        payload = json.loads(raw_data_call[0][0][2])
        assert len(payload) == 1
        assert payload[0]["UIDs"] == ["uid1", "uid2", "uid3"]

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.ai_processing_service.stream_synthesis_with_gemini")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_synthesis_failure_falls_back_to_narrative(self, MockRedis, mock_synth, MockService, mock_asyncio, mock_time):
        mock_time.time.side_effect = [100.0, 130.0, 130.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.return_value = None
        mock_loop.run_until_complete.side_effect = [None, None, None]

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False
        service_inst = MockService.return_value
        service_inst.run_agent.return_value = {
            "narrative": "Agent's raw narrative with data.",
            "charts": [], "uids": [],
        }
        mock_synth.side_effect = Exception("Synthesis failed")

        run = self._get_task()

        result = run(query_id="q-123", question="test", filters=SAMPLE_FILTERS)

        assert result["status"] == "completed"

        answer_chunks = [c for c in stream_mgr.publish_message.call_args_list
                         if c[0][1] == "answer_chunk"]
        assert len(answer_chunks) >= 1
        assert "Agent's raw narrative" in answer_chunks[-1][0][2]

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.ai_processing_service.stream_synthesis_with_gemini")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_no_charts_when_empty(self, MockRedis, mock_synth, MockService, mock_asyncio, mock_time):
        """chart_data event should NOT be sent when charts array is empty."""
        mock_time.time.side_effect = [100.0, 130.0, 130.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.return_value = None
        mock_loop.run_until_complete.side_effect = [None, None, None]

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False
        service_inst = MockService.return_value
        service_inst.run_agent.return_value = {
            "narrative": "No charts needed.", "charts": [], "uids": [],
        }
        mock_synth.return_value = "answer"

        run = self._get_task()

        run(query_id="q-123", question="test", filters=SAMPLE_FILTERS)

        chart_calls = [c for c in stream_mgr.publish_message.call_args_list
                       if c[0][1] == "chart_data"]
        assert len(chart_calls) == 0

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.ai_processing_service.stream_synthesis_with_gemini")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_complete_payload_includes_token_usage(self, MockRedis, mock_synth, MockService, mock_asyncio, mock_time):
        """Complete SSE event must include aggregated token usage from agent + tools."""
        mock_time.time.side_effect = [100.0, 130.0, 130.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.return_value = None
        mock_loop.run_until_complete.side_effect = [None, None, None]

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False
        service_inst = MockService.return_value
        service_inst.run_agent.return_value = {
            "narrative": "Found 42 mentions.",
            "charts": [],
            "uids": [],
            "agent_token_usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "total_tokens": 1200,
            },
            "tool_token_usage": [
                {"prompt_tokens": 500, "completion_tokens": 100, "total_tokens": 600},
                {"prompt_tokens": 300, "completion_tokens": 50, "total_tokens": 350},
            ],
        }
        mock_synth.return_value = "Synthesized answer."

        run = self._get_task()

        result = run(
            query_id="q-usage",
            question="How many mentions?",
            filters=SAMPLE_FILTERS,
            model="Fast",
        )

        assert result["status"] == "completed"

        # Find the complete event and parse its JSON payload
        complete_calls = [c for c in stream_mgr.publish_message.call_args_list
                          if c[0][1] == "complete"]
        assert len(complete_calls) == 1
        payload = json.loads(complete_calls[0][0][2])

        assert "usage" in payload
        usage = payload["usage"]
        # agent (1000+200) + tool1 (500+100) + tool2 (300+50)
        assert usage["prompt_tokens"] == 1800
        assert usage["completion_tokens"] == 350
        assert usage["total_tokens"] == 2150

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.ai_processing_service.stream_synthesis_with_gemini")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_complete_payload_includes_tenant_slug(self, MockRedis, mock_synth, MockService, mock_asyncio, mock_time):
        """Complete SSE event must include tenant_slug for credit resolution."""
        mock_time.time.side_effect = [100.0, 130.0, 130.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.return_value = None
        mock_loop.run_until_complete.side_effect = [None, None, None]

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False
        service_inst = MockService.return_value
        service_inst.run_agent.return_value = {
            "narrative": "test", "charts": [], "uids": [],
        }
        mock_synth.return_value = "answer"

        run = self._get_task()

        run(
            query_id="q-tenant",
            question="test",
            filters=SAMPLE_FILTERS,
            tenant_slug="acme-corp",
        )

        complete_calls = [c for c in stream_mgr.publish_message.call_args_list
                          if c[0][1] == "complete"]
        payload = json.loads(complete_calls[0][0][2])
        assert payload["tenant_slug"] == "acme-corp"

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.ai_processing_service.stream_synthesis_with_gemini")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_complete_payload_no_usage_when_collector_empty(self, MockRedis, mock_synth, MockService, mock_asyncio, mock_time):
        """When no token usage is collected, complete payload should omit usage field."""
        mock_time.time.side_effect = [100.0, 130.0, 130.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.return_value = None
        mock_loop.run_until_complete.side_effect = [None, None, None]

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False
        service_inst = MockService.return_value
        service_inst.run_agent.return_value = {
            "narrative": "test", "charts": [], "uids": [],
        }
        mock_synth.return_value = "answer"

        run = self._get_task()

        run(query_id="q-no-usage", question="test", filters=SAMPLE_FILTERS)

        complete_calls = [c for c in stream_mgr.publish_message.call_args_list
                          if c[0][1] == "complete"]
        payload = json.loads(complete_calls[0][0][2])
        assert "usage" not in payload


# ============================================================================
# 6b. Celery Task Edge Cases
# ============================================================================

class TestProcessAmaAgentEdgeCases:
    """Edge-case tests for the AMA agent Celery task."""

    def _get_task(self):
        from worker.tasks.ama_agent import process_ama_agent
        process_ama_agent.request.id = "task-12345678"
        return process_ama_agent.run

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_soft_time_limit_exceeded_publishes_error_and_complete(
        self, MockRedis, MockService, mock_asyncio, mock_time
    ):
        """When SoftTimeLimitExceeded is raised, the task must publish
        an error message to the SSE stream and a complete event."""
        mock_time.time.side_effect = [100.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        # First call: get_query_status → None (not yet processing)
        # Second call: set_query_status → None
        mock_loop.run_until_complete.side_effect = [None, None]

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False

        # Agent raises SoftTimeLimitExceeded during execution
        from celery.exceptions import SoftTimeLimitExceeded
        service_inst = MockService.return_value
        service_inst.run_agent.side_effect = SoftTimeLimitExceeded()

        run = self._get_task()

        result = run(
            query_id="q-timeout",
            question="Complex query that times out",
            filters=SAMPLE_FILTERS,
            model="Fast",
        )

        assert result["status"] == "timeout"

        # Verify the expected SSE events were published
        publish_calls = [c[0] for c in stream_mgr.publish_message.call_args_list]
        event_types = [c[1] for c in publish_calls]

        # Must include the error-path events
        assert "raw_data_complete" in event_types
        assert "answer_start" in event_types
        assert "answer_chunk" in event_types
        assert "complete" in event_types

        # Verify the timeout message content
        answer_chunks = [c for c in publish_calls if c[1] == "answer_chunk"]
        assert len(answer_chunks) >= 1
        timeout_text = answer_chunks[0][2]
        assert "5-minute limit" in timeout_text or "too long" in timeout_text

        # Complete event should also be published
        complete_events = [c for c in publish_calls if c[1] == "complete"]
        assert len(complete_events) >= 1

    @patch("worker.tasks.ama_agent.time")
    @patch("worker.tasks.ama_agent.asyncio")
    @patch("core.services.analytics.agent_service.AnalyticsAgentService")
    @patch("core.services.redis_stream_manager.RedisStreamManager")
    def test_keyboard_interrupt_cancellation(
        self, MockRedis, MockService, mock_asyncio, mock_time
    ):
        """When KeyboardInterrupt is raised (user cancellation), the task
        must publish a complete event and return cancelled status."""
        mock_time.time.side_effect = [100.0]
        mock_time.sleep = MagicMock()

        mock_loop = MagicMock()
        mock_asyncio.new_event_loop.return_value = mock_loop
        mock_loop.run_until_complete.side_effect = [None, None]

        stream_mgr = MockRedis.return_value
        stream_mgr.is_cancelled.return_value = False

        # Agent raises KeyboardInterrupt (simulating user cancellation via step callback)
        service_inst = MockService.return_value
        service_inst.run_agent.side_effect = KeyboardInterrupt("Query cancelled by user")

        run = self._get_task()

        result = run(
            query_id="q-cancel",
            question="Query that gets cancelled",
            filters=SAMPLE_FILTERS,
            model="Fast",
        )

        assert result["status"] == "cancelled"

        # Verify complete event was published
        publish_calls = [c[0] for c in stream_mgr.publish_message.call_args_list]
        complete_events = [c for c in publish_calls if c[1] == "complete"]
        assert len(complete_events) >= 1
        assert "cancelled" in complete_events[0][2].lower()


# ============================================================================
# 7. Synthesis Prompt Tests
# ============================================================================

class TestSynthesisPrompt:
    """Regression tests for synthesis prompt construction."""

    def test_synthesis_uses_replace_not_format(self):
        """Regression: synthesis must use .replace() not .format() to avoid
        crashing on curly braces in agent output."""
        from core.services.ai_processing_service import SYNTHESIS_PROMPT_TEMPLATE

        # Simulate agent output that contains curly braces (like JSON examples)
        question = "What is the sentiment?"
        combined = 'Segment 1: {"positive": 42, "negative": 10}'

        # This should NOT raise KeyError/ValueError
        result = (
            SYNTHESIS_PROMPT_TEMPLATE
            .replace("{question}", question)
            .replace("{combined_analysis}", combined)
        )
        assert "What is the sentiment?" in result
        assert '{"positive": 42' in result

    def test_synthesis_template_has_placeholders(self):
        from core.services.ai_processing_service import SYNTHESIS_PROMPT_TEMPLATE
        assert "{question}" in SYNTHESIS_PROMPT_TEMPLATE
        assert "{combined_analysis}" in SYNTHESIS_PROMPT_TEMPLATE


# ============================================================================
# 8. SQL Tool Description Tests
# ============================================================================

class TestSQLToolDescription:
    """Regression tests for the SQL tool description accuracy."""

    def test_description_says_plain_text(self):
        """Regression: description must say 'plain-text string', not 'list of dictionaries'."""
        from core.services.analytics.sql_tool import AnalyticsSQLTool
        desc = AnalyticsSQLTool.description
        assert "plain-text" in desc.lower() or "plain text" in desc.lower()
        assert "list of dictionaries" not in desc.lower()

    def test_description_explains_csv_format(self):
        from core.services.analytics.sql_tool import AnalyticsSQLTool
        desc = AnalyticsSQLTool.description
        assert "comma-separated" in desc.lower()


# ============================================================================
# 9. Model Resolution & Routing Tests
# ============================================================================

class TestModelRouting:
    """Tests for model alias resolution in the AMA flow."""

    @patch("core.services.llm_utils.config")
    def test_auto_routing_resolves_to_auto(self, mock_config):
        """'Auto Routing' alias resolves to 'auto' model ID."""
        mock_config.MODEL_ALIASES = {"Auto Routing": ["auto"]}
        mock_config.is_provider_available.return_value = True

        from core.services.llm_utils import resolve_model_alias
        result = resolve_model_alias("Auto Routing")
        assert result == "auto"

    @patch("core.services.litellm_client.ensure_initialized")
    @patch("core.services.litellm_client.resolve_model_alias", return_value="auto")
    def test_llm_completion_stream_rejects_auto(self, mock_resolve, mock_init):
        """Regression: llm_completion_stream must reject 'auto' model."""
        from core.services.litellm_client import llm_completion_stream
        with pytest.raises(ValueError, match="Auto routing"):
            gen = llm_completion_stream(model="auto", prompt="test")
            next(gen)  # Trigger the generator


# ============================================================================
# 10. Answering Style Tests
# ============================================================================

class TestAnsweringStyle:
    """Tests for answering style instruction builder."""

    def test_default_style(self):
        from core.services.analytics.agent_service import _build_answering_style
        style = _build_answering_style(None)
        assert "CMRS" in style or "Executive summary" in style

    def test_cmrs_guidelines_style(self):
        from core.services.analytics.agent_service import _build_answering_style
        style = _build_answering_style(["CMRS Guidelines"])
        assert "Executive summary" in style

    def test_concise_style(self):
        from core.services.analytics.agent_service import _build_answering_style
        style = _build_answering_style(["concise"])
        assert "concise" in style.lower()

    def test_empty_list_returns_default(self):
        from core.services.analytics.agent_service import _build_answering_style
        style = _build_answering_style([])
        assert "CMRS" in style or "Executive summary" in style


# ============================================================================
# 11. Filter Description Tests
# ============================================================================

class TestDescribeActiveFilters:
    """Tests for filter description in agent prompt."""

    def test_no_filters(self):
        from core.services.analytics.agent_service import _describe_active_filters
        desc = _describe_active_filters({})
        assert "No filters applied" in desc

    def test_all_filters(self):
        from core.services.analytics.agent_service import _describe_active_filters
        desc = _describe_active_filters({
            "datasets": ["DS1"],
            "brands": ["Brand A"],
            "sentiments": ["positive"],
            "categories": ["Service"],
            "products": ["Product X"],
            "start_date": "2025-01-01",
            "end_date": "2025-12-31",
        })
        assert "DS1" in desc
        assert "Brand A" in desc
        assert "positive" in desc
        assert "Service" in desc
        assert "Product X" in desc
        assert "2025-01-01" in desc

    def test_warns_not_to_duplicate_filters(self):
        from core.services.analytics.agent_service import _describe_active_filters
        desc = _describe_active_filters({"datasets": ["DS1"]})
        assert "do NOT add extra WHERE" in desc or "already respect" in desc


# ============================================================================
# 12. Parse Result Tests
# ============================================================================

class TestParseResult:
    """Tests for _parse_result handling various agent output formats."""

    def _get_service(self):
        from core.services.analytics.agent_service import AnalyticsAgentService
        return AnalyticsAgentService()

    def test_parse_dict(self):
        svc = self._get_service()
        result = svc._parse_result({"narrative": "hello", "charts": [{"title": "C1"}]})
        assert result["narrative"] == "hello"
        assert len(result["charts"]) == 1

    def test_parse_json_string(self):
        svc = self._get_service()
        result = svc._parse_result('{"narrative": "hello", "charts": []}')
        assert result["narrative"] == "hello"

    def test_parse_json_in_markdown_fences(self):
        svc = self._get_service()
        result = svc._parse_result(
            'Here is the result:\n```json\n{"narrative": "fenced", "charts": []}\n```'
        )
        assert result["narrative"] == "fenced"

    def test_parse_plain_text_fallback(self):
        svc = self._get_service()
        result = svc._parse_result("Just plain text, no JSON.")
        assert result["narrative"] == "Just plain text, no JSON."
        assert result["charts"] == []

    def test_parse_narrative_with_curly_braces(self):
        """Regression: agent output containing curly braces should not crash."""
        svc = self._get_service()
        text = '{"narrative": "The distribution is {positive: 42, negative: 10}.", "charts": []}'
        # This should not crash
        result = svc._parse_result(text)
        assert "narrative" in result


# ============================================================================
# 13. LLM Chunk Analysis Tests
# ============================================================================

class TestAnalyzeOneChunk:
    """Tests for the _analyze_one_chunk helper used by AnalyzeCommentsTool."""

    @patch("core.services.litellm_client.llm_completion")
    @patch("core.services.llm_utils.resolve_model_alias", return_value="gemini/gemini-2.5-flash")
    def test_calls_llm_with_chunk_data(self, mock_resolve, mock_completion):
        mock_completion.return_value = "Theme 1: customers like fast delivery"

        from core.services.analytics.analyze_tool import _analyze_one_chunk
        result = _analyze_one_chunk(
            chunk_csv="uid1,Positive,Great delivery",
            chunk_idx=0,
            question="What do customers like?",
            model="Fast",
        )

        assert result == "Theme 1: customers like fast delivery"
        mock_completion.assert_called_once()

    @patch("core.services.litellm_client.llm_completion")
    @patch("core.services.llm_utils.resolve_model_alias", return_value="gemini/gemini-2.5-flash")
    def test_handles_llm_error(self, mock_resolve, mock_completion):
        mock_completion.side_effect = Exception("Rate limit")

        from core.services.analytics.analyze_tool import _analyze_one_chunk
        result = _analyze_one_chunk(
            chunk_csv="uid1,Positive,test",
            chunk_idx=2,
            question="test",
            model="Fast",
        )

        assert "Error in segment 3" in result


# ============================================================================
# 13b. _describe_step() Helper Tests
# ============================================================================

class TestDescribeStep:
    """Tests for the _describe_step() helper in agent_service."""

    def _make_step(self, step_number=1, tool_calls=None, model_output=None):
        """Create an ActionStep-like object for testing."""
        from smolagents.memory import ActionStep, Timing
        return ActionStep(
            step_number=step_number,
            timing=Timing(start_time=0.0),
            tool_calls=tool_calls,
            model_output=model_output,
        )

    def _make_tool_call(self, name="sql_query"):
        from smolagents.memory import ToolCall
        return ToolCall(name=name, arguments={}, id="tc-1")

    def test_tool_call_returns_label(self):
        """When step has tool_calls, returns the mapped tool label."""
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(tool_calls=[self._make_tool_call("sql_query")])
        result = _describe_step(step)
        assert result == "Running SQL query..."

    def test_tool_call_search(self):
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(tool_calls=[self._make_tool_call("search_comments")])
        result = _describe_step(step)
        assert result == "Searching comments..."

    def test_tool_call_analyze(self):
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(tool_calls=[self._make_tool_call("analyze_comments")])
        result = _describe_step(step)
        assert result == "Analyzing comments..."

    def test_tool_call_unknown_tool(self):
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(tool_calls=[self._make_tool_call("custom_tool")])
        result = _describe_step(step)
        assert result == "Using custom_tool..."

    def test_model_output_returns_first_meaningful_line(self):
        """When step has model_output (no tool_calls), returns the first meaningful line."""
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(model_output="I need to check the sentiment distribution.\nLet me query the data.")
        result = _describe_step(step)
        assert result == "I need to check the sentiment distribution."

    def test_model_output_skips_code_lines(self):
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(model_output="```python\nimport foo\n```\nActual thinking here.")
        result = _describe_step(step)
        assert result == "Actual thinking here."

    def test_model_output_skips_import_lines(self):
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(model_output="import pandas\nfrom foo import bar\nNow analyzing.")
        result = _describe_step(step)
        assert result == "Now analyzing."

    def test_model_output_skips_comment_lines(self):
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(model_output="# This is a comment\nActual content here.")
        result = _describe_step(step)
        assert result == "Actual content here."

    def test_fallback_when_no_tool_calls_or_model_output(self):
        """When step has neither tool_calls nor model_output, returns the fallback."""
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(step_number=3)
        result = _describe_step(step)
        assert result == "Thinking (step 3)..."

    def test_truncation_of_long_lines(self):
        """Lines longer than 120 chars should be truncated to 117 + '...'."""
        from core.services.analytics.agent_service import _describe_step
        long_line = "A" * 200
        step = self._make_step(model_output=long_line)
        result = _describe_step(step)
        assert len(result) == 120
        assert result.endswith("...")
        assert result == "A" * 117 + "..."

    def test_short_line_not_truncated(self):
        from core.services.analytics.agent_service import _describe_step
        short_line = "A" * 120
        step = self._make_step(model_output=short_line)
        result = _describe_step(step)
        assert result == short_line
        assert len(result) == 120

    def test_empty_model_output_falls_back(self):
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(step_number=5, model_output="")
        result = _describe_step(step)
        assert result == "Thinking (step 5)..."

    def test_model_output_only_code_lines_falls_back(self):
        """If model_output has only code/import lines, should fall through to fallback."""
        from core.services.analytics.agent_service import _describe_step
        step = self._make_step(step_number=7, model_output="```python\nimport os\n```")
        result = _describe_step(step)
        assert result == "Thinking (step 7)..."


    @patch("core.services.litellm_client.llm_completion")
    @patch("core.services.llm_utils.resolve_model_alias", return_value="gemini/gemini-2.5-flash")
    def test_chunk_prompt_contains_question(self, mock_resolve, mock_completion):
        mock_completion.return_value = "result"

        from core.services.analytics.analyze_tool import _analyze_one_chunk
        _analyze_one_chunk(
            chunk_csv="uid1,Positive,test",
            chunk_idx=0,
            question="Why are customers unhappy?",
            model="Fast",
        )

        call_kwargs = mock_completion.call_args
        prompt = call_kwargs.kwargs.get("prompt", "") or call_kwargs[1].get("prompt", "")
        assert "Why are customers unhappy?" in prompt

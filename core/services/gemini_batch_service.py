"""
Gemini Batch API Service for classification pipelines.

Submits classification requests to the Gemini Batch API for 50% cost reduction
compared to real-time API calls. Handles job submission, polling, result parsing,
and cancellation.

Design:
- Submits batch jobs per classification type (chunk, sentiment, category, product)
  to avoid response ordering issues.
- Large datasets are chunked into multiple batch jobs per type (~2000 rows each)
  to stay within the Gemini Batch API's 20MB inline request limit.
- Each response contains the uid in its JSON output, allowing reliable mapping
  back to the original row regardless of response order.
- Uses google-genai SDK directly (same as gemini_cache_manager.py).
"""

import json
import logging
import math
from typing import Dict, List, Optional, Union

import pandas as pd

from core.services.llm_utils import get_next_api_key

logger = logging.getLogger(__name__)

# Lazy import google-genai to avoid import errors when not installed
_genai = None


def _ensure_genai_imported():
    """Lazily import google-genai SDK."""
    global _genai
    if _genai is None:
        from google import genai
        _genai = genai


def _litellm_model_to_genai(model: str) -> str:
    """Convert LiteLLM model format to google-genai format.

    Examples:
        "gemini/gemini-2.5-flash" -> "models/gemini-2.5-flash"
    """
    if model.startswith("gemini/"):
        return f"models/{model[len('gemini/'):]}"
    if model.startswith("models/"):
        return model
    return f"models/{model}"


class GeminiBatchService:
    """Service for Gemini Batch API interactions for classification."""

    # Max rows per batch job to stay under the Gemini Batch API 20MB inline limit.
    # At ~2.5KB per request, 2000 rows ≈ 5MB, well within the 20MB cap.
    MAX_ROWS_PER_BATCH_JOB = 2000

    # Column mapping from classification type to DataFrame column name
    # (matches GeminiClient.run_multi_classification_pipeline)
    COLUMN_MAPPING = {
        "sentiment": "sentiment_classification",
        "category": "category_classification",
        "chunk": "chunk",
        "product": "product_classification",
    }

    def __init__(self, model: str = "gemini/gemini-2.5-flash"):
        self.model = model
        self._genai_model = _litellm_model_to_genai(model)

    def _get_client(self):
        """Create a google-genai Client with a rotated API key."""
        api_key = get_next_api_key("gemini")
        if not api_key:
            raise RuntimeError("No Gemini API key available for batch API")
        _ensure_genai_imported()
        return _genai.Client(api_key=api_key)

    def build_requests_for_type(
        self,
        df: pd.DataFrame,
        prompt: str,
    ) -> List[dict]:
        """Build inline batch requests for one classification type.

        Each request contains the prompt + one row of data, matching the format
        used by the real-time classification path.

        Args:
            df: Standardized DataFrame with rows to classify.
            prompt: The classification prompt for this type.

        Returns:
            List of inline request dicts for the Batch API.
        """
        requests = []
        for _, row in df.iterrows():
            full_prompt = f"{prompt}\n\n<data>\n{row.to_string(index=False)}\n</data>"
            requests.append({
                "contents": [{"parts": [{"text": full_prompt}], "role": "user"}],
                "config": {
                    "response_mime_type": "application/json",
                    "temperature": 0.1,
                },
            })
        return requests

    def submit_batch_job(
        self,
        requests: List[dict],
        display_name: str = "cmrs-classification",
    ) -> str:
        """Submit one inline batch job to the Gemini Batch API.

        Args:
            requests: List of inline request dicts.
            display_name: Human-readable name for the batch job.

        Returns:
            The batch job name (e.g., "batches/abc123") for polling.
        """
        client = self._get_client()
        batch_job = client.batches.create(
            model=self._genai_model,
            src=requests,
            config={"display_name": display_name},
        )
        logger.info(
            f"[BATCH] Submitted batch job: {batch_job.name} "
            f"({len(requests)} requests, display_name={display_name})"
        )
        return batch_job.name

    def submit_classification_batch_jobs(
        self,
        df: pd.DataFrame,
        classifications: Dict[str, str],
    ) -> Dict[str, List[str]]:
        """Submit batch jobs for each classification type, chunking large datasets.

        Datasets larger than MAX_ROWS_PER_BATCH_JOB are split into multiple
        batch jobs per type to stay within the Gemini Batch API's 20MB inline
        request limit.

        Args:
            df: Standardized DataFrame with rows to classify.
            classifications: Dict of {type_name: prompt} from
                GeminiClient.get_classification_prompts().

        Returns:
            Dict mapping classification type to list of batch job names.
            e.g., {"chunk": ["batches/abc", "batches/def"], ...}
        """
        num_chunks = max(1, math.ceil(len(df) / self.MAX_ROWS_PER_BATCH_JOB))
        df_chunks = [
            df.iloc[i * self.MAX_ROWS_PER_BATCH_JOB : (i + 1) * self.MAX_ROWS_PER_BATCH_JOB]
            for i in range(num_chunks)
        ]

        logger.info(
            f"[BATCH] Splitting {len(df)} rows into {num_chunks} chunk(s) "
            f"(max {self.MAX_ROWS_PER_BATCH_JOB} rows per job)"
        )

        job_names: Dict[str, List[str]] = {}
        for cls_type, prompt in classifications.items():
            type_jobs = []
            for chunk_idx, chunk_df in enumerate(df_chunks):
                requests = self.build_requests_for_type(chunk_df, prompt)
                suffix = f"-{chunk_idx + 1}of{num_chunks}" if num_chunks > 1 else ""
                job_name = self.submit_batch_job(
                    requests,
                    display_name=f"cmrs-{cls_type}{suffix}",
                )
                type_jobs.append(job_name)
                logger.info(
                    f"[BATCH] {cls_type} chunk {chunk_idx + 1}/{num_chunks}: "
                    f"submitted {len(requests)} requests -> {job_name}"
                )
            job_names[cls_type] = type_jobs

        total_jobs = sum(len(v) for v in job_names.values())
        logger.info(f"[BATCH] Submitted {total_jobs} total batch jobs across {len(classifications)} types")
        return job_names

    def check_batch_status(self, job_name: str) -> dict:
        """Check the state of a batch job.

        Args:
            job_name: The batch job name (e.g., "batches/abc123").

        Returns:
            {"state": "JOB_STATE_...", "job": batch_job_object}
        """
        client = self._get_client()
        batch_job = client.batches.get(name=job_name)
        return {
            "state": batch_job.state.name,
            "job": batch_job,
        }

    def _normalize_job_names(
        self, job_names: Dict[str, Union[str, List[str]]]
    ) -> Dict[str, List[str]]:
        """Normalize job_names to always use list values.

        Supports both old format {"type": "batches/abc"} and new format
        {"type": ["batches/abc", "batches/def"]}.
        """
        normalized = {}
        for cls_type, names in job_names.items():
            if isinstance(names, str):
                normalized[cls_type] = [names]
            else:
                normalized[cls_type] = list(names)
        return normalized

    def check_all_batch_statuses(
        self, job_names: Dict[str, Union[str, List[str]]]
    ) -> dict:
        """Check states of all classification batch jobs.

        Args:
            job_names: Dict mapping classification type to batch job name(s).
                       Values can be a single string or list of strings.

        Returns:
            {
                "all_complete": bool,
                "all_succeeded": bool,
                "statuses": {"chunk": ["JOB_STATE_SUCCEEDED", ...], ...},
                "jobs": {"chunk": [batch_job_object, ...], ...},
            }
        """
        terminal_states = {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        }
        normalized = self._normalize_job_names(job_names)
        statuses: Dict[str, List[str]] = {}
        jobs: Dict[str, list] = {}

        all_states: List[str] = []
        for cls_type, names in normalized.items():
            type_statuses = []
            type_jobs = []
            for job_name in names:
                result = self.check_batch_status(job_name)
                type_statuses.append(result["state"])
                type_jobs.append(result["job"])
                all_states.append(result["state"])
            statuses[cls_type] = type_statuses
            jobs[cls_type] = type_jobs

        all_complete = all(s in terminal_states for s in all_states)
        all_succeeded = all(s == "JOB_STATE_SUCCEEDED" for s in all_states)

        return {
            "all_complete": all_complete,
            "all_succeeded": all_succeeded,
            "statuses": statuses,
            "jobs": jobs,
        }

    def parse_single_job_results(
        self,
        batch_job,
        classification_type: str,
    ) -> Dict[str, dict]:
        """Parse inline responses from one completed batch job.

        Extracts uid from each JSON response to map results back to rows.

        Args:
            batch_job: The completed batch job object.
            classification_type: The classification type (for logging).

        Returns:
            Dict mapping uid to the parsed result dict.
            e.g., {"UID00001": {"uid": "UID00001", "chunk": "In May..."}, ...}
        """
        results = {}
        if not batch_job.dest or not batch_job.dest.inlined_responses:
            logger.warning(f"[BATCH] No inline responses for {classification_type}")
            return results

        error_count = 0
        for inline_response in batch_job.dest.inlined_responses:
            if inline_response.error:
                error_count += 1
                continue
            if not inline_response.response:
                error_count += 1
                continue

            try:
                text = inline_response.response.text
                if not text:
                    error_count += 1
                    continue

                data = json.loads(text)

                # Response is a JSON list (usually one item per row)
                items = data if isinstance(data, list) else [data]
                for item in items:
                    uid = item.get("uid")
                    if uid:
                        uid = str(uid).strip()
                        results[uid] = item
            except (json.JSONDecodeError, AttributeError) as e:
                error_count += 1
                logger.debug(
                    f"[BATCH] Parse error for {classification_type}: {e}"
                )

        if error_count > 0:
            logger.warning(
                f"[BATCH] {classification_type}: {error_count} errors out of "
                f"{len(batch_job.dest.inlined_responses)} responses"
            )

        logger.info(
            f"[BATCH] {classification_type}: parsed {len(results)} results"
        )
        return results

    def collect_all_results(
        self,
        job_names: Dict[str, Union[str, List[str]]],
    ) -> Dict[str, Dict[str, dict]]:
        """Collect and parse results from all completed batch jobs.

        Args:
            job_names: Dict mapping classification type to batch job name(s).

        Returns:
            Nested dict: {uid: {classification_type: result_dict, ...}, ...}
        """
        normalized = self._normalize_job_names(job_names)
        all_results: Dict[str, Dict[str, dict]] = {}

        for cls_type, names in normalized.items():
            for job_idx, job_name in enumerate(names):
                status = self.check_batch_status(job_name)
                if status["state"] != "JOB_STATE_SUCCEEDED":
                    logger.warning(
                        f"[BATCH] Skipping {cls_type} job {job_idx + 1}/{len(names)} "
                        f"(state={status['state']})"
                    )
                    continue

                type_results = self.parse_single_job_results(
                    status["job"], cls_type
                )
                for uid, data in type_results.items():
                    if uid not in all_results:
                        all_results[uid] = {}
                    all_results[uid][cls_type] = data

            logger.info(
                f"[BATCH] {cls_type}: collected results from {len(names)} job(s)"
            )

        return all_results

    def merge_results_into_dataframe(
        self,
        df: pd.DataFrame,
        all_results: Dict[str, Dict[str, dict]],
    ) -> pd.DataFrame:
        """Merge batch classification results back into the original DataFrame.

        Produces the same column format as the real-time classification path:
        - chunk: JSON string of chunk result
        - sentiment_classification: JSON string of sentiment result
        - category_classification: JSON string of category result
        - product_classification: JSON string of product result

        Args:
            df: Original standardized DataFrame (must have 'uid' column).
            all_results: Nested dict from collect_all_results().

        Returns:
            DataFrame with classification result columns added.
        """
        classification_rows = []
        for uid, types in all_results.items():
            row = {"uid": uid}
            for cls_type, data in types.items():
                col_name = self.COLUMN_MAPPING.get(cls_type, cls_type)
                row[col_name] = json.dumps(data)
            classification_rows.append(row)

        if not classification_rows:
            logger.warning("[BATCH] No classification results to merge")
            # Add empty columns
            for col_name in self.COLUMN_MAPPING.values():
                df[col_name] = None
            return df

        classification_df = pd.DataFrame(classification_rows)

        # Ensure uid types match for merge
        df["uid"] = df["uid"].astype(str)
        classification_df["uid"] = classification_df["uid"].astype(str)

        final_df = pd.merge(df, classification_df, on="uid", how="left")
        return final_df

    def cancel_batch_job(self, job_name: str) -> bool:
        """Cancel a running batch job.

        Args:
            job_name: The batch job name.

        Returns:
            True if cancellation was successful.
        """
        try:
            client = self._get_client()
            client.batches.cancel(name=job_name)
            logger.info(f"[BATCH] Cancelled batch job: {job_name}")
            return True
        except Exception as e:
            logger.warning(f"[BATCH] Failed to cancel {job_name}: {e}")
            return False

    def cancel_all_batch_jobs(
        self, job_names: Dict[str, Union[str, List[str]]]
    ) -> None:
        """Cancel all batch jobs for a classification.

        Args:
            job_names: Dict mapping classification type to batch job name(s).
        """
        normalized = self._normalize_job_names(job_names)
        for cls_type, names in normalized.items():
            for job_name in names:
                self.cancel_batch_job(job_name)

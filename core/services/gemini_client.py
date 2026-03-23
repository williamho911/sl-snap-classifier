"""
Gemini Client - LiteLLM-based implementation for classification pipelines.

This module provides a GeminiClient class for running multi-classification
pipelines using LiteLLM as the unified LLM interface.
"""

import csv
import json
import logging
import os
import threading
import time
from datetime import datetime
from typing import Callable, Dict, Optional

import concurrent.futures
import pandas as pd

from core.config import config
from core.services.litellm_client import llm_completion

logger = logging.getLogger(__name__)


class ClassificationCancelledError(Exception):
    """Raised when a classification is cancelled mid-flight."""
    pass


class GeminiClient:
    """Client for running classification pipelines via LiteLLM.

    Uses LiteLLM for unified access to Gemini and other providers with
    built-in key rotation support.
    """

    def __init__(self, model_name: str = "gemini/gemini-2.5-flash"):
        """Initialize the client.

        Args:
            model_name: LiteLLM model ID to use for classification
        """
        self.MODEL_NAME = model_name

        # Quotas for Gemini 2.5 Flash based on service tiers
        # Source: https://ai.google.dev/gemini-api/docs/rate-limits
        self.MODEL_QUOTAS_BY_TIER = {
            "tier_1": {"rpm": 1000, "rpd": 10000},
            "tier_2": {"rpm": 2000, "rpd": 100000},
            "tier_3": {"rpm": 10000, "rpd": None},
        }

    def run_multi_classification_pipeline(
        self,
        df_to_process: pd.DataFrame,
        classifications: dict,
        output_dir: str = "4_latest_filtred-data",
        max_workers: int = 50,
        brand_name: str = "BRAND"
    ):
        """
        Runs multiple, parallelized classification pipelines, saving each result to a log file
        and immediately updating the final real-time output file.

        Args:
            df_to_process: The pandas DataFrame to process.
            classifications: A dictionary where keys are internal names and values are the prompts.
            output_dir: The directory where the output CSV will be saved.
            max_workers: The maximum number of concurrent threads.
            brand_name: Brand name for output file naming.
        """
        # --- 1. Setup Environment and Files ---
        total_tasks_successfully_processed = 0
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.today().strftime('%Y-%m-%d')

        # Sanitize brand_name for use in filenames — strip non-alphanumeric chars and truncate
        import re as _re
        safe_brand = _re.sub(r'[^\w\-]', '_', str(brand_name))[:50]

        # Define final output and the temporary log file
        output_filename = os.path.join(output_dir, f"5_{safe_brand}_multi_classification_results_{timestamp}.csv")
        log_filename = os.path.join(output_dir, f"tmp_{safe_brand}_results_log_{timestamp}.csv")

        log_headers = ['uid', 'classification_type', 'classification_result']
        with open(log_filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=log_headers)
            writer.writeheader()

        log_writer_lock = threading.Lock()

        # Map internal classification names to the desired final CSV column names
        column_mapping = {
            "sentiment": "sentiment_classification",
            "category": "category_classification",
            "chunk": "chunk",
            "product": "product_classification"
        }

        # --- 2. Define Nested Helper Functions ---
        def append_to_log(uid, classification_type, result_data):
            """Appends a single classification result to the transaction log file."""
            with log_writer_lock:
                try:
                    with open(log_filename, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=log_headers)
                        row_to_write = {
                            'uid': uid,
                            'classification_type': classification_type,
                            'classification_result': json.dumps(result_data)
                        }
                        writer.writerow(row_to_write)
                except Exception as e:
                    logger.error(f"Error writing to log for uid {uid}: {e}")

        def assemble_final_file():
            """Reads the entire log, processes it, and overwrites the final output file."""
            try:
                # This lock prevents multiple threads from trying to assemble the file at once
                with log_writer_lock:
                    log_df = pd.read_csv(log_filename)
                    if log_df.empty:
                        return

                    pivoted_df = log_df.pivot(index='uid', columns='classification_type', values='classification_result').reset_index()
                    pivoted_df.rename(columns=column_mapping, inplace=True)

                    for col in column_mapping.values():
                        if col not in pivoted_df.columns:
                            pivoted_df[col] = None

                    # Ensure 'uid' columns are the same type before merging
                    df_to_process['uid'] = df_to_process['uid'].astype(str)
                    pivoted_df['uid'] = pivoted_df['uid'].astype(str)

                    final_df = pd.merge(df_to_process, pivoted_df, on='uid', how='left')
                    final_df.to_csv(output_filename, index=False, encoding='utf-8')
            except Exception as e:
                logger.error(f"Could not update final file: {e}")

        def process_single_task(row_data, prompt):
            """Processes a single row for a single classification task with retries."""
            full_prompt = f"{prompt}\n\n<data>\n{row_data.to_string(index=False)}\n</data>"
            for attempt in range(3):
                try:
                    response_text = llm_completion(
                        model=self.MODEL_NAME,
                        prompt=full_prompt,
                        temperature=0.6,
                        response_format={"type": "json_object"},
                        enable_thinking=False,
                        thinking_budget=0,
                    )
                    if not response_text or not response_text.strip():
                        raise ValueError("Model returned empty response")
                    response_data = json.loads(response_text)
                    return True, response_data, None
                except Exception as e:
                    error_str = str(e).lower()
                    is_rate_limit = any([
                        '429' in error_str,
                        'quota' in error_str,
                        'rate limit' in error_str,
                        'resource_exhausted' in error_str,
                    ])
                    if is_rate_limit:
                        wait_time = (attempt + 1) * 10
                        logger.warning(f"Rate limit hit. Waiting {wait_time}s...")
                        time.sleep(wait_time)
                    elif attempt < 2:
                        time.sleep(3)
                    else:
                        return False, f"{type(e).__name__}: {e}", e
            return False, "All retry attempts failed.", None

        # --- 3. Main Processing Loop ---
        initial_total_rows = len(df_to_process)
        total_tasks = initial_total_rows * len(classifications)

        logger.info(f"--- Starting Multi-Classification Pipeline ---")
        logger.info(f"Total rows: {initial_total_rows}, Total tasks: {total_tasks}")
        logger.info(f"Log file: {log_filename}")
        logger.info(f"Final output: {output_filename} (will be updated in real-time)")
        logger.info("-" * 30)

        # Create the initial empty output file so it exists from the start
        assemble_final_file()

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_info = {
                executor.submit(process_single_task, df_to_process.iloc[i], prompt): (df_to_process.iloc[i], name)
                for i in range(initial_total_rows) for name, prompt in classifications.items()
            }

            logger.info(f"All {len(future_to_info)} tasks submitted. Waiting for completion...")

            for i, future in enumerate(concurrent.futures.as_completed(future_to_info), 1):
                original_row, classification_name = future_to_info[future]
                try:
                    success, data_or_error, error_obj = future.result()
                    if success:
                        append_to_log(original_row['uid'], classification_name, data_or_error)
                        total_tasks_successfully_processed += 1
                    else:
                        logger.error(f"Error on row index {original_row.name} for '{classification_name}': {data_or_error}")
                        append_to_log(original_row['uid'], classification_name, {"error": data_or_error})

                    # Update the final file after every single completed task
                    assemble_final_file()

                except Exception as e:
                    logger.error(f"Critical error retrieving result for row index {original_row.name}, task '{classification_name}': {e}")

                progress_text = f"Progress: {i}/{total_tasks} tasks processed. ({total_tasks_successfully_processed} successful)"
                logger.debug(progress_text)

        # --- 4. Final Assembly & Cleanup ---
        logger.info("-" * 30)
        logger.info("All tasks complete. Performing final cleanup...")

        try:
            os.remove(log_filename)
            logger.info(f"Temporary log file '{log_filename}' has been removed.")
        except Exception as e:
            logger.warning(f"Warning: Could not remove temporary log file: {e}")

        logger.info("--- Pipeline Finished ---")
        logger.info(f"Total successful tasks: {total_tasks_successfully_processed} out of {total_tasks}.")
        logger.info(f"Final results are in: {output_filename}")

        return output_filename

    def classify_dataframe(
        self,
        df: pd.DataFrame,
        classifications: dict,
        llm_batch_size: int = 25,
        max_uid_retries: int = 2,
        is_cancelled: Optional[Callable[[], bool]] = None,
        dataset_name: Optional[str] = None,
        usage_collector: Optional[list] = None,
    ) -> pd.DataFrame:
        """Classify all rows using all classification types with maximum parallelism.

        Splits the DataFrame into chunks of llm_batch_size rows and fires ALL
        (classification_type × chunk) combinations concurrently in one thread pool.

        Example — 149 rows, 4 types, llm_batch_size=25:
            ceil(149/25) = 6 chunks × 4 types = 24 concurrent API calls
            Total time ≈ single slowest call (~5s) instead of 4 × 60s

        After collection, any UIDs missing from responses are retried in a
        fresh parallel pass (up to max_uid_retries times) before giving up.

        Args:
            df: DataFrame to classify. Must have a 'uid' column.
            classifications: Dict of {name: prompt} from get_classification_prompts().
            llm_batch_size: Rows per individual API call (default: 25).
            max_uid_retries: Extra passes to recover missing UIDs (default: 2).

        Returns:
            Original DataFrame with classification columns merged in by uid:
            chunk, sentiment_classification, category_classification,
            product_classification.
        """
        column_map = {
            "sentiment": "sentiment_classification",
            "category":  "category_classification",
            "chunk":     "chunk",
            "product":   "product_classification",
        }

        # Truncate oversized comment cells to prevent blowing past Gemini's
        # context window.  2000 chars per cell is plenty for classification.
        MAX_CELL_CHARS = 2000

        def _call_gemini(name: str, prompt: str, rows_df: pd.DataFrame) -> list:
            """Call Gemini for one classification type on one chunk of rows.
            Returns a parsed list of result dicts. Raises on unrecoverable failure.
            """
            safe_df = rows_df.copy()
            if 'comment_message' in safe_df.columns:
                safe_df['comment_message'] = safe_df['comment_message'].apply(
                    lambda x: (str(x)[:MAX_CELL_CHARS] + '…') if pd.notna(x) and len(str(x)) > MAX_CELL_CHARS else x
                )
            data_text = safe_df.to_csv(index=False)
            full_prompt = f"{prompt}\n\n<data>\n{data_text}\n</data>"
            prompt_kb = len(full_prompt.encode()) / 1024
            for attempt in range(3):
                if is_cancelled and is_cancelled():
                    raise ClassificationCancelledError("Classification cancelled")
                try:
                    t0 = time.time()
                    response_text = llm_completion(
                        model=self.MODEL_NAME,
                        prompt=full_prompt,
                        temperature=0.25,
                        response_format={"type": "json_object"},
                        enable_thinking=False,
                        thinking_budget=0,
                        usage_collector=usage_collector,
                    )
                    elapsed = time.time() - t0
                    ds_label = f" [{dataset_name}]" if dataset_name else ""
                    logger.info(
                        f"[classify_dataframe]{ds_label} '{name}' {len(rows_df)} rows → "
                        f"{elapsed:.1f}s (prompt={prompt_kb:.1f}KB)"
                    )
                    if not response_text or not response_text.strip():
                        raise ValueError("Empty response from model")

                    result = json.loads(response_text)

                    # Unwrap dict wrapper produced by response_format=json_object
                    if isinstance(result, dict):
                        for v in result.values():
                            if isinstance(v, list):
                                result = v
                                break

                    if not isinstance(result, list):
                        raise ValueError(f"Expected list, got {type(result).__name__}")

                    return result

                except Exception as e:
                    error_str = str(e).lower()
                    is_rate_limit = any([
                        '429' in error_str,
                        'quota' in error_str,
                        'rate limit' in error_str,
                        'resource_exhausted' in error_str,
                    ])
                    wait = (attempt + 1) * 10 if is_rate_limit else 3
                    if attempt < 2:
                        logger.warning(
                            f"[classify_dataframe] '{name}' attempt {attempt + 1} "
                            f"failed: {e}. Retrying in {wait}s..."
                        )
                        time.sleep(wait)
                    else:
                        logger.error(
                            f"[classify_dataframe] '{name}' chunk failed after "
                            f"3 attempts: {e}"
                        )
                        raise
            return []

        def _run_parallel(
            rows_df: pd.DataFrame,
            label: str = "pass",
            types: Optional[Dict[str, str]] = None,
        ) -> Dict[str, dict]:
            """Submit all (type × chunk) pairs concurrently.

            Args:
                rows_df: Rows to classify.
                label: Log label (e.g. "initial", "retry-1").
                types: Subset of classifications to run. Defaults to all.

            Returns collected[name][uid] = json_str for every result received.
            """
            active = types if types is not None else classifications
            if rows_df.empty:
                return {name: {} for name in active}

            chunks = [
                rows_df.iloc[i:i + llm_batch_size]
                for i in range(0, len(rows_df), llm_batch_size)
            ]
            total_tasks = len(chunks) * len(active)
            # Cap at 40 — enough for a 250-row batch (10 chunks × 4 types) while
            # preventing thread exhaustion if called with unexpectedly large DataFrames.
            max_workers = min(total_tasks, 40)
            collected: Dict[str, dict] = {name: {} for name in active}

            logger.info(
                f"[classify_dataframe] [{label}] {len(rows_df)} rows, "
                f"{len(chunks)} chunks × {len(active)} types "
                f"({', '.join(active)}) = "
                f"{total_tasks} tasks, {max_workers} threads"
            )
            t_parallel_start = time.time()
            import threading as _threading
            active_threads_before = _threading.active_count()
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
            cancelled_mid_flight = False
            try:
                futures = {
                    executor.submit(_call_gemini, name, prompt, chunk): (name, idx)
                    for name, prompt in active.items()
                    for idx, chunk in enumerate(chunks)
                }
                for future in concurrent.futures.as_completed(futures):
                    # Check cancellation as each future completes
                    if is_cancelled and is_cancelled():
                        cancelled_mid_flight = True
                        break

                    name, idx = futures[future]
                    try:
                        for item in future.result():
                            uid = str(item.get('uid', ''))
                            if uid and uid not in collected[name]:
                                collected[name][uid] = json.dumps(item)
                    except ClassificationCancelledError:
                        cancelled_mid_flight = True
                        break
                    except Exception as e:
                        logger.error(
                            f"[classify_dataframe] '{name}' chunk {idx} failed: {e}"
                        )
            finally:
                if cancelled_mid_flight:
                    # Don't block on in-flight API calls when cancelling
                    executor.shutdown(wait=False, cancel_futures=True)
                else:
                    # Wait for all threads to fully exit so SSL connections are
                    # cleanly released before the next batch starts new threads.
                    executor.shutdown(wait=True)
                # Force GC to clean up SSL objects between batches while no
                # threads are actively using them (prevents SIGSEGV from
                # concurrent SSL finalisation).
                import gc
                gc.collect()
                active_threads_after = _threading.active_count()
                logger.info(
                    f"[classify_dataframe] [{label}] threads: "
                    f"{active_threads_before} before → {active_threads_after} after, "
                    f"gc collected"
                )

            if cancelled_mid_flight:
                logger.info("[classify_dataframe] Cancelled — abandoning in-flight threads")
                raise ClassificationCancelledError("Classification cancelled")

            logger.info(
                f"[classify_dataframe] [{label}] parallel wall-time: "
                f"{time.time() - t_parallel_start:.1f}s"
            )
            return collected

        if df.empty:
            logger.warning("[classify_dataframe] Received empty DataFrame — returning as-is")
            result_df = df.copy()
            for col in column_map.values():
                result_df[col] = None
            return result_df

        expected_uids = set(df['uid'].astype(str).tolist())
        total_tasks_initial = (
            len(classifications) * (len(df) // llm_batch_size + (1 if len(df) % llm_batch_size else 0))
        )
        logger.info(
            f"[classify_dataframe] {len(df)} rows → "
            f"{total_tasks_initial} concurrent API calls "
            f"(chunk_size={llm_batch_size}, types={len(classifications)})"
        )

        t_total_start = time.time()

        # Initial parallel pass
        collected = _run_parallel(df, label="initial")

        # Retry passes for any missing UIDs
        for retry in range(max_uid_retries):
            if is_cancelled and is_cancelled():
                raise ClassificationCancelledError("Classification cancelled")
            # Find types that are still missing UIDs
            needs_retry = {
                name: expected_uids - set(collected[name].keys())
                for name in classifications
                if expected_uids - set(collected[name].keys())
            }
            if not needs_retry:
                break

            for name, missing_uids in needs_retry.items():
                logger.warning(
                    f"[classify_dataframe] '{name}': {len(missing_uids)} UIDs missing, "
                    f"retry {retry + 1}/{max_uid_retries}"
                )

            # Build a retry df containing only the UIDs missing in any type,
            # and only call Gemini for the types that actually need it.
            all_missing = set().union(*needs_retry.values())
            retry_df = df[df['uid'].astype(str).isin(all_missing)].copy()
            retry_types = {name: classifications[name] for name in needs_retry}
            retry_collected = _run_parallel(
                retry_df, label=f"retry-{retry + 1}", types=retry_types
            )

            # Merge retry results into main collected dict (only fill gaps)
            for name, uid_map in retry_collected.items():
                for uid, val in uid_map.items():
                    if uid not in collected[name]:
                        collected[name][uid] = val

        # Log any UIDs still missing after all retries
        for name in classifications:
            still_missing = expected_uids - set(collected[name].keys())
            if still_missing:
                logger.warning(
                    f"[classify_dataframe] '{name}': {len(still_missing)}/{len(expected_uids)} "
                    f"UIDs still missing after all retries — those rows will have null values"
                )

        logger.info(
            f"[classify_dataframe] total classify time: {time.time() - t_total_start:.1f}s "
            f"for {len(df)} rows"
        )

        # Merge all results back onto the original DataFrame by uid
        result_df = df.copy()
        result_df['uid'] = result_df['uid'].astype(str)

        for name, uid_map in collected.items():
            col = column_map.get(name, name)
            if not uid_map:
                logger.warning(
                    f"[classify_dataframe] '{name}' produced no results — column will be null"
                )
                result_df[col] = None
                continue

            temp_df = pd.DataFrame(
                [{'uid': uid, col: val} for uid, val in uid_map.items()]
            )
            temp_df['uid'] = temp_df['uid'].astype(str)
            result_df = result_df.merge(temp_df, on='uid', how='left')

        return result_df

    def get_classification_prompts(
        self,
        brand_name: str,
        sentiment_prompt: str,
        category_prompt: str,
        product_prompt: str,
    ) -> Dict[str, str]:
        """
        Build the classification prompt dict from user-defined templates.

        All three classification prompts must be provided by the caller
        (sourced from the classifier template chosen by the user).

        Args:
            brand_name: Brand name — ``{brand_name}`` placeholders in the
                        category/product prompts are replaced with this value.
            sentiment_prompt: Sentiment classification prompt from the template.
            category_prompt: Category classification prompt from the template.
            product_prompt: Product classification prompt from the template.

        Raises:
            ValueError: If any required prompt is missing.
        """
        missing = []
        if not sentiment_prompt:
            missing.append("sentiment_prompt")
        if not category_prompt:
            missing.append("category_prompt")
        if not product_prompt:
            missing.append("product_prompt")
        if missing:
            raise ValueError(
                f"Classification prompts must be provided by the classifier template. "
                f"Missing: {', '.join(missing)}"
            )

        chunk_prompt = """
        Using the data provided (each line formatted as 'uid', 'original_post_title', 'original_sentiment', 'comment_message', 'commenter_name', 'comment_date', 'comment_id', 'country', 'brand_name'), generate a brief, clear context statement in English for each line that positions the chunk within the overall document and that always includes the date by starting with ""In ..."". Your reply should include only the succinct contextual information with no additional commentary.

        **Do not miss important keywords. Reply with a valid JSON list and no "```json ```" markdown:**

        [
            {
            "uid": "..",
            "chunk": ".."
            }
        ]
        """

        analysis_rules = (
            "\n\nPlease follow these rules strictly:\n"
            "- Analyze the `comment_message` column first, and use `original_post_title` as supporting context.\n"
            "- If `comment_message` is blank, analyze the `original_post_title` column only.\n"
            f"- Assume all mentions refer to {brand_name}.\n"
            "- For each field, verify the value against the names or values provided in the definitions above.\n"
            "- Strictly adhere to any CRITICAL EXCLUSIONS listed in each definition. If a definition says "
            "to exclude certain topics, you must not assign that label to posts matching the exclusion criteria.\n"
            "- When a post could fit multiple categories, check the exclusion criteria of each candidate. "
            "If an exclusion explicitly redirects to another category (e.g., \"belongs to X\"), assign that "
            "redirected category instead.\n"
            "- Consider potential sarcasm, irony, and nuanced expressions in social media content. "
            "Classify based on the underlying intent, not surface-level keywords."
        )

        gans_method = (
            "\n\nUse the following method to ensure accurate classifications:\n"
            "1. Categorizer: Analyze the content and assign initial labels based on the definitions provided. "
            "Before assigning a label, check the CRITICAL EXCLUSIONS for that category — if the post matches "
            "any exclusion criteria, do not assign that label.\n"
            "2. Checker: Review the initial decisions. Challenge assigned labels by cross-referencing against "
            "the exclusion criteria of each assigned category. Identify potential misclassifications where "
            "exclusion rules were overlooked or where a post better fits a different category.\n"
            "3. Refinement: Consider the Checker's challenges. Reinforce or adjust the labels if necessary, "
            "providing reasoning for any changes. Double-check compliance with all exclusion guidelines.\n"
            "4. Final Decision: Present the final labels, incorporating insights from both the Categorizer "
            "and Checker processes."
        )

        sentiment_rules = (
            "\n\nPlease follow these rules strictly:\n"
            "- Analyze the `comment_message` column first, and use `original_post_title` as supporting context.\n"
            "- If `comment_message` is blank, analyze the `original_post_title` column only.\n"
            f"- Assume all mentions refer to {brand_name}.\n"
            "- Pay close attention to sarcasm, irony, and mocking language — these should be classified "
            "based on the underlying sentiment, not the surface-level wording.\n"
            "- When a post contains mixed sentiments, classify based on the dominant overall tone "
            "toward the brand.\n"
            "- Verify your initial sentiment assessment before finalizing — consider whether the tone "
            "is genuinely positive/negative or if it could be misread due to cultural context or nuanced expressions."
        )

        classifications_to_run = {
            "chunk": chunk_prompt,
            "sentiment": sentiment_prompt + sentiment_rules,
            "category": category_prompt.replace('{brand_name}', brand_name) + analysis_rules,
            "product": product_prompt.replace('{brand_name}', brand_name) + analysis_rules + gans_method,
        }

        return classifications_to_run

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
from typing import Dict, Optional

import concurrent.futures
import pandas as pd

from core.config import config
from core.services.litellm_client import llm_completion

logger = logging.getLogger(__name__)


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

        # Define final output and the temporary log file
        output_filename = os.path.join(output_dir, f"5_{brand_name}_multi_classification_results_{timestamp}.csv")
        log_filename = os.path.join(output_dir, f"tmp_{brand_name}_results_log_{timestamp}.csv")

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

            logger.info(f"✅ All {len(future_to_info)} tasks submitted. Waiting for completion...")

            for i, future in enumerate(concurrent.futures.as_completed(future_to_info), 1):
                original_row, classification_name = future_to_info[future]
                try:
                    success, data_or_error, error_obj = future.result()
                    if success:
                        append_to_log(original_row['uid'], classification_name, data_or_error)
                        total_tasks_successfully_processed += 1
                    else:
                        logger.error(f"❌ Error on row index {original_row.name} for '{classification_name}': {data_or_error}")
                        append_to_log(original_row['uid'], classification_name, {"error": data_or_error})

                    # Update the final file after every single completed task
                    assemble_final_file()

                except Exception as e:
                    logger.error(f"Critical error retrieving result for row index {original_row.name}, task '{classification_name}': {e}")

                progress_text = f"Progress: {i}/{total_tasks} tasks processed. ({total_tasks_successfully_processed} successful)"
                logger.debug(progress_text)

        # --- 4. Final Assembly & Cleanup ---
        logger.info("-" * 30)
        logger.info("✅ All tasks complete. Performing final cleanup...")

        try:
            os.remove(log_filename)
            logger.info(f"✅ Temporary log file '{log_filename}' has been removed.")
        except Exception as e:
            logger.warning(f"Warning: Could not remove temporary log file: {e}")

        logger.info("--- Pipeline Finished ---")
        logger.info(f"Total successful tasks: {total_tasks_successfully_processed} out of {total_tasks}.")
        logger.info(f"Final results are in: {output_filename}")

        return output_filename

    def get_classification_prompts(
        self,
        brand_name: str,
        custom_sentiment_prompt: Optional[str] = None,
        custom_category_prompt: Optional[str] = None,
        custom_product_prompt: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Get the exact classification prompts from the notebook.

        Args:
            brand_name: Brand name to replace in prompts
            custom_sentiment_prompt: Optional custom sentiment prompt from client
            custom_category_prompt: Optional custom category prompt from client
            custom_product_prompt: Optional custom product prompt from client
        """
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

        # Use custom sentiment prompt if provided, otherwise use default
        if custom_sentiment_prompt:
            sentiment_prompt = custom_sentiment_prompt
        else:
            sentiment_prompt = """
            Using the data provided (each line formatted as 'uid', 'original_post_title', 'original_sentiment', 'comment_message', 'commenter_name', 'comment_date', 'comment_id', 'country', 'brand_name'),
            perform sentiment analysis and spaminess detection.

            Return a JSON list with the following fields:
            - uid: Unique identifier
            - sentiment_scores: A dictionary with keys "Positive", "Neutral", and "Negative", each mapped to a score between 0 and 1 (1 = 100% confidence in classification)

            **Reply with a valid JSON list and no "```json ```" markdown:**

            Example response:
            [
                {
                    "uid": "12345",
                    "sentiment_scores": {"Positive": 0.8, "Neutral": 0.1, "Negative": 0.1},
                    "main_sentiment": "..."
                }
            ]
            """

        # Use custom category prompt if provided, otherwise use default
        if custom_category_prompt:
            categories_prompt_template = custom_category_prompt
        else:
            categories_prompt_template = """
            Using the provided data (formatted as 'uid', 'original_post_title', 'original_sentiment', 'comment_message', 'commenter_name', 'comment_date', 'comment_id', 'country', 'brand_name'), choose the most relevant category based on the specified financial topics and their criteria. Include the category ID for the classification. If the discussion does not fit any category, classify it as "Unsure"

            ### **Categories:**

            1. **Product Related Discussion**: Any post related to {brand_name} Bank's products or services, including Credit Card, Preferred Banking, Prestige Banking, Private Banking, Payroll Account, Deposit Products, Debit Card, Investment Services (such as Stocks (HK, US, A - share), Funds, Bonds, Gold, Structured Products, Fixed Income Products, Cryptocurrency Services), Insurance Products (Life Insurance, Medical Insurance, Critical Illness Coverage, Annuity Plans, VHIS), Loans (Personal Loans, Tax Loans, Revolving Loans), Transaction Services (Remittance, Global Money Transfer, Foreign Exchange), or Corporate Services (Commercial Banking, Corporate Banking).
            **2. Customer Service Experience**: Any post about interactions with {brand_name} Bank's customer service, such as service quality at branches, online/mobile banking support, or staff assistance, excluding purely technical or operational issues unrelated to direct customer-facing service.
            Important for Customer Service Experience: Do not include technical or system-only issues (e.g., server outages, app glitches) not directly involving customer-facing service interactions. These may fall under Operational Matters.
            **3. Marketing Promotion**: Any post related to {brand_name} Bank's marketing activities, such as promotional campaigns, celebrity endorsements, fee waivers, interest-rate offers, or special promotions for products/services.
            - Important for Marketing Promotion: Do not include general discussions about banking products (e.g., "Stocks can be risky") that do not explicitly reference a promotion, offer, or marketing campaign by {brand_name}.
            **4. Operational Matters**: Any discussion about {brand_name} Bank's internal operations, like transaction processing times, system maintenance, online banking outages, or procedural workflows (excluding customer - experience - focused service issues).
            - Important for Operational Matters: Do not include general app or website usability feedback (e.g., "The font is too small") that is not related to transaction processing, system workflows, or banking-specific operational processes.
            **5. Corporate Partnerships**: Any comment on {brand_name} Bank's corporate collaborations, business-to-business/B2B partnerships, joint ventures, or cooperative projects with other entities?
            - Important for Corporate Partnerships: If it does not mention or imply any corporate partnership, business collaboration, or specific corporate services (e.g., Commercial Banking, Corporate Banking as defined in the category). For example:
            - "My company uses a regular bank for transactions" should not be labeled as related to Corporate Partnerships.
            - "{brand_name}'s new partnership with XYZ Corp is beneficial" should be labeled as related to Corporate Partnerships.
            **6. Irrelevant**: If a post mentions "{brand_name}" but the content is unrelated to its products, services, operations, or brand.
            **7. None**: If the post is unclear or does not fit into any of the above categories.

            Use this structure to accurately classify each line.

            **Do not miss important keywords. Reply with a valid JSON list and no "```json ```" markdown:**

            [
                {
                "uid": "...",
                "category_id": "..",
                "category_name": ".."
                }
            ]
            """

        # Use custom product prompt if provided, otherwise use default
        if custom_product_prompt:
            product_prompt_template = custom_product_prompt
        else:
            product_prompt_template = """
            Using the provided data (formatted as 'uid', 'original_post_title', 'original_sentiment', 'comment_message', 'commenter_name', 'comment_date', 'comment_id', 'country', 'brand_name').

            **Important:** Focus on identifying whether the content involves {brand_name} Bank and its services or products.**

            ### **Products:**

            1. **Credit Card:** A mention is Credit Card if the discussion involves Credit Card-specific topics, such as application processes, card features (e.g., rewards, limits), billing issues, or disputes related to credit card transactions.
            2. **Preferred Banking:** A mention is Preferred Banking if the comment refers to services under Preferred Banking, including wealth management support, client-manager interactions, or benefits exclusive to this membership tier.
            3. **Prestige Banking:** A mention is Prestige Banking if the content relates to this membership level, such as balance requirements, premium services, or comparisons to other tiers (e.g., Preferred Banking).
            4. **Private Banking:** A mention is Private Banking if the discussion centers on high - net - worth client services, customized wealth solutions, or exclusive private banking offerings.
            5. **Payroll Account:** A mention is Payroll Account if the comment is about account setup for salary disbursement, payroll-related transactions, or issues specific to payroll accounts.
            6. **Deposit Products:** A mention is Deposit Products if the content involves savings accounts, fixed deposits, or discussions about interest rates and terms for depositing funds.
            7. **Debit Card:** A mention is Debit Card if the discussion relates to debit card functionality, activation, lost/stolen cards, or transaction-related issues with debit cards.
            8. **Investment Services:** A mention is Investment Services if the comment covers any investment-related products or services, such as stocks (HK, US, A share), funds, bonds, gold, structured products, fixed-income products, or cryptocurrency services.
            9. **Insurance Products:** A mention is Insurance Products if the content refers to life insurance, medical insurance, critical illness coverage, annuity plans, or VHIS (Voluntary Health Insurance Scheme).
            10. **Loans:** A mention is Loans if the discussion involves personal loans, tax loans, revolving loans, or issues related to loan applications, repayments, or terms.
            11. **Transaction Services:** A mention is Transaction Services if the comment is about remittance, global money transfer, foreign exchange services, or transaction-processing issues.
            12. **Corporate Services:** A mention is Corporate Services if the content relates to commercial banking (e.g., business-account services) or corporate banking (e.g., large-enterprise financial solutions).
            13. **None**
            A mention is None if the content does not involve any of the products listed above.

            Use this structure to accurately classify each line.

            **Do not miss important keywords. Reply with a valid JSON list and no "```json ```" markdown:**

            [
                {
                "uid": ..,
                "product_id": ..,
                "product_name": ".."
                }
            ]
            """

        # --- Group classifications into a dictionary to pass to the pipeline ---
        classifications_to_run = {
            "chunk": chunk_prompt,
            "sentiment": sentiment_prompt,
            "category": categories_prompt_template.replace('{brand_name}', brand_name),
            "product": product_prompt_template.replace('{brand_name}', brand_name)
        }

        return classifications_to_run

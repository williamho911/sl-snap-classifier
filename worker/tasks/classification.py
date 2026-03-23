"""
Celery tasks for S3 file classification processing.
"""
import io
import gzip
import json
import pandas as pd
import redis as redis_lib
from typing import Optional, Dict, Any
from celery import current_task
import time
import traceback
import logging
import asyncio

from celery.exceptions import SoftTimeLimitExceeded
from worker import celery_app
from core.services.s3_client import S3Client
from core.services.gemini_client import GeminiClient, ClassificationCancelledError
from core.services.gemini_batch_service import GeminiBatchService
from core.services.llm_utils import is_rate_limit_error
from core.config import config
from app.repositories.comment import CommentRepository
from app.repositories.dataset import DatasetRepository
from app.repositories.column_mapping import ColumnMappingRepository
from app.repositories.classification_job import ClassificationJobRepository
from core.database import get_session
from app.models.comment import Comment
from app.models.dataset import Dataset
from app.models.column_mapping import ColumnMapping
from app.models.classification_job import ClassificationJob

logger = logging.getLogger(__name__)


def _get_db_session():
    """Create a new database engine and session for Celery worker."""
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    from sqlalchemy.orm import sessionmaker

    engine = create_async_engine(config.database_url, echo=False)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, async_session


def _run_async(coro):
    """Run async coroutine in a new event loop (safe for Celery workers)."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


async def _create_job_record(
    celery_task_id: str,
    s3_file_key: str,
    dataset_name: Optional[str],
    batch_size: int,
    save_to_database: bool
):
    """Create a classification job record in the database."""
    engine, async_session = _get_db_session()
    try:
        async with async_session() as session:
            job_repo = ClassificationJobRepository(ClassificationJob, session)
            job = await job_repo.create_job(
                celery_task_id=celery_task_id,
                s3_file_key=s3_file_key,
                dataset_name=dataset_name,
                batch_size=batch_size,
                save_to_database=save_to_database
            )
            return job
    finally:
        await engine.dispose()


async def _update_job_started(celery_task_id: str, total_rows: int = 0):
    """Mark job as started in the database."""
    engine, async_session = _get_db_session()
    try:
        async with async_session() as session:
            job_repo = ClassificationJobRepository(ClassificationJob, session)
            return await job_repo.mark_started(celery_task_id, total_rows)
    finally:
        await engine.dispose()


async def _update_job_progress(
    celery_task_id: str,
    current_batch: int,
    processed_rows: int,
    total_rows: int,
    total_saved_comments: int = 0
):
    """Update job progress in the database."""
    engine, async_session = _get_db_session()
    try:
        async with async_session() as session:
            job_repo = ClassificationJobRepository(ClassificationJob, session)
            return await job_repo.update_progress(
                celery_task_id, current_batch, processed_rows, total_rows, total_saved_comments
            )
    finally:
        await engine.dispose()


async def _mark_job_completed(celery_task_id: str, results: dict):
    """Mark job as completed in the database."""
    engine, async_session = _get_db_session()
    try:
        async with async_session() as session:
            job_repo = ClassificationJobRepository(ClassificationJob, session)
            return await job_repo.mark_completed(celery_task_id, results)
    finally:
        await engine.dispose()


async def _mark_job_failed(celery_task_id: str, error_message: str):
    """Mark job as failed in the database."""
    engine, async_session = _get_db_session()
    try:
        async with async_session() as session:
            job_repo = ClassificationJobRepository(ClassificationJob, session)
            return await job_repo.mark_failed(celery_task_id, error_message)
    finally:
        await engine.dispose()


async def _update_job_batch_info(celery_task_id: str, batch_job_names_json: str):
    """Update ClassificationJob with batch mode fields."""
    engine, async_session = _get_db_session()
    try:
        async with async_session() as session:
            job_repo = ClassificationJobRepository(ClassificationJob, session)
            return await job_repo.update_status(
                celery_task_id,
                status="STARTED",
                is_batch_mode=True,
                gemini_batch_job_name=batch_job_names_json,
            )
    finally:
        await engine.dispose()


def _get_redis_client():
    """Create a sync Redis client for batch data storage."""
    redis_url = config.redis_url
    ssl_config = {}
    if config.redis_tls_enabled:
        ssl_config = {
            'ssl_cert_reqs': None,
            'ssl_check_hostname': False,
            'ssl_ca_certs': None,
        }
    return redis_lib.from_url(
        redis_url,
        socket_connect_timeout=10,
        socket_timeout=30,
        **ssl_config,
    )


def _store_batch_data(celery_task_id: str, df: pd.DataFrame, context: dict):
    """Store DataFrame and context in Redis for batch polling task."""
    r = _get_redis_client()
    ttl = 172800  # 48 hours

    # Store context as JSON
    ctx_key = f"batch_ctx:{celery_task_id}"
    r.set(ctx_key, json.dumps(context), ex=ttl)

    # Store DataFrame as gzip-compressed pickle
    df_key = f"batch_df:{celery_task_id}"
    buffer = io.BytesIO()
    df.to_pickle(buffer)
    compressed = gzip.compress(buffer.getvalue())
    r.set(df_key, compressed, ex=ttl)

    logger.info(
        f"[BATCH] Stored batch data in Redis: context={len(json.dumps(context))} bytes, "
        f"df={len(compressed)} bytes ({len(df)} rows)"
    )


def _load_batch_data(celery_task_id: str):
    """Load DataFrame and context from Redis."""
    r = _get_redis_client()

    # Load context
    ctx_key = f"batch_ctx:{celery_task_id}"
    ctx_raw = r.get(ctx_key)
    if not ctx_raw:
        raise Exception(f"Batch context not found in Redis for {celery_task_id}")
    context = json.loads(ctx_raw)

    # Load DataFrame
    df_key = f"batch_df:{celery_task_id}"
    df_raw = r.get(df_key)
    if not df_raw:
        raise Exception(f"Batch DataFrame not found in Redis for {celery_task_id}")
    decompressed = gzip.decompress(df_raw)
    df = pd.read_pickle(io.BytesIO(decompressed))

    return df, context


def _load_batch_context(celery_task_id: str):
    """Load only the small batch context JSON from Redis (not the DataFrame).

    Returns:
        Parsed context dict, or None if the key is missing / expired.
    """
    try:
        r = _get_redis_client()
        ctx_raw = r.get(f"batch_ctx:{celery_task_id}")
        if not ctx_raw:
            return None
        return json.loads(ctx_raw)
    except Exception as e:
        logger.warning(f"[BATCH] Failed to load batch context: {e}")
        return None


def _cleanup_batch_data(celery_task_id: str):
    """Remove batch data from Redis."""
    try:
        r = _get_redis_client()
        r.delete(f"batch_ctx:{celery_task_id}", f"batch_df:{celery_task_id}")
    except Exception as e:
        logger.warning(f"[BATCH] Failed to cleanup Redis data: {e}")


def _collect_brands_from_df(df: pd.DataFrame, brands_set: set):
    """Collect unique brand names from a DataFrame."""
    for col in ['brand_name', 'Brand', 'brand', 'Brand Name', 'BRAND']:
        if col in df.columns:
            for val in df[col].dropna().unique():
                if isinstance(val, str):
                    for brand in val.split(','):
                        brand = brand.strip()
                        if brand:
                            brands_set.add(brand)
            break


def apply_column_mapping(df: pd.DataFrame, column_mapping: Dict[str, str]) -> pd.DataFrame:
    """
    Apply user-defined column mapping to rename source columns to system field names.

    Args:
        df: Input DataFrame
        column_mapping: Dict mapping system field names to source column names
                       e.g., {"comment_message": "Full Text", "uid": "ID"}

    Returns:
        pd.DataFrame with columns renamed according to mapping
    """
    if not column_mapping:
        return df

    df_mapped = df.copy()

    # Build reverse mapping: source_column -> system_field
    # column_mapping is: system_field -> source_column
    rename_dict = {}
    for system_field, source_column in column_mapping.items():
        if source_column and source_column in df_mapped.columns:
            rename_dict[source_column] = system_field

    if rename_dict:
        df_mapped = df_mapped.rename(columns=rename_dict)

    # Ensure required columns exist (for validation to work properly)
    required_fields = ["uid", "original_post_title", "comment_message", "comment_date", "brand_name"]
    for field in required_fields:
        if field not in df_mapped.columns:
            # Add missing column with None to trigger validation
            df_mapped[field] = None
            logger.warning(f"Required field '{field}' not mapped - will be flagged as invalid")

    return df_mapped


def standardize_excel_dataframe(df: pd.DataFrame, brand_name: str, country: str) -> pd.DataFrame:
    """
    Standardize DataFrame columns to match expected format.

    Args:
        df: Input DataFrame from Excel file
        brand_name: Brand name for classification context
        country: Country code for classification context

    Returns:
        pd.DataFrame: Standardized DataFrame
    """
    df_filtered = df.copy()

    # IMPORTANT: If user has already mapped columns via column mapping (from apply_column_mapping),
    # we should use those instead of looking for original column names. This prevents overwriting
    # user-mapped values with potentially empty original column values.
    # Map of standardized column names to their internal processing names
    user_mapped_to_internal = {
        'comment_message': 'Full Text',
        'original_post_title': 'Title',
        'commenter_name': 'Author',
        'comment_date': 'Date',
        'comment_id': 'Query Id',
        'original_sentiment': 'Sentiment',
    }

    for mapped_col, internal_col in user_mapped_to_internal.items():
        if mapped_col in df_filtered.columns:
            # User has mapped this column - rename it to internal name temporarily
            if internal_col in df_filtered.columns:
                # Drop the original internal column since user has explicitly mapped the field
                df_filtered = df_filtered.drop(columns=[internal_col])
            df_filtered = df_filtered.rename(columns={mapped_col: internal_col})

    # Only keep the columns we need - exactly as in notebook
    required_base_columns = ['Query Id', 'Date', 'Author', 'Title', 'Sentiment', 'Full Text']
    missing_columns = [col for col in required_base_columns if col not in df_filtered.columns]
    
    if missing_columns:
        # Try alternative column names
        column_alternatives = {
            'Query Id': ['ID', 'id', 'query_id', 'comment_id', 'uid'],
            'Date': ['date', 'timestamp', 'created_date', 'comment_date'],
            'Author': ['author', 'username', 'user', 'commenter_name'],
            'Title': ['title', 'post_title', 'original_post_title'],
            'Sentiment': ['sentiment', 'original_sentiment'],
            'Full Text': ['full_text', 'text', 'content', 'message', 'comment_message']
        }
        
        # Map alternative column names
        for missing_col in missing_columns[:]:
            if missing_col in column_alternatives:
                for alt_col in column_alternatives[missing_col]:
                    if alt_col in df_filtered.columns:
                        df_filtered = df_filtered.rename(columns={alt_col: missing_col})
                        missing_columns.remove(missing_col)
                        break
        
        # If still missing required columns, add them with default values
        for missing_col in missing_columns:
            if missing_col == 'Query Id':
                df_filtered['Query Id'] = range(1, len(df_filtered) + 1)
            elif missing_col == 'Date':
                # Don't set default date - let validation flag missing dates
                df_filtered['Date'] = None
            elif missing_col == 'Author':
                df_filtered['Author'] = 'Unknown'
            elif missing_col == 'Title':
                df_filtered['Title'] = ''
            elif missing_col == 'Sentiment':
                df_filtered['Sentiment'] = 'neutral'
            elif missing_col == 'Full Text':
                # Use the first text column we can find
                text_cols = [col for col in df_filtered.columns if 'text' in col.lower() or 'message' in col.lower() or 'content' in col.lower()]
                if text_cols:
                    df_filtered['Full Text'] = df_filtered[text_cols[0]]
                else:
                    df_filtered['Full Text'] = ''

    # Check if brand_name or country columns exist in source data
    has_brand_column = any(col in df_filtered.columns for col in ['brand_name', 'Brand', 'brand', 'Brand Name', 'BRAND'])
    has_country_column = any(col in df_filtered.columns for col in ['country', 'Country', 'COUNTRY', 'Country Code'])

    # Build list of columns to keep
    columns_to_keep = ['Query Id', 'Date', 'Author', 'Title', 'Sentiment', 'Full Text']

    # Add brand_name and country to keep list if they exist
    if has_brand_column:
        for col in ['brand_name', 'Brand', 'brand', 'Brand Name', 'BRAND']:
            if col in df_filtered.columns:
                columns_to_keep.append(col)
                # Standardize column name
                if col != 'brand_name':
                    df_filtered = df_filtered.rename(columns={col: 'brand_name'})
                break

    if has_country_column:
        for col in ['country', 'Country', 'COUNTRY', 'Country Code']:
            if col in df_filtered.columns:
                columns_to_keep.append(col)
                # Standardize column name
                if col != 'country':
                    df_filtered = df_filtered.rename(columns={col: 'country'})
                break

    # Keep only required columns - exactly as in notebook
    df_filtered = df_filtered[[col for col in columns_to_keep if col in df_filtered.columns]]

    # Change column names exactly as in notebook
    df_filtered.rename(columns={
        'Title': 'original_post_title',
        'Full Text': 'comment_message',
        'Author': 'commenter_name',
        'Date': 'comment_date',
        'Query Id': 'comment_id',
        'Sentiment': 'original_sentiment'
    }, inplace=True)
    
    # Add context information exactly as in notebook
    df_filtered = df_filtered.copy()

    # Only add country if it doesn't exist in source data
    if 'country' not in df_filtered.columns:
        df_filtered['country'] = country

    # Only add brand_name if it doesn't exist in source data
    # This preserves row-specific brand values from Excel (e.g., "SC,HSBC", "SC", "SC,DBS,HSBC")
    if 'brand_name' not in df_filtered.columns:
        df_filtered['brand_name'] = brand_name
    
    # Add a unique ID column if it doesn't already exist
    # Format UIDs as UID00001, UID00002, etc. for consistency with AI output
    if 'uid' not in df_filtered.columns:
        df_filtered.insert(0, 'uid', [f"UID{i:05d}" for i in range(1, len(df_filtered) + 1)])
    else:
        # Format existing UIDs to UID00001 format if they're plain numbers
        def format_uid(val):
            if pd.isna(val) or val is None:
                return None
            val_str = str(val).strip()
            # If already has UID prefix, normalize it
            if val_str.upper().startswith('UID'):
                # Extract number part and reformat
                num_part = ''.join(filter(str.isdigit, val_str))
                if num_part:
                    return f"UID{int(num_part):05d}"
                return val_str.upper()
            # If it's a plain number, add UID prefix
            try:
                num = int(float(val_str))
                return f"UID{num:05d}"
            except (ValueError, TypeError):
                # Keep original value if not a number
                return val_str
        df_filtered['uid'] = df_filtered['uid'].apply(format_uid)
    
    # Ensure column names are correctly referenced - exactly as in notebook
    required_columns = ['uid', 'original_post_title', 'original_sentiment', 
                       'comment_message', 'commenter_name',
                       'comment_date', 'comment_id', 'country', 'brand_name']
    df_filtered = df_filtered[[col for col in required_columns if col in df_filtered.columns]]
    
    return df_filtered


@celery_app.task(bind=True, name="classify_s3_file")
def classify_s3_file_task(
    self,
    s3_file_key: str,
    dataset_name: Optional[str] = None,
    sentiment_prompt: str = "",
    category_prompt: str = "",
    product_prompt: str = "",
    batch_size: int = 100,
    process_all_batches: bool = True,
    save_to_database: bool = True,
    column_mapping: Optional[Dict[str, str]] = None,
    tenant_slug: str = "",
) -> Dict[str, Any]:
    """
    Celery task to process S3 file classification in background.

    Args:
        s3_file_key: S3 object key (file path in S3 bucket) - used as dataset identifier
        dataset_name: Name for the dataset (provided by cmrs-backend)
        sentiment_prompt: Sentiment classification prompt from the classifier template
        category_prompt: Category classification prompt from the classifier template
        product_prompt: Product classification prompt from the classifier template
        batch_size: Number of rows to process per batch (default: 100)
        process_all_batches: If False, process only first batch
        save_to_database: If True, save results to comments table after each batch
        column_mapping: Optional dict of column mapping (e.g., {"uid": "ID", "comment_message": "Text"})

    Returns:
        Dict with processing results and statistics
    """
    if not tenant_slug:
        raise ValueError("tenant_slug is required but was not provided")

    missing_prompts = [
        name for name, val in [
            ("sentiment_prompt", sentiment_prompt),
            ("category_prompt", category_prompt),
            ("product_prompt", product_prompt),
        ] if not val
    ]
    if missing_prompts:
        raise ValueError(
            f"Classification prompts must be provided by the classifier template. "
            f"Missing: {', '.join(missing_prompts)}"
        )

    try:
        # Get the Celery task ID
        celery_task_id = current_task.request.id
        logger.info(f"Starting classification task: {celery_task_id}")

        # Create job record in database
        try:
            _run_async(_create_job_record(
                celery_task_id=celery_task_id,
                s3_file_key=s3_file_key,
                dataset_name=dataset_name,
                batch_size=batch_size,
                save_to_database=save_to_database
            ))
            logger.info(f"Created job record in database for task: {celery_task_id}")
        except Exception as job_error:
            logger.warning(f"Failed to create job record: {str(job_error)}")

        # Update task state to PROGRESS
        current_task.update_state(
            state='PROGRESS',
            meta={'current': 0, 'total': 0, 'status': 'Initializing...'}
        )

        # Initialize services
        s3_client = S3Client()
        gemini_client = GeminiClient()

        # Validate S3 file exists
        if not s3_client.file_exists(s3_file_key):
            raise Exception(f"File not found in S3: {s3_file_key}")

        # Get file metadata
        file_metadata = s3_client.get_file_metadata(s3_file_key)
        logger.info(f"Processing S3 file: {s3_file_key}")
        logger.info(f"File size: {file_metadata['file_size']} bytes")

        # Variables to store extracted values
        brand_name = None
        country = None
        classifications_to_run = None
        dataset = None

        # Log column mapping if provided
        if column_mapping:
            logger.info(f"Using column mapping with {len(column_mapping)} mappings: {column_mapping}")

        # Process results storage
        all_batch_results = []
        batch_count = 0
        total_processed_rows = 0
        total_saved_comments = 0
        total_rows = None  # Will be set from first batch
        all_brands = set()  # Collect all unique brands across batches

        current_task.update_state(
            state='PROGRESS',
            meta={'current': 0, 'total': 0, 'status': 'Starting batch processing...'}
        )

        # Create DB engine ONCE before the batch loop and reuse a single event
        # loop.  Previously, each batch called asyncio.run() which creates and
        # destroys an event loop + asyncpg engine.  After ~10 iterations the
        # asyncpg C extension's cleanup corrupted memory → SIGSEGV.
        import asyncio
        from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
        from sqlalchemy.orm import sessionmaker as sa_sessionmaker

        _db_engine = create_async_engine(
            config.database_url, echo=False, pool_size=5, pool_recycle=3600
        ) if save_to_database else None
        _db_session_factory = sa_sessionmaker(
            _db_engine, class_=AsyncSession, expire_on_commit=False
        ) if _db_engine else None
        _loop = asyncio.new_event_loop()

        # Process file in batches
        batch_generator = s3_client.stream_excel_in_batches(s3_file_key, batch_size)
        for batch_df in batch_generator:
            batch_count += 1
            batch_info = batch_df.attrs.get('batch_info', {})
            
            # Extract total rows count from batch info
            if total_rows is None:
                total_rows = batch_info.get('total_rows', 0)
                logger.info(f"Total rows in file: {total_rows}")

                # Mark job as started in database
                try:
                    _run_async(_update_job_started(celery_task_id, total_rows))
                except Exception as job_error:
                    logger.warning(f"Failed to update job started status: {str(job_error)}")
            
            # Extract brand_name and country from the first batch (for prompts)
            # Also collect all unique brands across all batches
            if batch_count == 1:
                # Look for brand_name and country columns in the data
                extracted_brand = None
                extracted_country = None

                # Check for brand_name column variations
                brand_columns = ['brand_name', 'Brand', 'brand', 'Brand Name', 'BRAND']
                for col in brand_columns:
                    if col in batch_df.columns:
                        # Get first non-null value for prompts
                        extracted_brand = batch_df[col].dropna().iloc[0] if not batch_df[col].dropna().empty else None
                        if extracted_brand:
                            brand_name = str(extracted_brand)
                            logger.info(f"Extracted brand_name from file: {brand_name}")
                        break

                # Check for country column variations
                country_columns = ['country', 'Country', 'COUNTRY', 'Country Code']
                for col in country_columns:
                    if col in batch_df.columns:
                        extracted_country = batch_df[col].dropna().iloc[0] if not batch_df[col].dropna().empty else None
                        if extracted_country:
                            country = str(extracted_country)
                            logger.info(f"Extracted country from file: {country}")
                            break

                # Set defaults if not found
                if not brand_name:
                    brand_name = "BRAND"
                    logger.warning(f"Brand name not found in file, using default: {brand_name}")

                if not country:
                    country = "HK"
                    logger.warning(f"Country not found in file, using default: {country}")

                # Initialize classification prompts now that we have brand_name
                classifications_to_run = gemini_client.get_classification_prompts(
                    brand_name,
                    sentiment_prompt,
                    category_prompt,
                    product_prompt
                )
                logger.info(f"Final Brand: {brand_name}, Final Country: {country}")

                # Create or get dataset using s3_file_key as identifier
                dataset_identifier = s3_file_key
                final_dataset_name = dataset_name or f"{brand_name} {country} Classification Data"
                dataset_description = f"Classification data for {brand_name} in {country} from file {s3_file_key}"

                try:
                    # Create engine and session for dataset operations
                    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
                    from sqlalchemy.orm import sessionmaker

                    engine = create_async_engine(config.database_url, echo=False)
                    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

                    async def create_dataset():
                        try:
                            async with async_session() as session:
                                dataset_repository = DatasetRepository(Dataset, session)
                                dataset_result = await dataset_repository.create_or_get_dataset(
                                    identifier=dataset_identifier,
                                    name=final_dataset_name,
                                    description=dataset_description
                                )
                                return dataset_result
                        finally:
                            # Always dispose engine
                            await engine.dispose()

                    import asyncio
                    dataset = asyncio.run(create_dataset())
                    logger.info(f"Using dataset: {dataset.identifier} (ID: {dataset.id})")
                except Exception as dataset_error:
                    logger.warning(f"Dataset creation failed: {str(dataset_error)}, proceeding without dataset association")
                    dataset = None

                # ============================================================
                # BATCH MODE DECISION
                # Auto-switch to Gemini Batch API for large datasets (50% cost savings)
                # ============================================================
                if (total_rows > config.GEMINI_BATCH_THRESHOLD_ROWS
                        and config.GEMINI_BATCH_API_ENABLED):
                    logger.info(
                        f"[BATCH MODE] {total_rows} rows exceeds threshold "
                        f"({config.GEMINI_BATCH_THRESHOLD_ROWS}). Using Gemini Batch API."
                    )

                    current_task.update_state(
                        state='PROGRESS',
                        meta={
                            'status': 'Reading all data for batch submission...',
                            'total_rows': total_rows,
                            'is_batch_mode': True,
                        }
                    )

                    # 1. Collect all raw batch DataFrames (first batch already loaded)
                    all_raw_batches = [batch_df]
                    _collect_brands_from_df(batch_df, all_brands)

                    # Read remaining batches from the same generator
                    for remaining_df in batch_generator:
                        all_raw_batches.append(remaining_df)
                        _collect_brands_from_df(remaining_df, all_brands)

                    # 2. Combine all raw data into one DataFrame
                    full_raw_df = pd.concat(all_raw_batches, ignore_index=True)

                    # 3. Apply column mapping once on the full dataset
                    if column_mapping:
                        full_raw_df = apply_column_mapping(full_raw_df, column_mapping)

                    # 4. Standardize once (assigns unique UIDs for the full dataset)
                    full_df = standardize_excel_dataframe(full_raw_df, brand_name, country)
                    logger.info(f"[BATCH MODE] Combined and standardized {len(full_df)} rows")

                    # 5. Submit batch jobs (one per classification type)
                    batch_service = GeminiBatchService()
                    batch_job_names = batch_service.submit_classification_batch_jobs(
                        full_df, classifications_to_run
                    )
                    batch_job_names_json = json.dumps(batch_job_names)

                    # 6. Update ClassificationJob with batch info
                    try:
                        _run_async(_update_job_batch_info(
                            celery_task_id, batch_job_names_json
                        ))
                    except Exception as e:
                        logger.warning(f"[BATCH MODE] Failed to update job batch info: {e}")

                    # 7. Store DataFrame and context in Redis (48h TTL)
                    from datetime import datetime as _dt
                    _store_batch_data(
                        celery_task_id,
                        full_df,
                        {
                            "dataset_id": str(dataset.id) if dataset else None,
                            "dataset_name": final_dataset_name,
                            "brand_name": ', '.join(sorted(all_brands)) if all_brands else brand_name,
                            "country": country,
                            "s3_file_key": s3_file_key,
                            "total_rows": total_rows,
                            "save_to_database": save_to_database,
                            "tenant_slug": tenant_slug,
                            "batch_submitted_at": _dt.utcnow().isoformat(),
                        }
                    )

                    # 8. Schedule polling task
                    poll_batch_classification.apply_async(
                        args=[celery_task_id, batch_job_names_json],
                        countdown=config.GEMINI_BATCH_POLL_INTERVAL,
                    )

                    # 9. Update task state and return early
                    current_task.update_state(
                        state='PROGRESS',
                        meta={
                            'status': 'Batch jobs submitted to Gemini API (50% cost savings)',
                            'is_batch_mode': True,
                            'total_rows': total_rows,
                            'batch_job_names': batch_job_names,
                            'progress_percentage': 5,
                        }
                    )

                    result = {
                        'status': 'BATCH_SUBMITTED',
                        'message': f'Submitted {len(batch_job_names)} batch jobs for {total_rows} rows',
                        'is_batch_mode': True,
                        'total_rows': total_rows,
                        'batch_job_names': batch_job_names,
                        'brand_name': ', '.join(sorted(all_brands)) if all_brands else brand_name,
                        'country': country,
                        's3_file_key': s3_file_key,
                    }
                    logger.info(f"[BATCH MODE] Batch jobs submitted: {batch_job_names}")
                    return result

            # ============================================================
            # REAL-TIME PATH (existing behavior for small datasets)
            # ============================================================

            # Collect all unique brands from this batch (runs for every batch)
            brand_columns = ['brand_name', 'Brand', 'brand', 'Brand Name', 'BRAND']
            for col in brand_columns:
                if col in batch_df.columns:
                    for val in batch_df[col].dropna().unique():
                        # Handle comma-separated brands (e.g., "SC, DBS, HSBC")
                        if isinstance(val, str):
                            for brand in val.split(','):
                                brand = brand.strip()
                                if brand:
                                    all_brands.add(brand)
                    break
            
            # Calculate progress percentage and remaining records
            progress_percentage = int((total_processed_rows / total_rows) * 100) if total_rows > 0 else 0
            remaining_rows = max(0, total_rows - total_processed_rows) if total_rows else 0
            
            # Update progress
            current_task.update_state(
                state='PROGRESS',
                meta={
                    'current': batch_count,
                    'total_batches': 'unknown',  # We don't pre-calculate this
                    'total_rows': total_rows,
                    'total_processed_rows': total_processed_rows,
                    'remaining_rows': remaining_rows,
                    'progress_percentage': progress_percentage,
                    'status': f'Processing batch {batch_count}: {len(batch_df)} rows',
                    'batch_start_row': batch_info.get('start_row', 'N/A'),
                    'batch_end_row': batch_info.get('end_row', 'N/A'),
                    'current_batch_size': len(batch_df)
                }
            )
            
            # Apply user-defined column mapping if available
            if column_mapping:
                batch_df = apply_column_mapping(batch_df, column_mapping)
                logger.info(f"Applied column mapping to batch {batch_count}")

            # Apply data standardization logic
            standardized_batch = standardize_excel_dataframe(
                batch_df,
                brand_name,
                country
            )
            
            import threading as _threading
            import resource as _resource
            _mem_mb = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / 1024  # RSS in MB (Linux)
            logger.info(
                f"Running AI classification pipeline for batch {batch_count}... "
                f"(threads={_threading.active_count()}, rss={_mem_mb:.0f}MB)"
            )
            try:
                batch_results = gemini_client.classify_dataframe(
                    df=standardized_batch,
                    classifications=classifications_to_run,
                )
            except Exception as classify_err:
                logger.error(f"Classification failed for batch {batch_count}, skipping: {classify_err}")
                logger.error(traceback.format_exc())
                continue
            all_batch_results.append(batch_results)

            total_processed_rows += len(batch_results)

            # Save batch results to database if requested
            if save_to_database and len(batch_results) > 0 and _db_session_factory:
                try:
                    # Calculate start row number (add 1 to convert from 0-based index)
                    batch_start_row = batch_info.get('start_row', 0) + 1

                    async def save_batch_to_db():
                        async with _db_session_factory() as session:
                            comment_repository = CommentRepository(Comment, session)
                            dataset_id = dataset.id if dataset else None
                            saved_comments = await comment_repository.create_from_dataframe_batch(
                                batch_results,
                                dataset_id=dataset_id,
                                session=session,
                                start_row_number=batch_start_row
                            )
                            return saved_comments

                    # Reuse the same event loop — no create/destroy cycle
                    saved_comments = _loop.run_until_complete(save_batch_to_db())
                    total_saved_comments += len(saved_comments)
                    _mem_mb = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / 1024
                    logger.info(
                        f"Saved batch {batch_count} to database: {len(saved_comments)} comments "
                        f"(threads={_threading.active_count()}, rss={_mem_mb:.0f}MB)"
                    )

                    # Dual-write to OpenSearch if enabled
                    if config.OPENSEARCH_ENABLED and saved_comments:
                        try:
                            from core.services.opensearch_service import get_opensearch_service
                            os_service = get_opensearch_service()

                            # tenant_slug passed as task parameter

                            # Ensure index exists
                            os_service.create_index(tenant_slug)

                            # Transform comments for OpenSearch indexing
                            os_docs = []
                            for comment in saved_comments:
                                doc = os_service.transform_comment_for_indexing(
                                    comment.__dict__,
                                    dataset_name=final_dataset_name,
                                    tenant_slug=tenant_slug
                                )
                                os_docs.append(doc)

                            # Bulk index to OpenSearch
                            if os_docs:
                                os_result = os_service.bulk_index(tenant_slug, os_docs)
                                logger.info(f"Indexed batch {batch_count} to OpenSearch: {os_result['success']} docs, {os_result['errors']} errors")

                        except Exception as os_error:
                            # OpenSearch failures should NOT block the classification
                            # Log for retry/reconciliation later
                            logger.warning(f"OpenSearch indexing error for batch {batch_count}: {str(os_error)}")
                            logger.warning("Data saved to PostgreSQL successfully - OpenSearch can be synced later")

                except Exception as db_error:
                    logger.error(f"Database save error for batch {batch_count}: {str(db_error)}")
                    logger.error(f"Error traceback: {traceback.format_exc()}")
                    # Continue processing even if database save fails

            # Calculate updated progress after batch completion
            progress_percentage = int((total_processed_rows / total_rows) * 100) if total_rows > 0 else 0
            remaining_rows = max(0, total_rows - total_processed_rows) if total_rows else 0

            # Update progress with batch completion
            current_task.update_state(
                state='PROGRESS',
                meta={
                    'current': batch_count,
                    'total_batches': 'unknown',
                    'total_rows': total_rows,
                    'total_processed_rows': total_processed_rows,
                    'remaining_rows': remaining_rows,
                    'progress_percentage': progress_percentage,
                    'status': f'Completed batch {batch_count}: {len(batch_results)} rows processed',
                    'total_saved_comments': total_saved_comments,
                    'batch_start_row': batch_info.get('start_row', 'N/A'),
                    'batch_end_row': batch_info.get('end_row', 'N/A'),
                    'current_batch_size': len(batch_results)
                }
            )

            # Update job progress in database
            try:
                _run_async(_update_job_progress(
                    celery_task_id, batch_count, total_processed_rows, total_rows, total_saved_comments
                ))
            except Exception as job_error:
                logger.warning(f"Failed to update job progress: {str(job_error)}")

            # If only processing first batch, break
            if not process_all_batches:
                logger.info(f"Processing only first batch as requested")
                break
        
        # Combine all batch results
        if all_batch_results:
            final_results = pd.concat(all_batch_results, ignore_index=True)
        else:
            raise Exception("No data was processed from S3 file")

        # Get validation summary if we saved to database and have a dataset
        validation_summary = None
        if save_to_database and dataset and _db_session_factory:
            try:
                async def get_validation_summary():
                    async with _db_session_factory() as session:
                        comment_repository = CommentRepository(Comment, session)
                        summary = await comment_repository.get_validation_summary(dataset.id)
                        return summary

                validation_summary = _loop.run_until_complete(get_validation_summary())
                logger.info(f"Validation summary: {validation_summary}")
            except Exception as validation_error:
                logger.warning(f"Failed to get validation summary: {str(validation_error)}")

        # Final success state
        result = {
            'status': 'SUCCESS',
            'message': f'Successfully processed {batch_count} batches',
            'batches_processed': batch_count,
            'total_batches_processed': batch_count,
            'total_rows': total_rows,
            'total_rows_classified': len(final_results),
            'total_processed_rows': total_processed_rows,
            'total_saved_comments': total_saved_comments,
            'brand_name': ', '.join(sorted(all_brands)) if all_brands else brand_name,
            'country': country,
            'final_result_columns': final_results.columns.tolist(),
            's3_file_key': s3_file_key,
            'batch_size': batch_size,
            'processed_all_batches': process_all_batches,
            'saved_to_database': save_to_database,
            'validation_summary': validation_summary
        }

        # Mark job as completed in database
        try:
            _run_async(_mark_job_completed(celery_task_id, result))
            logger.info(f"Marked job as completed in database: {celery_task_id}")
        except Exception as job_error:
            logger.warning(f"Failed to mark job as completed: {str(job_error)}")

        logger.info(f"S3 Classification Task Completed: {result}")
        return result

    except SoftTimeLimitExceeded:
        logger.error("[V1] Task hit soft time limit (110 min) — saving partial results")
        try:
            celery_task_id = current_task.request.id
            _run_async(_mark_job_failed(
                celery_task_id,
                "Task exceeded time limit (110 min). Partial results may have been saved.",
            ))
        except Exception:
            pass
        current_task.update_state(
            state='FAILURE',
            meta={
                'error': 'Task exceeded time limit',
                'status': 'Task timed out — partial results may have been saved',
            },
        )
        raise

    except Exception as e:
        # Log full traceback for debugging
        error_traceback = traceback.format_exc()
        logger.error(f"S3 classification task failed: {str(e)}\n{error_traceback}")

        # Mark job as failed in database
        try:
            celery_task_id = current_task.request.id
            _run_async(_mark_job_failed(celery_task_id, str(e)))
            logger.info(f"Marked job as failed in database: {celery_task_id}")
        except Exception as job_error:
            logger.warning(f"Failed to mark job as failed: {str(job_error)}")

        # Update task state to FAILURE with error details
        current_task.update_state(
            state='FAILURE',
            meta={
                'error': str(e),
                'traceback': error_traceback,
                'status': 'Task failed'
            }
        )

        raise Exception(f"Classification task failed: {str(e)}")

    finally:
        # Always clean up the shared DB engine and event loop, even on error
        if '_db_engine' in dir() and _db_engine:
            try:
                _loop.run_until_complete(_db_engine.dispose())
            except Exception:
                pass
        if '_loop' in dir() and _loop and not _loop.is_closed():
            try:
                _loop.close()
            except Exception:
                pass


@celery_app.task(bind=True, name="poll_batch_classification")
def poll_batch_classification(self, celery_task_id: str, batch_job_names_json: str):
    """Poll Gemini Batch API status and process results when all jobs complete.

    Self-rescheduling task that checks batch job states every GEMINI_BATCH_POLL_INTERVAL
    seconds. When all jobs succeed, it parses results, merges them into the original
    DataFrame, saves to DB, indexes to OpenSearch, and marks the job as complete.

    Args:
        celery_task_id: The original classify_s3_file_task's Celery task ID.
        batch_job_names_json: JSON string mapping classification types to batch job names.
    """
    logger.info(f"[BATCH POLL] Checking batch jobs for task: {celery_task_id}")

    try:
        batch_job_names = json.loads(batch_job_names_json)
        batch_service = GeminiBatchService()

        # --- Timeout guard ---------------------------------------------------
        from datetime import datetime as _dt

        ctx = _load_batch_context(celery_task_id)
        if ctx is None:
            error_msg = (
                "Batch context missing from Redis (expired or evicted). "
                "Cannot continue polling."
            )
            logger.error(f"[BATCH POLL] {error_msg}")
            _run_async(_mark_job_failed(celery_task_id, error_msg))
            return {"status": "failed", "error": error_msg}

        submitted_at_str = ctx.get("batch_submitted_at")
        if submitted_at_str:
            submitted_at = _dt.fromisoformat(submitted_at_str)
            elapsed_hours = (_dt.utcnow() - submitted_at).total_seconds() / 3600

            logger.info(
                f"[BATCH POLL] Elapsed: {elapsed_hours:.1f}h "
                f"(max {config.GEMINI_BATCH_MAX_POLL_HOURS}h)"
            )

            if elapsed_hours > config.GEMINI_BATCH_MAX_POLL_HOURS:
                timeout_msg = (
                    f"Batch polling timed out after {elapsed_hours:.1f} hours "
                    f"(limit: {config.GEMINI_BATCH_MAX_POLL_HOURS}h). "
                    f"Cancelling Gemini batch jobs."
                )
                logger.error(f"[BATCH POLL] {timeout_msg}")

                # Cancel all Gemini batch jobs
                try:
                    batch_service.cancel_all_batch_jobs(batch_job_names)
                    logger.info("[BATCH POLL] Cancelled all Gemini batch jobs")
                except Exception as cancel_err:
                    logger.warning(
                        f"[BATCH POLL] Error cancelling batch jobs: {cancel_err}"
                    )

                _run_async(_mark_job_failed(celery_task_id, timeout_msg))
                _cleanup_batch_data(celery_task_id)
                return {
                    "status": "timeout",
                    "elapsed_hours": round(elapsed_hours, 1),
                    "error": timeout_msg,
                }
        else:
            # Old job without batch_submitted_at — skip timeout check
            logger.info(
                "[BATCH POLL] No batch_submitted_at in context, "
                "skipping timeout check (legacy job)"
            )
        # --- End timeout guard ------------------------------------------------

        # Check all batch job statuses
        status_result = batch_service.check_all_batch_statuses(batch_job_names)
        logger.info(f"[BATCH POLL] Statuses: {status_result['statuses']}")

        if not status_result["all_complete"]:
            # Not all jobs complete yet - reschedule
            # Count individual succeeded jobs across all types
            completed_count = sum(
                1
                for type_statuses in status_result["statuses"].values()
                for s in (type_statuses if isinstance(type_statuses, list) else [type_statuses])
                if s == "JOB_STATE_SUCCEEDED"
            )
            total_jobs = sum(
                len(v) if isinstance(v, list) else 1
                for v in status_result["statuses"].values()
            )

            # Update job progress
            try:
                _run_async(_update_job_progress(
                    celery_task_id,
                    current_batch=completed_count,
                    processed_rows=0,
                    total_rows=total_jobs,
                ))
            except Exception:
                pass

            # Reschedule
            poll_batch_classification.apply_async(
                args=[celery_task_id, batch_job_names_json],
                countdown=config.GEMINI_BATCH_POLL_INTERVAL,
            )
            return {
                "status": "polling",
                "statuses": status_result["statuses"],
            }

        # All jobs complete
        if not status_result["all_succeeded"]:
            # Some jobs failed — collect types with any non-succeeded job
            failed = {}
            for t, type_statuses in status_result["statuses"].items():
                states = type_statuses if isinstance(type_statuses, list) else [type_statuses]
                non_succeeded = [s for s in states if s != "JOB_STATE_SUCCEEDED"]
                if non_succeeded:
                    failed[t] = non_succeeded
            error_msg = f"Batch jobs failed: {failed}"
            logger.error(f"[BATCH POLL] {error_msg}")
            _run_async(_mark_job_failed(celery_task_id, error_msg))
            _cleanup_batch_data(celery_task_id)
            return {"status": "failed", "failed_types": failed}

        # === ALL SUCCEEDED - Process results ===
        logger.info(f"[BATCH POLL] All batch jobs succeeded, processing results...")

        # 1. Collect results from batch API
        all_results = batch_service.collect_all_results(batch_job_names)
        logger.info(f"[BATCH POLL] Collected results for {len(all_results)} UIDs")

        # 2. Load DataFrame and context from Redis
        full_df, context = _load_batch_data(celery_task_id)
        logger.info(f"[BATCH POLL] Loaded DataFrame ({len(full_df)} rows) from Redis")

        # 3. Merge classification results into DataFrame
        final_df = batch_service.merge_results_into_dataframe(full_df, all_results)
        total_rows = context.get("total_rows", len(final_df))

        # 4. Save to database if requested
        total_saved_comments = 0
        dataset_id_str = context.get("dataset_id")
        dataset_name = context.get("dataset_name", "")
        save_to_database = context.get("save_to_database", True)
        tenant_slug = context.get("tenant_slug", "")

        if save_to_database and len(final_df) > 0:
            from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
            from sqlalchemy.orm import sessionmaker
            from uuid import UUID

            dataset_id = UUID(dataset_id_str) if dataset_id_str else None

            # Save in chunks of 100 rows
            chunk_size = 100
            for start_idx in range(0, len(final_df), chunk_size):
                chunk_df = final_df.iloc[start_idx:start_idx + chunk_size]
                start_row_number = start_idx + 1

                try:
                    engine = create_async_engine(config.database_url, echo=False)
                    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

                    async def save_chunk(
                        _engine=engine,
                        _async_session=async_session,
                        _chunk_df=chunk_df,
                        _dataset_id=dataset_id,
                        _start_row=start_row_number,
                    ):
                        try:
                            async with _async_session() as session:
                                comment_repo = CommentRepository(Comment, session)
                                saved = await comment_repo.create_from_dataframe_batch(
                                    _chunk_df,
                                    dataset_id=_dataset_id,
                                    session=session,
                                    start_row_number=_start_row,
                                )
                                return saved
                        finally:
                            await _engine.dispose()

                    saved_comments = _run_async(save_chunk())
                    total_saved_comments += len(saved_comments)

                    # Index to OpenSearch
                    if config.OPENSEARCH_ENABLED and saved_comments:
                        try:
                            from core.services.opensearch_service import get_opensearch_service
                            os_service = get_opensearch_service()
                            os_service.create_index(tenant_slug)

                            os_docs = []
                            for comment in saved_comments:
                                doc = os_service.transform_comment_for_indexing(
                                    comment.__dict__,
                                    dataset_name=dataset_name,
                                    tenant_slug=tenant_slug,
                                )
                                os_docs.append(doc)

                            if os_docs:
                                os_result = os_service.bulk_index(tenant_slug, os_docs)
                                logger.info(
                                    f"[BATCH POLL] Indexed chunk to OpenSearch: "
                                    f"{os_result['success']} docs"
                                )
                        except Exception as os_error:
                            logger.warning(
                                f"[BATCH POLL] OpenSearch indexing error: {os_error}"
                            )

                except Exception as db_error:
                    logger.error(
                        f"[BATCH POLL] DB save error at row {start_idx}: {db_error}"
                    )
                    logger.error(f"[BATCH POLL] Traceback: {traceback.format_exc()}")

            logger.info(f"[BATCH POLL] Saved {total_saved_comments} comments to DB")

        # 5. Get validation summary
        validation_summary = None
        if save_to_database and dataset_id_str:
            try:
                from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
                from sqlalchemy.orm import sessionmaker
                from uuid import UUID

                engine = create_async_engine(config.database_url, echo=False)
                async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

                async def get_summary():
                    try:
                        async with async_session() as session:
                            comment_repo = CommentRepository(Comment, session)
                            return await comment_repo.get_validation_summary(
                                UUID(dataset_id_str)
                            )
                    finally:
                        await engine.dispose()

                validation_summary = _run_async(get_summary())
            except Exception as e:
                logger.warning(f"[BATCH POLL] Failed to get validation summary: {e}")

        # 6. Mark job completed
        result = {
            'status': 'SUCCESS',
            'message': f'Batch classification completed for {total_rows} rows',
            'is_batch_mode': True,
            'total_rows': total_rows,
            'total_processed_rows': len(final_df),
            'total_saved_comments': total_saved_comments,
            'brand_name': context.get('brand_name', ''),
            'country': context.get('country', ''),
            's3_file_key': context.get('s3_file_key', ''),
            'saved_to_database': save_to_database,
            'validation_summary': validation_summary,
            'batch_job_names': batch_job_names,
        }

        try:
            _run_async(_mark_job_completed(celery_task_id, result))
            logger.info(f"[BATCH POLL] Marked job as completed: {celery_task_id}")
        except Exception as e:
            logger.warning(f"[BATCH POLL] Failed to mark job completed: {e}")

        # 7. Cleanup Redis
        _cleanup_batch_data(celery_task_id)

        logger.info(f"[BATCH POLL] Batch classification completed: {result}")
        return result

    except Exception as e:
        error_traceback = traceback.format_exc()
        logger.error(f"[BATCH POLL] Error: {e}\n{error_traceback}")

        try:
            _run_async(_mark_job_failed(celery_task_id, str(e)))
        except Exception:
            pass

        _cleanup_batch_data(celery_task_id)
        raise


# ============================================================
# V2: Memory-Safe Classification Pipeline
# ============================================================
#
# All functions below are self-contained; they do NOT reuse any
# of the v1 helpers above (apply_column_mapping,
# standardize_excel_dataframe, _store_batch_data, etc.).
#
# Peak memory target: 1 batch (~100 rows) resident at any time.
# ============================================================


# --------------- Step 1: Single-batch processing ---------------

def _process_single_batch_v2(
    raw_df: pd.DataFrame,
    column_mapping: Dict[str, str],
    uid_offset: int,
) -> tuple:
    """Process one raw Excel batch into a standardised DataFrame.

    1. Apply column mapping (rename user columns -> system columns).
    2. Ensure all required system columns exist, fill defaults.
    3. Assign UIDs: UID{offset+1:05d} … UID{offset+N:05d}.

    Args:
        raw_df: Raw DataFrame straight from S3 streaming.
        column_mapping: ``{system_field: source_column}`` mapping.
        uid_offset: 0-based offset for UID numbering.

    Returns:
        ``(standardised_df, brands_set)``
    """
    df = raw_df  # operate on the batch directly — no full-dataset copy

    # 1. Apply column mapping: source_column -> system_field
    if column_mapping:
        rename_dict = {}
        for system_field, source_column in column_mapping.items():
            if source_column and source_column in df.columns:
                rename_dict[source_column] = system_field
        if rename_dict:
            df = df.rename(columns=rename_dict)

    # 2. Ensure required system columns exist
    REQUIRED_COLUMNS = [
        'uid', 'comment_message', 'comment_date', 'brand_name',
        'country', 'original_post_title', 'commenter_name',
        'original_sentiment', 'comment_id',
    ]
    DEFAULTS = {
        'uid': None,
        'comment_message': '',
        'comment_date': None,
        'brand_name': None,
        'country': None,
        'original_post_title': '',
        'commenter_name': 'Unknown',
        'original_sentiment': 'neutral',
        'comment_id': None,
    }
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = DEFAULTS.get(col)

    # 2b. Sanitise text columns — fill NaN and coerce non-string values
    #     so downstream CSV serialisation and DB inserts never choke on
    #     unexpected types (float NaN, numeric cells, etc.)
    for text_col in ['comment_message', 'original_post_title', 'commenter_name', 'original_sentiment']:
        if text_col in df.columns:
            df[text_col] = df[text_col].fillna(DEFAULTS.get(text_col, '')).astype(str)

    # 2c. Sanitise comment_id — coerce to string early so pandas doesn't
    #     misparse hex-like IDs (e.g. "68e6f7a1...") as scientific notation floats.
    #     _parse_comment_id() in CommentRepository handles string→int conversion.
    if 'comment_id' in df.columns:
        df['comment_id'] = df['comment_id'].apply(
            lambda v: str(v) if pd.notna(v) and v != '' else None
        )

    # 3. Assign UIDs (always overwrite)
    n = len(df)
    df['uid'] = [f"UID{uid_offset + i + 1:05d}" for i in range(n)]

    # Keep only the required columns (in order)
    df = df[REQUIRED_COLUMNS]

    # Collect unique brand names
    brands: set = set()
    for val in df['brand_name'].dropna().unique():
        if isinstance(val, str):
            for b in val.split(','):
                b = b.strip()
                if b:
                    brands.add(b)

    return df, brands


# --------------- Step 2: S3 batch iterator ---------------

def _iterate_s3_batches_v2(
    s3_file_key: str,
    batch_size: int,
    column_mapping: Dict[str, str],
):
    """Generator yielding ``(standardised_df, batch_info)`` tuples.

    Wraps :pymethod:`S3Client.stream_excel_in_batches` with
    :pyfunc:`_process_single_batch_v2`.  Each iteration holds at most
    one batch in memory.

    Yields:
        ``(standardised_df, info_dict)`` where ``info_dict`` contains
        ``batch_number``, ``start_row``, ``end_row``, ``total_rows``,
        ``is_last_batch``, and ``brands``.
    """
    s3_client = S3Client()
    uid_offset = 0

    for raw_batch in s3_client.stream_excel_in_batches(s3_file_key, batch_size):
        raw_info = raw_batch.attrs.get('batch_info', {})

        standardised, brands = _process_single_batch_v2(
            raw_batch, column_mapping, uid_offset,
        )
        uid_offset += len(standardised)

        info = {
            'batch_number': raw_info.get('batch_number', 0),
            'start_row': raw_info.get('start_row', 0),
            'end_row': raw_info.get('end_row', 0),
            'total_rows': raw_info.get('total_rows', 0),
            'is_last_batch': raw_info.get('is_last_batch', False),
            'brands': brands,
        }
        yield standardised, info


# --------------- Step 3: File metadata extraction ---------------

def _extract_file_metadata_v2(
    s3_file_key: str,
    batch_size: int,
    column_mapping: Dict[str, str],
) -> Dict[str, Any]:
    """Read the first batch to extract dataset-level metadata.

    Returns:
        Dict with ``brand_name``, ``country``, ``total_rows``.
    """
    for standardised, info in _iterate_s3_batches_v2(
        s3_file_key, batch_size, column_mapping,
    ):
        brand_name = None
        country = None

        # First non-null brand_name
        non_null_brands = standardised['brand_name'].dropna()
        if not non_null_brands.empty:
            brand_name = str(non_null_brands.iloc[0])

        # First non-null country
        non_null_countries = standardised['country'].dropna()
        if not non_null_countries.empty:
            country = str(non_null_countries.iloc[0])

        total_rows = info.get('total_rows', len(standardised))

        # Discard the batch; we only needed the first one.
        del standardised
        return {
            'brand_name': brand_name,
            'country': country,
            'total_rows': total_rows,
        }

    # Empty file
    return {'brand_name': None, 'country': None, 'total_rows': 0}


# --------------- Step 4: Redis context helpers ---------------

def _save_context_v2(task_id: str, context_dict: dict):
    """Store lightweight JSON context in Redis (48 h TTL)."""
    r = _get_redis_client()
    r.set(f"batch_ctx_v2:{task_id}", json.dumps(context_dict), ex=172800)
    logger.info(
        f"[V2] Saved context to Redis ({len(json.dumps(context_dict))} bytes) "
        f"for task {task_id}"
    )


def _load_context_v2(task_id: str) -> Optional[dict]:
    """Load JSON context from Redis, or ``None`` if missing."""
    try:
        r = _get_redis_client()
        raw = r.get(f"batch_ctx_v2:{task_id}")
        if not raw:
            return None
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"[V2] Failed to load context: {e}")
        return None


def _cleanup_context_v2(task_id: str):
    """Delete context key from Redis."""
    try:
        r = _get_redis_client()
        r.delete(f"batch_ctx_v2:{task_id}")
    except Exception as e:
        logger.warning(f"[V2] Failed to cleanup context: {e}")


# --------------- Step 5: DB helpers ---------------

def _create_db_session_v2():
    """Create a fresh async engine + session factory.  Caller must dispose."""
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    from sqlalchemy.orm import sessionmaker

    engine = create_async_engine(config.database_url, echo=False)
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, factory


def _run_async_v2(coro):
    """Run an async coroutine in a new event loop (Celery-safe)."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


async def _create_job_v2(
    celery_task_id: str,
    s3_file_key: str,
    dataset_name: Optional[str],
    batch_size: int,
    save_to_database: bool,
):
    engine, factory = _create_db_session_v2()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            return await repo.create_job(
                celery_task_id=celery_task_id,
                s3_file_key=s3_file_key,
                dataset_name=dataset_name,
                batch_size=batch_size,
                save_to_database=save_to_database,
            )
    finally:
        await engine.dispose()


async def _mark_started_v2(celery_task_id: str, total_rows: int = 0):
    engine, factory = _create_db_session_v2()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            return await repo.mark_started(celery_task_id, total_rows)
    finally:
        await engine.dispose()


async def _update_progress_v2(
    celery_task_id: str,
    current_batch: int,
    processed_rows: int,
    total_rows: int,
    total_saved_comments: int = 0,
    token_usage: dict = None,
):
    engine, factory = _create_db_session_v2()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            return await repo.update_progress(
                celery_task_id, current_batch, processed_rows,
                total_rows, total_saved_comments,
                token_usage=token_usage,
            )
    finally:
        await engine.dispose()


async def _mark_completed_v2(celery_task_id: str, results: dict):
    engine, factory = _create_db_session_v2()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            return await repo.mark_completed(celery_task_id, results)
    finally:
        await engine.dispose()


async def _mark_failed_v2(celery_task_id: str, error_message: str):
    engine, factory = _create_db_session_v2()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            return await repo.mark_failed(celery_task_id, error_message)
    finally:
        await engine.dispose()


def _is_classification_cancelled(celery_task_id: str) -> bool:
    """Check if a classification task has been cancelled via Redis flag."""
    try:
        r = _get_redis_client()
        return r.get(f"cancelled:classification:{celery_task_id}") == b"true"
    except Exception as e:
        logger.warning(f"[V2] Redis cancellation check failed: {e}")
        return False


async def _mark_job_cancelled_v2(celery_task_id: str, summary: str):
    """Mark a classification job as REVOKED with a cancellation summary."""
    engine, factory = _create_db_session_v2()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            return await repo.update_status(
                celery_task_id,
                status="REVOKED",
                error_message=summary,
            )
    finally:
        await engine.dispose()


async def _update_job_batch_info_v2(celery_task_id: str, batch_job_names_json: str):
    engine, factory = _create_db_session_v2()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            return await repo.update_status(
                celery_task_id,
                status="STARTED",
                is_batch_mode=True,
                gemini_batch_job_name=batch_job_names_json,
            )
    finally:
        await engine.dispose()


def _save_batch_to_db_v2(
    df: pd.DataFrame,
    dataset_id,
    dataset_name: str,
    start_row: int,
    tenant_slug: str = "",
):
    """Save one batch to PostgreSQL + OpenSearch.  Self-contained."""
    from uuid import UUID

    if dataset_id and isinstance(dataset_id, str):
        dataset_id = UUID(dataset_id)

    async def _save():
        engine, factory = _create_db_session_v2()
        try:
            async with factory() as session:
                repo = CommentRepository(Comment, session)
                saved = await repo.create_from_dataframe_batch(
                    df,
                    dataset_id=dataset_id,
                    session=session,
                    start_row_number=start_row,
                )
                return saved
        finally:
            await engine.dispose()

    saved_comments = _run_async_v2(_save())

    # Dual-write to OpenSearch
    if config.OPENSEARCH_ENABLED and saved_comments:
        try:
            from core.services.opensearch_service import get_opensearch_service
            os_service = get_opensearch_service()
            os_service.create_index(tenant_slug)

            os_docs = [
                os_service.transform_comment_for_indexing(
                    c.__dict__, dataset_name=dataset_name, tenant_slug=tenant_slug,
                )
                for c in saved_comments
            ]
            if os_docs:
                os_result = os_service.bulk_index(tenant_slug, os_docs)
                logger.info(
                    f"[V2] OpenSearch indexed: {os_result['success']} docs, "
                    f"{os_result['errors']} errors"
                )
        except Exception as os_err:
            logger.warning(f"[V2] OpenSearch indexing error: {os_err}")

    return saved_comments


def _batch_already_saved(dataset_id, start_row: int, end_row: int, tenant_slug: str = "") -> bool:
    """Check if a batch of rows is already saved in the database (dedup on restart)."""
    from uuid import UUID
    from sqlalchemy import select, func

    if dataset_id and isinstance(dataset_id, str):
        dataset_id = UUID(dataset_id)

    expected_count = end_row - start_row

    async def _check():
        engine, factory = _create_db_session_v2()
        try:
            async with factory() as session:
                result = await session.execute(
                    select(func.count()).select_from(Comment).where(
                        Comment.dataset_id == dataset_id,
                        Comment.row_number >= start_row,
                        Comment.row_number < end_row,
                    )
                )
                count = result.scalar()
                return count >= expected_count
        finally:
            await engine.dispose()

    return _run_async_v2(_check())


def _ensure_batch_opensearch_indexed(
    dataset_id, start_row: int, end_row: int, dataset_name: str, tenant_slug: str,
):
    """Re-index a previously saved batch to OpenSearch (dedup recovery).

    Queries comments from Postgres for the given row range and indexes
    them to OpenSearch. No-op if OpenSearch is disabled.
    """
    if not config.OPENSEARCH_ENABLED:
        return

    from uuid import UUID
    from sqlalchemy import select

    if dataset_id and isinstance(dataset_id, str):
        dataset_id = UUID(dataset_id)

    async def _fetch():
        engine, factory = _create_db_session_v2()
        try:
            async with factory() as session:
                result = await session.execute(
                    select(Comment).where(
                        Comment.dataset_id == dataset_id,
                        Comment.row_number >= start_row,
                        Comment.row_number < end_row,
                    )
                )
                return result.scalars().all()
        finally:
            await engine.dispose()

    comments = _run_async_v2(_fetch())
    if not comments:
        return

    from core.services.opensearch_service import get_opensearch_service
    os_service = get_opensearch_service()
    os_service.create_index(tenant_slug)

    os_docs = [
        os_service.transform_comment_for_indexing(
            c.__dict__, dataset_name=dataset_name, tenant_slug=tenant_slug,
        )
        for c in comments
    ]
    if os_docs:
        os_result = os_service.bulk_index(tenant_slug, os_docs)
        logger.info(
            f"[V2] OpenSearch reindex (dedup): {os_result['success']} docs, "
            f"{os_result['errors']} errors"
        )


def _merge_batch_results_v2(
    batch_df: pd.DataFrame,
    all_results: Dict[str, Dict[str, dict]],
) -> pd.DataFrame:
    """Merge classification results into a single batch by UID lookup.

    Only touches UIDs present in *batch_df*, avoiding iteration over
    the entire results dict.
    """
    from core.services.gemini_batch_service import GeminiBatchService

    col_map = GeminiBatchService.COLUMN_MAPPING  # e.g. {"sentiment": "sentiment_classification"}

    rows = []
    for uid in batch_df['uid']:
        uid_str = str(uid)
        uid_data = all_results.get(uid_str, {})
        row = {'uid': uid_str}
        for cls_type, col_name in col_map.items():
            data = uid_data.get(cls_type)
            row[col_name] = json.dumps(data) if data is not None else None
        rows.append(row)

    if not rows:
        for col_name in col_map.values():
            batch_df[col_name] = None
        return batch_df

    cls_df = pd.DataFrame(rows)
    batch_df['uid'] = batch_df['uid'].astype(str)
    cls_df['uid'] = cls_df['uid'].astype(str)

    merged = pd.merge(batch_df, cls_df, on='uid', how='left')
    return merged


# --------------- Step 6: Main Celery task ---------------

@celery_app.task(bind=True, name="classify_s3_file_v2")
def classify_s3_file_task_v2(
    self,
    s3_file_key: str,
    dataset_name: Optional[str] = None,
    sentiment_prompt: str = "",
    category_prompt: str = "",
    product_prompt: str = "",
    batch_size: int = 250,
    save_to_database: bool = True,
    column_mapping: Optional[Dict[str, str]] = None,
    tenant_slug: str = "",
    model_name: Optional[str] = None,
    filter_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Memory-safe classification task.

    Peak memory: ~1 batch (``batch_size`` rows) at any time.
    """
    column_mapping = column_mapping or {}
    if not tenant_slug:
        raise ValueError("tenant_slug is required but was not provided")

    missing_prompts = [
        name for name, val in [
            ("sentiment_prompt", sentiment_prompt),
            ("category_prompt", category_prompt),
            ("product_prompt", product_prompt),
        ] if not val
    ]
    if missing_prompts:
        raise ValueError(
            f"Classification prompts must be provided by the classifier template. "
            f"Missing: {', '.join(missing_prompts)}"
        )

    try:
        celery_task_id = current_task.request.id
        logger.info(f"[V2] Starting classification task: {celery_task_id}")

        # Create job record
        try:
            _run_async_v2(_create_job_v2(
                celery_task_id, s3_file_key, dataset_name,
                batch_size, save_to_database,
            ))
        except Exception as e:
            logger.warning(f"[V2] Failed to create job record: {e}")

        current_task.update_state(
            state='PROGRESS',
            meta={'current': 0, 'total': 0, 'status': 'Initializing...'},
        )

        # ----------------------------------------------------------
        # 1. Extract metadata from first batch (then discard it)
        # ----------------------------------------------------------
        metadata = _extract_file_metadata_v2(s3_file_key, batch_size, column_mapping)
        brand_name = metadata['brand_name']
        country = metadata['country']
        total_rows = metadata['total_rows']

        if not brand_name:
            brand_name = "BRAND"
            logger.warning("[V2] brand_name not found, using default")
        if not country:
            country = "HK"
            logger.warning("[V2] country not found, using default")

        logger.info(f"[V2] Metadata: brand={brand_name}, country={country}, rows={total_rows}")

        # Mark started
        try:
            _run_async_v2(_mark_started_v2(celery_task_id, total_rows))
        except Exception as e:
            logger.warning(f"[V2] Failed to mark started: {e}")

        # ----------------------------------------------------------
        # 2. Create dataset record
        # ----------------------------------------------------------
        final_dataset_name = dataset_name or f"{brand_name} {country} Classification Data"
        dataset_description = (
            f"Classification data for {brand_name} in {country} from {s3_file_key}"
        )
        dataset = None
        try:
            async def _create_dataset():
                engine, factory = _create_db_session_v2()
                try:
                    async with factory() as session:
                        repo = DatasetRepository(Dataset, session)
                        return await repo.create_or_get_dataset(
                            identifier=s3_file_key,
                            name=final_dataset_name,
                            description=dataset_description,
                            filter_options=filter_options,
                        )
                finally:
                    await engine.dispose()

            dataset = _run_async_v2(_create_dataset())
            logger.info(f"[V2] Dataset: {dataset.identifier} (ID: {dataset.id})")
        except Exception as e:
            logger.warning(f"[V2] Dataset creation failed: {e}")

        # ----------------------------------------------------------
        # 3. Build classification prompts
        # ----------------------------------------------------------
        gemini_client = GeminiClient(model_name=model_name) if model_name else GeminiClient()
        classifications_to_run = gemini_client.get_classification_prompts(
            brand_name, sentiment_prompt, category_prompt, product_prompt,
        )

        # ----------------------------------------------------------
        # 4. Decide: batch mode or real-time
        # ----------------------------------------------------------
        use_batch_mode = (
            total_rows > config.GEMINI_BATCH_THRESHOLD_ROWS
            and config.GEMINI_BATCH_API_ENABLED
        )

        if use_batch_mode:
            # ======================================================
            # BATCH MODE — submit to Gemini Batch API per-batch
            # ======================================================
            logger.info(
                f"[V2 BATCH] {total_rows} rows > threshold "
                f"({config.GEMINI_BATCH_THRESHOLD_ROWS}). Using Batch API."
            )
            current_task.update_state(
                state='PROGRESS',
                meta={
                    'status': 'Submitting batches to Gemini Batch API...',
                    'total_rows': total_rows,
                    'is_batch_mode': True,
                },
            )

            batch_service = GeminiBatchService(model=model_name) if model_name else GeminiBatchService()
            accumulated_job_names: Dict[str, list] = {}
            all_brands: set = set()
            processed_rows = 0

            for standardised, info in _iterate_s3_batches_v2(
                s3_file_key, batch_size, column_mapping,
            ):
                # --- Cancellation check ---
                if _is_classification_cancelled(celery_task_id):
                    cancel_msg = (
                        f"Cancelled by user during batch submission at batch {info['batch_number']}. "
                        f"Submitted {processed_rows}/{total_rows} rows."
                    )
                    logger.info(f"[V2 BATCH] {cancel_msg}")
                    try:
                        _run_async_v2(_mark_job_cancelled_v2(celery_task_id, cancel_msg))
                    except Exception:
                        pass
                    return {
                        'status': 'CANCELLED',
                        'message': cancel_msg,
                        'total_rows': total_rows,
                        'total_processed_rows': processed_rows,
                        'is_batch_mode': True,
                    }

                # Submit this batch's classification jobs
                job_names = batch_service.submit_classification_batch_jobs(
                    standardised, classifications_to_run,
                )

                # Merge into accumulated dict
                for cls_type, names in job_names.items():
                    accumulated_job_names.setdefault(cls_type, []).extend(names)

                all_brands.update(info.get('brands', set()))
                processed_rows += len(standardised)

                # Free memory
                del standardised

                # Progress
                pct = int((processed_rows / total_rows) * 100) if total_rows else 0
                current_task.update_state(
                    state='PROGRESS',
                    meta={
                        'status': f'Submitted batch {info["batch_number"]}',
                        'total_rows': total_rows,
                        'total_processed_rows': processed_rows,
                        'progress_percentage': pct,
                        'is_batch_mode': True,
                    },
                )
                try:
                    _run_async_v2(_update_progress_v2(
                        celery_task_id, info['batch_number'],
                        processed_rows, total_rows,
                    ))
                except Exception:
                    pass

            # Save job names to ClassificationJob
            batch_job_names_json = json.dumps(accumulated_job_names)
            try:
                _run_async_v2(_update_job_batch_info_v2(
                    celery_task_id, batch_job_names_json,
                ))
            except Exception as e:
                logger.warning(f"[V2 BATCH] Failed to update batch info: {e}")

            # Store lightweight context in Redis (~1 KB)
            from datetime import datetime as _dt
            _save_context_v2(celery_task_id, {
                's3_file_key': s3_file_key,
                'column_mapping': column_mapping,
                'batch_size': batch_size,
                'dataset_id': str(dataset.id) if dataset else None,
                'dataset_name': final_dataset_name,
                'brand_name': ', '.join(sorted(all_brands)) if all_brands else brand_name,
                'country': country,
                'total_rows': total_rows,
                'save_to_database': save_to_database,
                'batch_submitted_at': _dt.utcnow().isoformat(),
                'uid_total': processed_rows,
                'tenant_slug': tenant_slug,
            })

            # Schedule poll task
            poll_batch_classification_v2.apply_async(
                args=[celery_task_id, batch_job_names_json],
                countdown=config.GEMINI_BATCH_POLL_INTERVAL,
            )

            current_task.update_state(
                state='PROGRESS',
                meta={
                    'status': 'Batch jobs submitted to Gemini API (50% cost savings)',
                    'is_batch_mode': True,
                    'total_rows': total_rows,
                    'batch_job_names': accumulated_job_names,
                    'progress_percentage': 5,
                },
            )

            result = {
                'status': 'BATCH_SUBMITTED',
                'message': (
                    f'Submitted {sum(len(v) for v in accumulated_job_names.values())} '
                    f'batch jobs for {total_rows} rows'
                ),
                'is_batch_mode': True,
                'total_rows': total_rows,
                'batch_job_names': accumulated_job_names,
                'brand_name': ', '.join(sorted(all_brands)) if all_brands else brand_name,
                'country': country,
                's3_file_key': s3_file_key,
            }
            logger.info(f"[V2 BATCH] Submitted: {accumulated_job_names}")
            return result

        else:
            if total_rows > config.REALTIME_MAX_ROWS:
                raise ValueError(
                    f"Dataset has {total_rows:,} rows which exceeds the real-time processing "
                    f"limit of {config.REALTIME_MAX_ROWS:,} rows. "
                    f"Please enable Batch API processing for large datasets "
                    f"(GEMINI_BATCH_API_ENABLED=true)."
                )

            logger.info(f"[V2 RT] Real-time mode for {total_rows} rows")

            all_brands: set = set()
            total_processed = 0
            total_saved = 0

            for standardised, info in _iterate_s3_batches_v2(
                s3_file_key, batch_size, column_mapping,
            ):
                batch_num = info['batch_number']
                all_brands.update(info.get('brands', set()))

                # --- Cancellation check ---
                if _is_classification_cancelled(celery_task_id):
                    cancel_msg = (
                        f"Cancelled by user at batch {batch_num}. "
                        f"Processed {total_processed}/{total_rows} rows, "
                        f"saved {total_saved} comments."
                    )
                    logger.info(f"[V2 RT] {cancel_msg}")
                    try:
                        _run_async_v2(_mark_job_cancelled_v2(celery_task_id, cancel_msg))
                    except Exception:
                        pass
                    return {
                        'status': 'CANCELLED',
                        'message': cancel_msg,
                        'total_rows': total_rows,
                        'total_processed_rows': total_processed,
                        'total_saved_comments': total_saved,
                    }

                current_task.update_state(
                    state='PROGRESS',
                    meta={
                        'current': batch_num,
                        'total_rows': total_rows,
                        'total_processed_rows': total_processed,
                        'status': f'Processing batch {batch_num}: {len(standardised)} rows',
                    },
                )

                # Dedup: skip batches already persisted (e.g. task restarted mid-way)
                if save_to_database and dataset:
                    start_row = info.get('start_row', 1)
                    end_row = start_row + len(standardised)
                    try:
                        if _batch_already_saved(dataset.id, start_row, end_row, tenant_slug):
                            logger.info(f"[V2 RT] Batch {batch_num} (rows {start_row}-{end_row}) already saved, skipping DB insert")
                            total_processed += len(standardised)
                            total_saved += len(standardised)
                            try:
                                _ensure_batch_opensearch_indexed(
                                    dataset.id, start_row, end_row,
                                    final_dataset_name, tenant_slug,
                                )
                            except Exception as os_err:
                                logger.warning(f"[V2 RT] OpenSearch reindex for dedup batch {batch_num}: {os_err}")
                            del standardised
                            continue
                    except Exception as dedup_err:
                        logger.warning(f"[V2 RT] Dedup check failed for batch {batch_num}, proceeding: {dedup_err}")

                # Classify with rate-limit cooldown retry
                results_df = None
                batch_usage_collector = []
                cancel_check = lambda: _is_classification_cancelled(celery_task_id)
                for rate_limit_retry in range(config.RATE_LIMIT_MAX_RETRIES):
                    try:
                        results_df = gemini_client.classify_dataframe(
                            df=standardised,
                            classifications=classifications_to_run,
                            is_cancelled=cancel_check,
                            usage_collector=batch_usage_collector,
                        )
                        break
                    except ClassificationCancelledError:
                        cancel_msg = (
                            f"Cancelled by user during batch {batch_num} processing. "
                            f"Processed {total_processed}/{total_rows} rows, "
                            f"saved {total_saved} comments."
                        )
                        logger.info(f"[V2 RT] {cancel_msg}")
                        try:
                            _run_async_v2(_mark_job_cancelled_v2(celery_task_id, cancel_msg))
                        except Exception:
                            pass
                        return {
                            'status': 'CANCELLED',
                            'message': cancel_msg,
                            'total_rows': total_rows,
                            'total_processed_rows': total_processed,
                            'total_saved_comments': total_saved,
                        }
                    except Exception as classify_err:
                        if is_rate_limit_error(classify_err) and rate_limit_retry < config.RATE_LIMIT_MAX_RETRIES - 1:
                            cooldown = config.RATE_LIMIT_COOLDOWN_SECONDS
                            logger.warning(
                                f"[V2 RT] Rate limit on batch {batch_num} "
                                f"(attempt {rate_limit_retry + 1}/{config.RATE_LIMIT_MAX_RETRIES}), "
                                f"cooldown {cooldown}s..."
                            )
                            current_task.update_state(
                                state='PROGRESS',
                                meta={
                                    'current': batch_num,
                                    'total_rows': total_rows,
                                    'total_processed_rows': total_processed,
                                    'status': f'Rate limited — cooling down {cooldown}s (attempt {rate_limit_retry + 1})...',
                                },
                            )
                            time.sleep(cooldown)
                            continue
                        else:
                            logger.error(f"[V2 RT] Classification failed for batch {batch_num}, skipping: {classify_err}")
                            logger.error(traceback.format_exc())
                            break

                if results_df is None:
                    del standardised
                    continue

                total_processed += len(results_df)

                # Save to DB
                if save_to_database and len(results_df) > 0:
                    try:
                        saved = _save_batch_to_db_v2(
                            results_df,
                            dataset_id=dataset.id if dataset else None,
                            dataset_name=final_dataset_name,
                            start_row=info.get('start_row', 1),
                            tenant_slug=tenant_slug,
                        )
                        total_saved += len(saved)
                    except Exception as db_err:
                        logger.error(f"[V2 RT] DB save error batch {batch_num}: {db_err}")
                        logger.error(traceback.format_exc())

                # Free memory
                del standardised, results_df

                # Progress
                pct = int((total_processed / total_rows) * 100) if total_rows else 0
                current_task.update_state(
                    state='PROGRESS',
                    meta={
                        'current': batch_num,
                        'total_rows': total_rows,
                        'total_processed_rows': total_processed,
                        'progress_percentage': pct,
                        'total_saved_comments': total_saved,
                        'status': f'Completed batch {batch_num}',
                    },
                )
                # Remap usage keys for classification naming convention
                batch_token_usage = None
                if batch_usage_collector:
                    from core.services.litellm_client import aggregate_usage
                    raw = aggregate_usage(batch_usage_collector)
                    batch_token_usage = {
                        "input_tokens": raw["prompt_tokens"],
                        "output_tokens": raw["completion_tokens"],
                        "total_tokens": raw["total_tokens"],
                    }

                try:
                    _run_async_v2(_update_progress_v2(
                        celery_task_id, batch_num,
                        total_processed, total_rows, total_saved,
                        token_usage=batch_token_usage,
                    ))
                except Exception:
                    pass

            if total_processed == 0:
                raise Exception("No data was processed from S3 file")

            # Validation summary
            validation_summary = None
            if save_to_database and dataset:
                try:
                    async def _get_summary():
                        engine, factory = _create_db_session_v2()
                        try:
                            async with factory() as session:
                                repo = CommentRepository(Comment, session)
                                return await repo.get_validation_summary(dataset.id)
                        finally:
                            await engine.dispose()

                    validation_summary = _run_async_v2(_get_summary())
                except Exception as e:
                    logger.warning(f"[V2 RT] Validation summary failed: {e}")

            result = {
                'status': 'SUCCESS',
                'message': f'Processed {total_processed} rows',
                'total_rows': total_rows,
                'total_rows_classified': total_processed,
                'total_processed_rows': total_processed,
                'total_batches_processed': batch_num if total_processed > 0 else 0,
                'total_saved_comments': total_saved,
                'brand_name': ', '.join(sorted(all_brands)) if all_brands else brand_name,
                'country': country,
                's3_file_key': s3_file_key,
                'batch_size': batch_size,
                'saved_to_database': save_to_database,
                'validation_summary': validation_summary,
            }

            try:
                _run_async_v2(_mark_completed_v2(celery_task_id, result))
            except Exception as e:
                logger.warning(f"[V2 RT] Failed to mark completed: {e}")

            logger.info(f"[V2 RT] Completed: {result}")
            return result

    except SoftTimeLimitExceeded:
        logger.error("[V2] Task hit soft time limit (110 min) — saving partial results")
        try:
            celery_task_id = current_task.request.id
            _run_async_v2(_mark_failed_v2(
                celery_task_id,
                "Task exceeded time limit (110 min). Partial results may have been saved.",
            ))
        except Exception:
            pass
        current_task.update_state(
            state='FAILURE',
            meta={
                'error': 'Task exceeded time limit',
                'status': 'Task timed out — partial results may have been saved',
            },
        )
        raise

    except Exception as e:
        error_tb = traceback.format_exc()
        logger.error(f"[V2] Task failed: {e}\n{error_tb}")

        try:
            celery_task_id = current_task.request.id
            _run_async_v2(_mark_failed_v2(celery_task_id, str(e)))
        except Exception:
            pass

        current_task.update_state(
            state='FAILURE',
            meta={'error': str(e), 'traceback': error_tb, 'status': 'Task failed'},
        )
        raise Exception(f"Classification task failed: {e}")


# --------------- Step 7: Poll task ---------------

@celery_app.task(bind=True, name="poll_batch_classification_v2")
def poll_batch_classification_v2(
    self,
    celery_task_id: str,
    batch_job_names_json: str,
):
    """Memory-safe batch poll task.

    Instead of loading a full DataFrame from Redis, re-reads the S3
    file one batch at a time and merges classification results per batch.
    """
    logger.info(f"[V2 POLL] Checking batch jobs for task: {celery_task_id}")

    try:
        batch_job_names = json.loads(batch_job_names_json)
        batch_service = GeminiBatchService()

        # --- Cancellation check ---
        if _is_classification_cancelled(celery_task_id):
            logger.info(f"[V2 POLL] Cancelled by user, stopping polling")
            try:
                batch_service.cancel_all_batch_jobs(batch_job_names)
            except Exception as cancel_err:
                logger.warning(f"[V2 POLL] Cancel batch jobs error: {cancel_err}")
            try:
                _run_async_v2(_mark_job_cancelled_v2(
                    celery_task_id,
                    "Cancelled by user during batch polling.",
                ))
            except Exception:
                pass
            _cleanup_context_v2(celery_task_id)
            return {"status": "CANCELLED", "message": "Cancelled by user during batch polling"}

        # --- Load lightweight context from Redis ---
        ctx = _load_context_v2(celery_task_id)
        if ctx is None:
            error_msg = (
                "Batch context missing from Redis (expired or evicted). "
                "Cannot continue polling."
            )
            logger.error(f"[V2 POLL] {error_msg}")
            _run_async_v2(_mark_failed_v2(celery_task_id, error_msg))
            return {"status": "failed", "error": error_msg}

        # --- Timeout guard ---
        from datetime import datetime as _dt

        submitted_at_str = ctx.get("batch_submitted_at")
        if submitted_at_str:
            submitted_at = _dt.fromisoformat(submitted_at_str)
            elapsed_hours = (_dt.utcnow() - submitted_at).total_seconds() / 3600

            logger.info(
                f"[V2 POLL] Elapsed: {elapsed_hours:.1f}h "
                f"(max {config.GEMINI_BATCH_MAX_POLL_HOURS}h)"
            )

            if elapsed_hours > config.GEMINI_BATCH_MAX_POLL_HOURS:
                timeout_msg = (
                    f"Batch polling timed out after {elapsed_hours:.1f} hours "
                    f"(limit: {config.GEMINI_BATCH_MAX_POLL_HOURS}h). "
                    f"Cancelling Gemini batch jobs."
                )
                logger.error(f"[V2 POLL] {timeout_msg}")

                try:
                    batch_service.cancel_all_batch_jobs(batch_job_names)
                except Exception as cancel_err:
                    logger.warning(f"[V2 POLL] Cancel error: {cancel_err}")

                _run_async_v2(_mark_failed_v2(celery_task_id, timeout_msg))
                _cleanup_context_v2(celery_task_id)
                return {
                    "status": "timeout",
                    "elapsed_hours": round(elapsed_hours, 1),
                    "error": timeout_msg,
                }

        # --- Check batch job statuses ---
        status_result = batch_service.check_all_batch_statuses(batch_job_names)
        logger.info(f"[V2 POLL] Statuses: {status_result['statuses']}")

        if not status_result["all_complete"]:
            # Count progress
            completed_count = sum(
                1
                for type_statuses in status_result["statuses"].values()
                for s in (type_statuses if isinstance(type_statuses, list) else [type_statuses])
                if s == "JOB_STATE_SUCCEEDED"
            )
            total_jobs = sum(
                len(v) if isinstance(v, list) else 1
                for v in status_result["statuses"].values()
            )

            try:
                _run_async_v2(_update_progress_v2(
                    celery_task_id,
                    current_batch=completed_count,
                    processed_rows=0,
                    total_rows=total_jobs,
                ))
            except Exception:
                pass

            # Reschedule
            poll_batch_classification_v2.apply_async(
                args=[celery_task_id, batch_job_names_json],
                countdown=config.GEMINI_BATCH_POLL_INTERVAL,
            )
            return {"status": "polling", "statuses": status_result["statuses"]}

        # --- All complete ---
        if not status_result["all_succeeded"]:
            failed = {}
            for t, type_statuses in status_result["statuses"].items():
                states = type_statuses if isinstance(type_statuses, list) else [type_statuses]
                non_succeeded = [s for s in states if s != "JOB_STATE_SUCCEEDED"]
                if non_succeeded:
                    failed[t] = non_succeeded
            error_msg = f"Batch jobs failed: {failed}"
            logger.error(f"[V2 POLL] {error_msg}")
            _run_async_v2(_mark_failed_v2(celery_task_id, error_msg))
            _cleanup_context_v2(celery_task_id)
            return {"status": "failed", "failed_types": failed}

        # === ALL SUCCEEDED — collect results & save per-batch ===
        logger.info("[V2 POLL] All batch jobs succeeded, processing results...")

        # 1. Collect all classification results (this is the main memory cost)
        all_results = batch_service.collect_all_results(batch_job_names)
        logger.info(f"[V2 POLL] Collected results for {len(all_results)} UIDs")

        # 2. Re-iterate S3 batches and merge/save one batch at a time
        s3_file_key = ctx['s3_file_key']
        column_mapping = ctx.get('column_mapping', {})
        batch_size_ctx = ctx.get('batch_size', 250)
        dataset_id = ctx.get('dataset_id')
        dataset_name = ctx.get('dataset_name', '')
        save_to_database = ctx.get('save_to_database', True)
        total_rows = ctx.get('total_rows', 0)
        tenant_slug = ctx.get('tenant_slug', '')

        total_saved = 0
        batch_count = 0

        if save_to_database:
            for standardised, info in _iterate_s3_batches_v2(
                s3_file_key, batch_size_ctx, column_mapping,
            ):
                batch_count += 1

                # Merge classification results for this batch
                merged = _merge_batch_results_v2(standardised, all_results)

                try:
                    saved = _save_batch_to_db_v2(
                        merged,
                        dataset_id=dataset_id,
                        dataset_name=dataset_name,
                        start_row=info.get('start_row', 1),
                        tenant_slug=tenant_slug,
                    )
                    total_saved += len(saved)
                except Exception as db_err:
                    logger.error(
                        f"[V2 POLL] DB save error batch {batch_count}: {db_err}"
                    )
                    logger.error(traceback.format_exc())

                # Free memory
                del standardised, merged

            logger.info(f"[V2 POLL] Saved {total_saved} comments to DB")

        # 3. Validation summary
        validation_summary = None
        if save_to_database and dataset_id:
            try:
                from uuid import UUID

                ds_id = UUID(dataset_id) if isinstance(dataset_id, str) else dataset_id

                async def _get_summary():
                    engine, factory = _create_db_session_v2()
                    try:
                        async with factory() as session:
                            repo = CommentRepository(Comment, session)
                            return await repo.get_validation_summary(ds_id)
                    finally:
                        await engine.dispose()

                validation_summary = _run_async_v2(_get_summary())
            except Exception as e:
                logger.warning(f"[V2 POLL] Validation summary failed: {e}")

        # 4. Mark completed
        result = {
            'status': 'SUCCESS',
            'message': f'Batch classification completed for {total_rows} rows',
            'is_batch_mode': True,
            'total_rows': total_rows,
            'total_rows_classified': len(all_results),
            'total_processed_rows': len(all_results),
            'total_batches_processed': batch_count,
            'total_saved_comments': total_saved,
            'brand_name': ctx.get('brand_name', ''),
            'country': ctx.get('country', ''),
            's3_file_key': s3_file_key,
            'saved_to_database': save_to_database,
            'validation_summary': validation_summary,
            'batch_job_names': batch_job_names,
        }

        try:
            _run_async_v2(_mark_completed_v2(celery_task_id, result))
            logger.info(f"[V2 POLL] Marked completed: {celery_task_id}")
        except Exception as e:
            logger.warning(f"[V2 POLL] Failed to mark completed: {e}")

        # 5. Cleanup Redis context
        _cleanup_context_v2(celery_task_id)

        logger.info(f"[V2 POLL] Done: {result}")
        return result

    except Exception as e:
        error_tb = traceback.format_exc()
        logger.error(f"[V2 POLL] Error: {e}\n{error_tb}")

        try:
            _run_async_v2(_mark_failed_v2(celery_task_id, str(e)))
        except Exception:
            pass

        _cleanup_context_v2(celery_task_id)
        raise
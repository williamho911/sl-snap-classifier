"""
Celery tasks for S3 file classification processing.
"""
import tempfile
import pandas as pd
from typing import Optional, Dict, Any
from celery import current_task
import traceback
import logging
import asyncio

from worker import celery_app
from core.services.s3_client import S3Client
from core.services.gemini_client import GeminiClient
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
    sentiment_prompt: Optional[str] = None,
    category_prompt: Optional[str] = None,
    product_prompt: Optional[str] = None,
    batch_size: int = 100,
    process_all_batches: bool = True,
    save_to_database: bool = True,
    column_mapping: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Celery task to process S3 file classification in background.

    Args:
        s3_file_key: S3 object key (file path in S3 bucket) - used as dataset identifier
        dataset_name: Name for the dataset (provided by cmrs-backend)
        sentiment_prompt: Optional custom sentiment prompt
        category_prompt: Optional custom category classification prompt
        product_prompt: Optional custom product classification prompt
        batch_size: Number of rows to process per batch (default: 100)
        process_all_batches: If False, process only first batch
        save_to_database: If True, save results to comments table after each batch
        column_mapping: Optional dict of column mapping (e.g., {"uid": "ID", "comment_message": "Text"})

    Returns:
        Dict with processing results and statistics
    """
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
        
        # Process file in batches
        for batch_df in s3_client.stream_excel_in_batches(s3_file_key, batch_size):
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
            
            # Create temporary directory for this batch
            with tempfile.TemporaryDirectory() as temp_dir:
                logger.info(f"Running AI classification pipeline for batch {batch_count}...")
                
                # Process batch through AI pipeline
                batch_output_file = gemini_client.run_multi_classification_pipeline(
                    df_to_process=standardized_batch,
                    classifications=classifications_to_run,
                    output_dir=temp_dir,
                    max_workers=min(400, len(standardized_batch) * 4),  # Optimize workers for batch size
                    brand_name=brand_name
                )
                
                # Read batch results
                batch_results = pd.read_csv(batch_output_file)
                all_batch_results.append(batch_results)
                
                total_processed_rows += len(batch_results)
                
                # Save batch results to database if requested
                if save_to_database and len(batch_results) > 0:
                    try:
                        # Create database session properly for Celery worker
                        from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
                        from sqlalchemy.orm import sessionmaker
                        
                        # Create engine and session for this worker
                        engine = create_async_engine(config.database_url, echo=False)
                        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
                        
                        # Calculate start row number (add 1 to convert from 0-based index)
                        batch_start_row = batch_info.get('start_row', 0) + 1

                        async def save_batch_to_db():
                            try:
                                async with async_session() as session:
                                    comment_repository = CommentRepository(Comment, session)
                                    dataset_id = dataset.id if dataset else None
                                    saved_comments = await comment_repository.create_from_dataframe_batch(
                                        batch_results,
                                        dataset_id=dataset_id,
                                        session=session,
                                        start_row_number=batch_start_row
                                    )
                                    return saved_comments
                            finally:
                                # Always dispose engine, even on error
                                await engine.dispose()

                        # Run the async function
                        import asyncio
                        saved_comments = asyncio.run(save_batch_to_db())
                        total_saved_comments += len(saved_comments)
                        logger.info(f"Saved batch {batch_count} to database: {len(saved_comments)} comments")

                        # Dual-write to OpenSearch if enabled
                        if config.OPENSEARCH_ENABLED and saved_comments:
                            try:
                                from core.services.opensearch_service import get_opensearch_service
                                os_service = get_opensearch_service()

                                # Use 'default' tenant or extract from dataset/config
                                # TODO: Get tenant_slug from dataset or request context
                                tenant_slug = "cmrs"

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
        if save_to_database and dataset:
            try:
                from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
                from sqlalchemy.orm import sessionmaker

                engine = create_async_engine(config.database_url, echo=False)
                async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

                async def get_validation_summary():
                    try:
                        async with async_session() as session:
                            comment_repository = CommentRepository(Comment, session)
                            summary = await comment_repository.get_validation_summary(dataset.id)
                            return summary
                    finally:
                        await engine.dispose()

                import asyncio
                validation_summary = asyncio.run(get_validation_summary())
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
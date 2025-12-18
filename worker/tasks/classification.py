"""
Celery tasks for S3 file classification processing.
"""
import tempfile
import pandas as pd
from typing import Optional, Dict, Any
from celery import current_task
import traceback
import logging

from worker import celery_app
from core.services.s3_client import S3Client
from core.services.gemini_client import GeminiClient
from core.config import config
from app.repositories.comment import CommentRepository
from core.database import get_session
from app.models.comment import Comment

logger = logging.getLogger(__name__)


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
    
    # Only keep the columns we need - exactly as in notebook
    required_base_columns = ['Query Id', 'Date', 'Author', 'Title', 'Sentiment', 'Full Text']
    missing_columns = [col for col in required_base_columns if col not in df_filtered.columns]
    
    if missing_columns:
        # Try alternative column names
        column_alternatives = {
            'Query Id': ['ID', 'id', 'query_id', 'comment_id'],
            'Date': ['date', 'timestamp', 'created_date'],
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
                df_filtered['Date'] = pd.Timestamp.now()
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

    # Keep only required columns - exactly as in notebook
    df_filtered = df_filtered[['Query Id', 'Date', 'Author', 'Title', 'Sentiment', 'Full Text']]
    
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
    df_filtered['country'] = country
    df_filtered['brand_name'] = brand_name
    
    # Add a unique ID column if it doesn't already exist - exactly as in notebook
    if 'uid' not in df_filtered.columns:
        df_filtered.insert(0, 'uid', range(1, len(df_filtered) + 1))
    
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
    sentiment_prompt: Optional[str] = None,
    batch_size: int = 100,
    process_all_batches: bool = True,
    save_to_database: bool = True
) -> Dict[str, Any]:
    """
    Celery task to process S3 file classification in background.
    
    Args:
        s3_file_key: S3 object key (file path in S3 bucket)
        sentiment_prompt: Optional custom sentiment prompt
        batch_size: Number of rows to process per batch (default: 100)
        process_all_batches: If False, process only first batch
        save_to_database: If True, save results to comments table after each batch
        
    Returns:
        Dict with processing results and statistics
    """
    try:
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
        
        # Process results storage
        all_batch_results = []
        batch_count = 0
        total_processed_rows = 0
        total_saved_comments = 0
        
        current_task.update_state(
            state='PROGRESS',
            meta={'current': 0, 'total': 0, 'status': 'Starting batch processing...'}
        )
        
        # Process file in batches
        for batch_df in s3_client.stream_excel_in_batches(s3_file_key, batch_size):
            batch_count += 1
            batch_info = batch_df.attrs.get('batch_info', {})
            
            # Extract brand_name and country from the first batch
            if batch_count == 1:
                # Look for brand_name and country columns in the data
                extracted_brand = None
                extracted_country = None
                
                # Check for brand_name column variations
                brand_columns = ['brand_name', 'Brand', 'brand', 'Brand Name', 'BRAND']
                for col in brand_columns:
                    if col in batch_df.columns:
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
                classifications_to_run = gemini_client.get_classification_prompts(brand_name, sentiment_prompt)
                logger.info(f"Final Brand: {brand_name}, Final Country: {country}")
            
            # Update progress
            current_task.update_state(
                state='PROGRESS',
                meta={
                    'current': batch_count,
                    'total': 'unknown',
                    'status': f'Processing batch {batch_count}: {len(batch_df)} rows',
                    'batch_start_row': batch_info.get('start_row', 'N/A'),
                    'batch_end_row': batch_info.get('end_row', 'N/A')
                }
            )
            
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
                        engine = create_async_engine(str(config.POSTGRES_URL), echo=False)
                        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
                        
                        async def save_batch_to_db():
                            async with async_session() as session:
                                comment_repository = CommentRepository(Comment, session)
                                saved_comments = await comment_repository.create_from_dataframe_batch(batch_results, session)
                                await engine.dispose()  # Properly dispose of the engine
                                return saved_comments
                        
                        # Run the async function
                        import asyncio
                        saved_comments = asyncio.run(save_batch_to_db())
                        total_saved_comments += len(saved_comments)
                        logger.info(f"Saved batch {batch_count} to database: {len(saved_comments)} comments")
                        
                    except Exception as db_error:
                        logger.error(f"Database save error for batch {batch_count}: {str(db_error)}")
                        # Continue processing even if database save fails
                
                # Update progress with batch completion
                current_task.update_state(
                    state='PROGRESS',
                    meta={
                        'current': batch_count,
                        'total': 'unknown',
                        'status': f'Completed batch {batch_count}: {len(batch_results)} rows processed',
                        'total_processed_rows': total_processed_rows,
                        'total_saved_comments': total_saved_comments
                    }
                )
                
                # If only processing first batch, break
                if not process_all_batches:
                    logger.info(f"Processing only first batch as requested")
                    break
        
        # Combine all batch results
        if all_batch_results:
            final_results = pd.concat(all_batch_results, ignore_index=True)
        else:
            raise Exception("No data was processed from S3 file")
        
        # Final success state
        result = {
            'status': 'SUCCESS',
            'message': f'Successfully processed {batch_count} batches',
            'total_batches_processed': batch_count,
            'total_rows_classified': len(final_results),
            'total_saved_comments': total_saved_comments,
            'brand_name': brand_name,
            'country': country,
            'final_result_columns': final_results.columns.tolist(),
            's3_file_key': s3_file_key,
            'batch_size': batch_size,
            'processed_all_batches': process_all_batches,
            'saved_to_database': save_to_database
        }
        
        logger.info(f"S3 Classification Task Completed: {result}")
        return result
        
    except Exception as e:
        # Log full traceback for debugging
        error_traceback = traceback.format_exc()
        logger.error(f"S3 classification task failed: {str(e)}\n{error_traceback}")
        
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
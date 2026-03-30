import asyncio
import logging
import time
import os
import tempfile
from typing import List, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import APIRouter, HTTPException, UploadFile, File, Depends, Form
from fastapi.responses import StreamingResponse
import pandas as pd
from io import BytesIO, StringIO

from core.services.gemini_client import GeminiClient
from core.services.s3_client import S3Client
from core.fastapi.dependencies.s3_client import get_s3_client
from core.factory.factory import Factory
from core.database import get_session
from app.repositories.comment import CommentRepository
from app.repositories.dataset import DatasetRepository
from app.models.comment import Comment
from app.models.dataset import Dataset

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
            'Query Id': ['ID', 'id', 'query_id', 'comment_id', 'uid'],
            'Date': ['date', 'timestamp', 'created_date', 'comment_date'],
            'Author': ['author', 'username', 'user', 'commenter_name'],
            'Title': ['title', 'post_title', 'original_post_title'],
            'Sentiment': ['sentiment', 'original_sentiment'],
            'Full Text': ['full_text', 'text', 'content', 'message', 'comment_message']
        }

        # Map alternative column names
        for missing_col in missing_columns[:]:  # Use slice to avoid modifying list during iteration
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

    # Add a unique ID column if it doesn't already exist
    # Format UIDs as UID00001, UID00002, etc. for consistency with AI output
    if 'uid' not in df_filtered.columns:
        df_filtered.insert(0, 'uid', [f"UID{i:05d}" for i in range(1, len(df_filtered) + 1)])

    # Ensure column names are correctly referenced - exactly as in notebook
    required_columns = ['uid', 'original_post_title', 'original_sentiment',
                       'comment_message', 'commenter_name',
                       'comment_date', 'comment_id', 'country', 'brand_name']
    df_filtered = df_filtered[[col for col in required_columns if col in df_filtered.columns]]

    return df_filtered

classification_router = APIRouter()


def get_gemini_client() -> GeminiClient:
    """Dependency to get Gemini client instance."""
    return GeminiClient()


@classification_router.post("/upload-document")
async def classify_uploaded_file(
    file: UploadFile = File(...),
    brand_name: str = Form("BRAND"),
    country: str = Form("HK"),
    sentiment_prompt: str = Form(...),
    category_prompt: str = Form(...),
    product_prompt: str = Form(...),
    gemini_client: GeminiClient = Depends(get_gemini_client)
):
    """
    Upload an Excel file and classify using user-defined classifier templates.
    """
    try:
        if not file.filename.endswith(('.xlsx', '.xls')):
            raise HTTPException(status_code=400, detail="Only Excel files are supported")

        # Read Excel file exactly as in notebook
        contents = await file.read()
        df_filtered = pd.read_excel(BytesIO(contents), engine="openpyxl")

        logger.info(f"Loaded Excel file with {len(df_filtered)} rows")
        logger.info(f"All Columns: {df_filtered.columns.tolist()}")

        # Standardize DataFrame using extracted function
        df_filtered = standardize_excel_dataframe(df_filtered, brand_name, country)

        logger.info(f"Filtered Columns: {df_filtered.columns.tolist()}")

        # Get classification prompts from user-defined templates
        classifications_to_run = gemini_client.get_classification_prompts(
            brand_name, sentiment_prompt, category_prompt, product_prompt
        )

        # Create temporary output directory
        with tempfile.TemporaryDirectory() as temp_dir:
            # Run the pipeline exactly as in notebook
            output_filename = gemini_client.run_multi_classification_pipeline(
                df_to_process=df_filtered,
                classifications=classifications_to_run,
                output_dir=temp_dir,
                max_workers=50,
                brand_name=brand_name
            )

            # Read the result file
            result_df = pd.read_csv(output_filename)

            # Log sample results for verification
            print(f"\n🎯 CLASSIFICATION RESULTS SUMMARY:")
            print(f"📊 Total rows processed: {len(result_df)}")
            print(f"📋 Columns in result: {result_df.columns.tolist()}")

            # Show first 3 rows of results
            if len(result_df) > 0:
                print(f"\n📝 SAMPLE RESULTS (first 10 rows):")
                for idx, row in result_df.head(10).iterrows():
                    print(f"\n--- Row {idx + 1} ---")
                    print(f"💬 Original text: {str(row.get('comment_message', 'N/A'))[:100]}...")
                    print(f"📂 Category: {row.get('category_classification', 'N/A')}")
                    print(f"😊 Sentiment: {row.get('sentiment_classification', 'N/A')}")
                    print(f"🏛️ Product: {row.get('product_classification', 'N/A')}")
                    print(f"📄 Chunk: {str(row.get('chunk', 'N/A'))[:100]}...")
            print(f"\n✅ Results logged successfully!\n")

            # Convert to Excel bytes for download
            output = BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                result_df.to_excel(writer, index=False, sheet_name='Classification Results')

            output.seek(0)

            # Return as downloadable file
            filename = f"classified_{file.filename}"
            headers = {
                'Content-Disposition': f'attachment; filename="{filename}"'
            }

            return StreamingResponse(
                BytesIO(output.getvalue()),
                media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                headers=headers
            )

    except Exception as e:
        logger.error(f"Error processing Excel file: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@classification_router.get("/health")
async def health_check(gemini_client: GeminiClient = Depends(get_gemini_client)):
    """Comprehensive health check for the classification service."""
    import time
    from datetime import datetime

    health_status = {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "classification",
        "version": "1.0.0",
        "checks": {}
    }

    overall_healthy = True

    # 1. Gemini AI Health Check
    try:
        health_status["checks"]["gemini"] = {
            "status": "healthy",
            "model": gemini_client.MODEL_NAME,
            "quotas": gemini_client.MODEL_QUOTAS_BY_TIER
        }
    except Exception as e:
        overall_healthy = False
        health_status["checks"]["gemini"] = {
            "status": "unhealthy",
            "error": str(e),
            "error_type": type(e).__name__
        }

    # 2. Redis Health Check
    try:
        import redis.asyncio as aioredis
        from core.config import config

        start_time = time.time()
        redis_client = aioredis.from_url(
            config.redis_url,
            socket_connect_timeout=3,
            socket_timeout=3
        )

        await redis_client.ping()
        redis_time = round((time.time() - start_time) * 1000, 2)
        await redis_client.close()

        health_status["checks"]["redis"] = {
            "status": "healthy",
            "response_time_ms": redis_time,
            "host": config.REDIS_HOST,
            "port": config.REDIS_PORT,
            "db": config.REDIS_DB
        }

    except Exception as e:
        overall_healthy = False
        health_status["checks"]["redis"] = {
            "status": "unhealthy",
            "error": str(e),
            "error_type": type(e).__name__
        }

    # 3. Database Health Check
    try:
        from core.database.session import engines
        from sqlalchemy import text

        start_time = time.time()
        async with engines["reader"].connect() as conn:
            await conn.execute(text("SELECT 1"))
            db_time = round((time.time() - start_time) * 1000, 2)

            health_status["checks"]["database"] = {
                "status": "healthy",
                "response_time_ms": db_time,
                "host": config.DB_HOST,
                "database": config.DB_DATABASE
            }

    except Exception as e:
        overall_healthy = False
        health_status["checks"]["database"] = {
            "status": "unhealthy",
            "error": str(e),
            "error_type": type(e).__name__
        }

    # 4. OpenSearch Health Check
    try:
        from core.services.opensearch_service import get_opensearch_service

        if config.OPENSEARCH_ENABLED:
            start_time = time.time()
            opensearch_service = get_opensearch_service()
            os_health = opensearch_service.health_check()
            os_time = round((time.time() - start_time) * 1000, 2)

            if os_health.get("status") == "error":
                overall_healthy = False
                health_status["checks"]["opensearch"] = {
                    "status": "unhealthy",
                    "error": os_health.get("error"),
                    "response_time_ms": os_time,
                    "node": config.OPENSEARCH_NODE or f"{config.OPENSEARCH_HOST}:{config.OPENSEARCH_PORT}"
                }
            else:
                health_status["checks"]["opensearch"] = {
                    "status": "healthy",
                    "cluster_status": os_health.get("status"),
                    "cluster_name": os_health.get("cluster_name"),
                    "number_of_nodes": os_health.get("number_of_nodes"),
                    "response_time_ms": os_time,
                    "node": config.OPENSEARCH_NODE or f"{config.OPENSEARCH_HOST}:{config.OPENSEARCH_PORT}"
                }
        else:
            health_status["checks"]["opensearch"] = {
                "status": "disabled",
                "message": "OpenSearch is disabled via OPENSEARCH_ENABLED=false"
            }
    except Exception as e:
        overall_healthy = False
        health_status["checks"]["opensearch"] = {
            "status": "unhealthy",
            "error": str(e),
            "error_type": type(e).__name__,
            "node": config.OPENSEARCH_NODE or f"{config.OPENSEARCH_HOST}:{config.OPENSEARCH_PORT}"
        }

    # Set overall status
    health_status["status"] = "healthy" if overall_healthy else "unhealthy"
    health_status["overall_healthy"] = overall_healthy

    if not overall_healthy:
        logger.error(f"Health check failed: {health_status}")

    return health_status

@classification_router.post("/queue-s3-classification")
async def queue_s3_classification(
    s3_file_key: str = Form(...),
    dataset_name: str = Form(None),
    sentiment_prompt: str = Form(...),
    category_prompt: str = Form(...),
    product_prompt: str = Form(...),
    batch_size: int = Form(250),
    process_all_batches: bool = Form(True),
    save_to_database: bool = Form(True),
    column_mapping: str = Form(None),
    tenant_slug: str = Form(...),
    model_name: str = Form(None),
    sentiment_options: str = Form(None),
    category_options: str = Form(None),
    product_options: str = Form(None),
):
    """
    Queue S3 file for background classification processing.
    Returns immediately with job ID for tracking.

    Args:
        s3_file_key: S3 object key (file path in S3 bucket) - used as dataset identifier
        dataset_name: Name for the dataset (provided by cmrs-backend)
        sentiment_prompt: Sentiment classification prompt from the classifier template
        category_prompt: Category classification prompt from the classifier template
        product_prompt: Product classification prompt from the classifier template
        batch_size: Number of rows to process per batch (default: 100)
        process_all_batches: If False, process only first batch
        save_to_database: If True, save results to comments table after each batch
        column_mapping: Optional JSON string of column mapping (e.g., {"uid": "ID", "comment_message": "Text"})

    Returns:
        Dict with job_id and initial status
    """
    try:
        from worker.tasks.classification import classify_s3_file_task_v2
        import json

        # Validate S3 file exists before queuing
        s3_client = get_s3_client()
        if not s3_client.file_exists(s3_file_key):
            raise HTTPException(status_code=404, detail=f"File not found in S3: {s3_file_key}")

        # Parse column_mapping JSON string if provided
        parsed_column_mapping = None
        if column_mapping:
            try:
                parsed_column_mapping = json.loads(column_mapping)
            except json.JSONDecodeError as e:
                raise HTTPException(status_code=400, detail=f"Invalid column_mapping JSON: {str(e)}")

        # Validate model_name if provided
        ALLOWED_MODELS = {
            "gemini/gemini-2.5-flash",
            "gemini/gemini-2.5-flash-lite",
            "gemini/gemini-3-flash-preview",
        }
        if model_name and model_name not in ALLOWED_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model_name: {model_name}. Allowed: {', '.join(sorted(ALLOWED_MODELS))}",
            )

        # Build filter_options from template config names if provided
        filter_options = None
        if sentiment_options or category_options or product_options:
            filter_options = {}
            if sentiment_options:
                try:
                    filter_options['sentiments'] = json.loads(sentiment_options)
                except json.JSONDecodeError:
                    pass
            if category_options:
                try:
                    filter_options['categories'] = json.loads(category_options)
                except json.JSONDecodeError:
                    pass
            if product_options:
                try:
                    filter_options['products'] = json.loads(product_options)
                except json.JSONDecodeError:
                    pass

        # Queue the task (use apply_async so all kwargs are forwarded)
        task_kwargs = dict(
            s3_file_key=s3_file_key,
            dataset_name=dataset_name,
            sentiment_prompt=sentiment_prompt,
            category_prompt=category_prompt,
            product_prompt=product_prompt,
            batch_size=batch_size,
            save_to_database=save_to_database,
            column_mapping=parsed_column_mapping,
            tenant_slug=tenant_slug,
        )
        if model_name:
            task_kwargs['model_name'] = model_name
        if filter_options:
            task_kwargs['filter_options'] = filter_options

        task = classify_s3_file_task_v2.apply_async(kwargs=task_kwargs)

        logger.info(f"Queued S3 classification task: {task.id} for file: {s3_file_key}")

        return {
            "job_id": task.id,
            "status": "PENDING",
            "message": "Classification job queued successfully",
            "s3_file_key": s3_file_key,
            "batch_size": batch_size,
            "save_to_database": save_to_database,
            "process_all_batches": process_all_batches
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error queuing S3 classification: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to queue classification job: {str(e)}")


@classification_router.get("/job-status/{job_id}")
async def get_job_status(job_id: str):
    """
    Get the current status of a classification job.
    First checks the database, falls back to Redis (Celery) if not found.

    Args:
        job_id: Celery task ID

    Returns:
        Dict with job status and progress information
    """
    try:
        from app.repositories.classification_job import ClassificationJobRepository
        from app.models.classification_job import ClassificationJob

        # First, try to get job status from database
        async for session in get_session():
            job_repo = ClassificationJobRepository(ClassificationJob, session)
            db_job = await job_repo.find_by_celery_task_id(job_id)

            if db_job:
                # Found in database - return persisted status
                # Check if pipeline job is paused (Redis flag)
                effective_status = db_job.status
                if db_job.status in ('STARTED', 'PROGRESS') and db_job.batch_manifest:
                    try:
                        from worker.tasks.classification_pipeline import _is_pipeline_paused
                        if _is_pipeline_paused(job_id):
                            effective_status = 'paused'
                    except Exception:
                        pass

                response = {
                    "job_id": job_id,
                    "status": effective_status,
                    "is_batch_mode": db_job.is_batch_mode,
                    "source": "database",
                    "timestamp": pd.Timestamp.now().isoformat()
                }

                if effective_status == 'paused':
                    response.update({
                        "message": "Classification paused",
                        "progress": db_job.progress_percentage,
                        "progress_details": {
                            "total_rows": db_job.total_rows,
                            "processed_rows": db_job.processed_rows,
                            "remaining_rows": max(0, (db_job.total_rows or 0) - (db_job.processed_rows or 0)),
                            "progress_percentage": db_job.progress_percentage,
                            "current_batch": db_job.current_batch
                        },
                    })
                elif db_job.status in ['PENDING']:
                    response.update({
                        "message": "Job is waiting to be processed",
                        "progress": 0
                    })
                elif db_job.status in ['STARTED', 'PROGRESS']:
                    response.update({
                        "message": f"Processing... {db_job.progress_percentage}% complete",
                        "progress": db_job.progress_percentage,
                        "progress_details": {
                            "total_rows": db_job.total_rows,
                            "processed_rows": db_job.processed_rows,
                            "remaining_rows": max(0, (db_job.total_rows or 0) - (db_job.processed_rows or 0)),
                            "progress_percentage": db_job.progress_percentage,
                            "current_batch": db_job.current_batch
                        },
                        "statistics": {
                            "total_saved_comments": db_job.total_saved_comments,
                            "total_batches_processed": db_job.current_batch
                        }
                    })
                elif db_job.status == 'SUCCESS':
                    response.update({
                        "message": "Job completed successfully",
                        "progress": 100,
                        "progress_details": {
                            "total_rows": db_job.total_rows,
                            "processed_rows": db_job.processed_rows,
                            "remaining_rows": 0,
                            "progress_percentage": 100
                        },
                        "statistics": {
                            "total_saved_comments": db_job.total_saved_comments,
                            "total_batches_processed": db_job.total_batches,
                            "processing_time_seconds": db_job.processing_time_seconds,
                            "brand_name": db_job.brand_name,
                            "country": db_job.country
                        }
                    })
                elif db_job.status == 'FAILURE':
                    response.update({
                        "message": "Job failed",
                        "error": db_job.error_message,
                        "progress": -1
                    })
                elif db_job.status == 'REVOKED':
                    response.update({
                        "message": "Job cancelled by user",
                        "error": db_job.error_message,
                        "progress": -1,
                        "progress_details": {
                            "total_rows": db_job.total_rows,
                            "processed_rows": db_job.processed_rows,
                            "progress_percentage": db_job.progress_percentage,
                        },
                        "statistics": {
                            "total_saved_comments": db_job.total_saved_comments,
                            "total_batches_processed": db_job.current_batch,
                        }
                    })
                else:
                    response.update({
                        "message": f"Job status: {db_job.status}"
                    })

                return response
            break

        # Not found in database - fall back to Redis (Celery)
        from worker.tasks.classification import classify_s3_file_task_v2
        from celery.result import AsyncResult

        task_result = AsyncResult(job_id, app=classify_s3_file_task_v2.app)

        response = {
            "job_id": job_id,
            "status": task_result.status,
            "source": "redis",
            "timestamp": pd.Timestamp.now().isoformat()
        }

        if task_result.status == 'PENDING':
            response.update({
                "message": "Job is waiting to be processed",
                "progress": 0
            })
        elif task_result.status == 'PROGRESS':
            info = task_result.info
            total_rows = info.get('total_rows', 0)
            processed_rows = info.get('total_processed_rows', 0)
            remaining_rows = info.get('remaining_rows', 0)
            progress_percentage = info.get('progress_percentage', 0)

            response.update({
                "message": info.get('status', 'Processing...'),
                "progress_details": {
                    "total_rows": total_rows,
                    "processed_rows": processed_rows,
                    "remaining_rows": remaining_rows,
                    "progress_percentage": progress_percentage,
                    "current_batch": info.get('current', 0),
                    "current_batch_size": info.get('current_batch_size', 0),
                    "batch_start_row": info.get('batch_start_row', 'N/A'),
                    "batch_end_row": info.get('batch_end_row', 'N/A')
                },
                "statistics": {
                    "total_saved_comments": info.get('total_saved_comments', 0),
                    "total_batches_processed": info.get('current', 0)
                },
                "progress": progress_percentage
            })
        elif task_result.status == 'SUCCESS':
            result_data = task_result.result or {}

            response.update({
                "message": "Job completed successfully",
                "progress": 100,
                "progress_details": {
                    "total_rows": result_data.get('total_rows', 0),
                    "processed_rows": result_data.get('total_processed_rows', 0),
                    "remaining_rows": 0,
                    "progress_percentage": 100
                },
                "statistics": {
                    "total_saved_comments": result_data.get('total_saved_comments', 0),
                    "total_batches_processed": result_data.get('batches_processed', 0),
                    "processing_time": result_data.get('processing_time', 'N/A'),
                    "brand_name": result_data.get('brand_name', 'N/A'),
                    "country": result_data.get('country', 'N/A')
                },
                "result": result_data
            })
        elif task_result.status == 'FAILURE':
            response.update({
                "message": "Job failed",
                "error": str(task_result.info),
                "progress": -1
            })
        else:
            response.update({
                "message": f"Job status: {task_result.status}",
                "info": task_result.info
            })

        return response

    except Exception as e:
        logger.error(f"Error getting job status: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get job status: {str(e)}")


@classification_router.get("/job-results/{job_id}")
async def get_job_results(job_id: str):
    """
    Get the results of a completed classification job.
    First checks the database, falls back to Redis (Celery) if not found.

    Args:
        job_id: Celery task ID

    Returns:
        Dict with detailed job results and statistics
    """
    try:
        from app.repositories.classification_job import ClassificationJobRepository
        from app.models.classification_job import ClassificationJob

        # First, try to get job from database
        async for session in get_session():
            job_repo = ClassificationJobRepository(ClassificationJob, session)
            db_job = await job_repo.find_by_celery_task_id(job_id)

            if db_job:
                # Found in database - return persisted results
                logger.info(f"Found job {job_id} in database with status: {db_job.status}")

                if db_job.status not in ['SUCCESS', 'FAILURE']:
                    # Job still running - return current progress
                    return {
                        "job_id": job_id,
                        "status": db_job.status,
                        "is_batch_mode": db_job.is_batch_mode,
                        "source": "database",
                        "progress_percentage": db_job.progress_percentage,
                        "processed_rows": db_job.processed_rows,
                        "total_rows": db_job.total_rows,
                        "message": f"Job is still {db_job.status.lower()}"
                    }

                if db_job.status == 'FAILURE':
                    raise HTTPException(
                        status_code=400,
                        detail=f"Job failed: {db_job.error_message}"
                    )

                # Job completed successfully - return full results
                response = {
                    "job_id": job_id,
                    "status": db_job.status,
                    "is_batch_mode": db_job.is_batch_mode,
                    "source": "database",
                    "completion_timestamp": db_job.completed_at.isoformat() if db_job.completed_at else None,
                    "started_at": db_job.started_at.isoformat() if db_job.started_at else None,
                    "processing_time_seconds": db_job.processing_time_seconds,
                    "results": db_job.results or {
                        "total_rows": db_job.total_rows,
                        "total_processed_rows": db_job.processed_rows,
                        "total_saved_comments": db_job.total_saved_comments,
                        "total_batches_processed": db_job.total_batches,
                        "brand_name": db_job.brand_name,
                        "country": db_job.country,
                        "validation_summary": db_job.validation_summary
                    }
                }

                # Add validation summary if available
                if db_job.validation_summary:
                    response['results']['validation_summary'] = db_job.validation_summary

                # Add token usage if available
                if db_job.token_usage:
                    response['results']['token_usage'] = db_job.token_usage

                return response
            break

        # Not found in database - fall back to Redis (Celery)
        logger.info(f"Job {job_id} not found in database, checking Redis")
        from worker.tasks.classification import classify_s3_file_task_v2
        from celery.result import AsyncResult

        task_result = AsyncResult(job_id, app=classify_s3_file_task_v2.app)

        if task_result.status != 'SUCCESS':
            raise HTTPException(
                status_code=400,
                detail=f"Job is not completed successfully. Status: {task_result.status}"
            )

        result_data = task_result.result

        # Add additional metadata
        response = {
            "job_id": job_id,
            "status": task_result.status,
            "source": "redis",
            "completion_timestamp": pd.Timestamp.now().isoformat(),
            "results": result_data
        }

        # If data was saved to database, get some statistics
        if result_data.get('saved_to_database') and result_data.get('total_saved_comments', 0) > 0:
            try:
                brand_name = result_data.get('brand_name', 'BRAND')

                async for session in get_session():
                    comment_repository = CommentRepository(Comment, session)
                    db_stats = await comment_repository.get_classification_stats(brand_name)
                    response['database_stats'] = db_stats
                    break

            except Exception as db_error:
                logger.warning(f"Could not fetch database stats: {str(db_error)}")
                response['database_stats'] = {"error": "Could not fetch stats"}

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job results: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get job results: {str(e)}")


@classification_router.delete("/job/{job_id}")
async def cancel_job(job_id: str):
    """
    Cancel a running or pending classification job.

    Sets a Redis cancellation flag so the task can exit gracefully
    between batches, then updates the DB status to REVOKED.

    Args:
        job_id: Celery task ID

    Returns:
        Dict with cancellation status
    """
    try:
        from worker.tasks.classification import classify_s3_file_task_v2
        from celery.result import AsyncResult

        # Get task result
        task_result = AsyncResult(job_id, app=classify_s3_file_task_v2.app)

        if task_result.status in ['SUCCESS', 'FAILURE', 'REVOKED']:
            return {
                "job_id": job_id,
                "message": f"Job already completed with status: {task_result.status}",
                "cancelled": False
            }

        # 1. Set Redis cancellation flag (task checks this between batches)
        try:
            import redis as redis_lib
            from core.config import config

            ssl_config = {}
            if config.redis_tls_enabled:
                ssl_config = {
                    'ssl_cert_reqs': None,
                    'ssl_check_hostname': False,
                    'ssl_ca_certs': None,
                }
            r = redis_lib.from_url(
                config.redis_url,
                socket_connect_timeout=5,
                socket_timeout=5,
                **ssl_config,
            )
            r.set(f"cancelled:classification:{job_id}", "true", ex=86400)  # 24h — outlives any task
            logger.info(f"Set cancellation flag for classification job: {job_id}")
        except Exception as redis_err:
            logger.warning(f"Failed to set Redis cancellation flag: {redis_err}")

        # 2. Update DB status to REVOKED
        try:
            from app.repositories.classification_job import ClassificationJobRepository
            from app.models.classification_job import ClassificationJob

            async for session in get_session():
                job_repo = ClassificationJobRepository(ClassificationJob, session)
                await job_repo.update_status(
                    job_id,
                    status="REVOKED",
                    error_message="Cancellation requested by user",
                )
                break
        except Exception as db_err:
            logger.warning(f"Failed to update job DB status on cancel: {db_err}")

        # Note: we do NOT call task_result.revoke() — the Redis flag is
        # sufficient and avoids corrupting the Celery result backend state.

        return {
            "job_id": job_id,
            "message": "Job cancellation requested",
            "cancelled": True,
            "timestamp": pd.Timestamp.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error cancelling job: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to cancel job: {str(e)}")


@classification_router.get("/jobs")
async def list_active_jobs():
    """
    List all active classification jobs.

    Returns:
        Dict with list of active jobs and their statuses
    """
    try:
        from worker import celery_app

        # Get active tasks
        inspect = celery_app.control.inspect()
        active_tasks = inspect.active()

        if not active_tasks:
            return {
                "message": "No active jobs found",
                "active_jobs": [],
                "total_active": 0
            }

        # Process active tasks
        jobs = []
        total_active = 0

        for worker, tasks in active_tasks.items():
            for task in tasks:
                if task['name'] in ('classify_s3_file', 'classify_s3_file_v2'):
                    jobs.append({
                        "job_id": task['id'],
                        "worker": worker,
                        "name": task['name'],
                        "args": task.get('args', []),
                        "kwargs": task.get('kwargs', {}),
                        "time_start": task.get('time_start')
                    })
                    total_active += 1

        return {
            "message": f"Found {total_active} active classification jobs",
            "active_jobs": jobs,
            "total_active": total_active,
            "timestamp": pd.Timestamp.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Error listing active jobs: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list jobs: {str(e)}")


@classification_router.get("/invalid-records/{dataset_name}")
async def get_invalid_records(
    dataset_name: str,
    limit: int = 100,
    offset: int = 0,
    db: AsyncSession = Depends(get_session)
):
    """
    Get invalid records for a dataset by name.

    Args:
        dataset_name: Name of the dataset
        limit: Maximum number of records to return (default: 100)
        offset: Number of records to skip (default: 0)

    Returns:
        Dict with invalid records and pagination info
    """
    try:
        from app.repositories.dataset import DatasetRepository
        from app.models.dataset import Dataset
        from app.repositories.comment import CommentRepository
        from app.models.comment import Comment

        # First find the dataset by name
        dataset_repo = DatasetRepository(Dataset, db)
        dataset = await dataset_repo.find_by_name(dataset_name)

        if not dataset:
            raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_name}")

        # Get invalid records
        comment_repo = CommentRepository(Comment, db)
        result = await comment_repo.get_invalid_records(
            dataset_id=dataset.id,
            limit=limit,
            offset=offset
        )

        return {
            "success": True,
            "dataset_name": dataset_name,
            "dataset_id": str(dataset.id),
            **result
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting invalid records: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get invalid records: {str(e)}")


@classification_router.get("/export-results/{dataset_name}")
async def export_results(
    dataset_name: str,
    db: AsyncSession = Depends(get_session)
):
    """
    Export classification results as an Excel file for a dataset.

    Selects only the columns needed for export and streams rows in chunks
    to keep memory usage low for large datasets.

    Args:
        dataset_name: Name of the dataset

    Returns:
        StreamingResponse with Excel file download
    """
    try:
        from openpyxl import Workbook
        from sqlalchemy import select as sa_select

        # Find the dataset by name
        dataset_repo = DatasetRepository(Dataset, db)
        dataset = await dataset_repo.find_by_name(dataset_name)

        if not dataset:
            raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_name}")

        # Query only the columns we need — avoids loading full ORM objects
        CHUNK_SIZE = 2000
        export_columns = [
            Comment.uid,
            Comment.comment_message,
            Comment.comment_date,
            Comment.country,
            Comment.brand_name,
            Comment.category_classification,
            Comment.product_classification,
            Comment.sentiment_classification,
            Comment.original_post_title,
            Comment.original_sentiment,
            Comment.commenter_name,
        ]
        query = (
            sa_select(*export_columns)
            .where(Comment.dataset_id == dataset.id, Comment.has_error.is_(False))
            .order_by(Comment.comment_date.asc())
        )

        # Use a helper instance for JSON extraction methods
        comment_repo = CommentRepository(Comment, db)

        # Build Excel incrementally with openpyxl — no DataFrame needed
        wb = Workbook(write_only=True)
        ws = wb.create_sheet(title='Classification Results')

        header = [
            'uid', 'comment_message', 'comment_date', 'country', 'brand_name',
            'category_name', 'product_name', 'main_sentiment',
            'original_post_title', 'original_sentiment', 'commenter_name',
        ]
        ws.append(header)

        # Stream rows in chunks to limit peak memory
        result = await db.stream(query)
        async for chunk in result.partitions(CHUNK_SIZE):
            for row in chunk:
                brand = row.brand_name
                brand_str = ", ".join(brand) if isinstance(brand, list) else (brand or "")
                category_name = comment_repo._extract_category_name(row.category_classification) or ""
                product_names = comment_repo._extract_product_names(row.product_classification)
                product_str = ", ".join(product_names) if product_names else ""
                main_sentiment = comment_repo._extract_main_sentiment(row.sentiment_classification) or ""

                ws.append([
                    row.uid,
                    row.comment_message,
                    row.comment_date.isoformat() if row.comment_date else "",
                    row.country or "",
                    brand_str,
                    category_name,
                    product_str,
                    main_sentiment,
                    row.original_post_title or "",
                    row.original_sentiment or "",
                    row.commenter_name or "",
                ])

        # Save workbook to BytesIO
        output = BytesIO()
        wb.save(output)
        output.seek(0)

        import re
        safe_name = re.sub(r'[^a-zA-Z0-9 _\-\.]', '_', dataset_name).strip() or 'export'
        filename = f"{safe_name}-results.xlsx"
        from urllib.parse import quote
        headers = {
            'Content-Disposition': f"attachment; filename=\"{filename}\"; filename*=UTF-8''{quote(filename)}"
        }

        return StreamingResponse(
            output,
            media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            headers=headers
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error exporting results: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to export results: {str(e)}")

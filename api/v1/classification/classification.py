import asyncio
import logging
import time
import os
import tempfile
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Depends, Form
from fastapi.responses import StreamingResponse
import pandas as pd
from io import BytesIO, StringIO

from core.services.gemini_client import GeminiClient

logger = logging.getLogger(__name__)

classification_router = APIRouter()


def get_gemini_client() -> GeminiClient:
    """Dependency to get Gemini client instance."""
    return GeminiClient()


@classification_router.post("/upload-excel")
async def classify_excel_file(
    file: UploadFile = File(...),
    brand_name: str = Form("BRAND"),
    country: str = Form("HK"),
    sentiment_prompt: str = Form(None),
    gemini_client: GeminiClient = Depends(get_gemini_client)
):
    """
    Upload an Excel file and classify all data exactly as in the notebook.
    
    This endpoint replicates the exact functionality from multi-data_gemini_classifier.ipynb
    """
    try:
        if not file.filename.endswith(('.xlsx', '.xls')):
            raise HTTPException(status_code=400, detail="Only Excel files are supported")
        
        # Read Excel file exactly as in notebook
        contents = await file.read()
        df_filtered = pd.read_excel(BytesIO(contents), engine="openpyxl")
        
        logger.info(f"Loaded Excel file with {len(df_filtered)} rows")
        logger.info(f"All Columns: {df_filtered.columns.tolist()}")
        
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
            for missing_col in missing_columns:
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
        
        logger.info(f"Filtered Columns: {df_filtered.columns.tolist()}")
        
        # Log sentiment prompt usage
        if sentiment_prompt:
            print(f"🎯 Using CUSTOM sentiment prompt (length: {len(sentiment_prompt)} chars)")
        else:
            print(f"📝 Using DEFAULT sentiment prompt from notebook")
        
        # Get classification prompts exactly as in notebook
        classifications_to_run = gemini_client.get_classification_prompts(brand_name, sentiment_prompt)
        
        # Create temporary output directory
        with tempfile.TemporaryDirectory() as temp_dir:
            # Run the pipeline exactly as in notebook
            output_filename = gemini_client.run_multi_classification_pipeline(
                df_to_process=df_filtered,
                classifications=classifications_to_run,
                output_dir=temp_dir,
                max_workers=4000,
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
                print(f"\n📝 SAMPLE RESULTS (first 3 rows):")
                for idx, row in result_df.head(3).iterrows():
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
                result_df.to_excel(writer, index=False, sheet_name='Classification_Results')
            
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
    """Health check for the classification service."""
    try:
        return {
            "status": "healthy",
            "model": gemini_client.MODEL_NAME,
            "quotas": gemini_client.MODEL_QUOTAS_BY_TIER
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }


@classification_router.post("/upload-excel-debug")
async def classify_excel_file_debug(
    file: UploadFile = File(...),
    brand_name: str = Form("BRAND"),
    country: str = Form("HK"),
    sentiment_prompt: str = Form(None),
    gemini_client: GeminiClient = Depends(get_gemini_client)
):
    """
    Upload Excel file and save results to a permanent file for debugging.
    Returns the file path where results are saved.
    """
    try:
        if not file.filename.endswith(('.xlsx', '.xls')):
            raise HTTPException(status_code=400, detail="Only Excel files are supported")
        
        # Read Excel file exactly as in notebook
        contents = await file.read()
        df_filtered = pd.read_excel(BytesIO(contents), engine="openpyxl")
        
        print(f"\n🔍 DEBUG MODE: Processing {file.filename}")
        print(f"📊 Loaded Excel file with {len(df_filtered)} rows")
        print(f"📋 Original columns: {df_filtered.columns.tolist()}")
        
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
            for missing_col in missing_columns:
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
        
        print(f"🔧 Processed columns: {df_filtered.columns.tolist()}")
        
        # Log sentiment prompt usage
        if sentiment_prompt:
            print(f"🎯 Using CUSTOM sentiment prompt (length: {len(sentiment_prompt)} chars)")
            print(f"📄 Custom prompt preview: {sentiment_prompt[:100]}...")
        else:
            print(f"📝 Using DEFAULT sentiment prompt from notebook")
        
        # Get classification prompts exactly as in notebook
        classifications_to_run = gemini_client.get_classification_prompts(brand_name, sentiment_prompt)
        
        # Create permanent output directory
        debug_dir = "/tmp/classification_debug"
        os.makedirs(debug_dir, exist_ok=True)
        
        # Run the pipeline exactly as in notebook
        output_filename = gemini_client.run_multi_classification_pipeline(
            df_to_process=df_filtered,
            classifications=classifications_to_run,
            output_dir=debug_dir,
            max_workers=4000,
            brand_name=brand_name
        )
        
        # Read the result file
        result_df = pd.read_csv(output_filename)
        
        # Print detailed results
        print(f"\n🎯 CLASSIFICATION RESULTS SUMMARY:")
        print(f"📊 Total rows processed: {len(result_df)}")
        print(f"📋 Columns in result: {result_df.columns.tolist()}")
        
        # Show ALL results for debugging
        if len(result_df) > 0:
            print(f"\n📝 ALL CLASSIFICATION RESULTS:")
            for idx, row in result_df.iterrows():
                print(f"\n--- Row {idx + 1} ---")
                print(f"🆔 UID: {row.get('uid', 'N/A')}")
                print(f"💬 Original text: {str(row.get('comment_message', 'N/A'))[:100]}...")
                print(f"📂 Category: {row.get('category_classification', 'N/A')}")
                print(f"😊 Sentiment: {row.get('sentiment_classification', 'N/A')}")
                print(f"🏛️ Product: {row.get('product_classification', 'N/A')}")
                print(f"📄 Chunk: {str(row.get('chunk', 'N/A'))[:100]}...")
        
        print(f"\n💾 Results saved to: {output_filename}")
        print(f"✅ Debug classification completed!\n")
        
        return {
            "message": "Debug classification completed",
            "output_file": output_filename,
            "total_rows": len(result_df),
            "columns": result_df.columns.tolist(),
            "sample_results": result_df.head(3).to_dict('records') if len(result_df) > 0 else []
        }
        
    except Exception as e:
        print(f"❌ Debug classification failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@classification_router.post("/classify")
async def test_notebook_format(
    brand_name: str = Form("HASE"),
    country: str = Form("HK"),
    sentiment_prompt: str = Form(None),
    gemini_client: GeminiClient = Depends(get_gemini_client)
):
    """
    Test endpoint that creates sample data in the exact notebook format for testing.
    """
    try:
        # Create sample data exactly as in notebook format
        sample_data = {
            'comment_id': [2002913236, 2002913237, 2002913238],
            'comment_date': ['2025-09-15 02:28:00.0', '2025-09-15 01:55:57.0', '2025-09-15 01:12:00.0'],
            'commenter_name': ['TestUser1', 'TestUser2', 'TestUser3'],
            'original_post_title': ['Test post about banking', 'Another banking discussion', 'Credit card review'],
            'original_sentiment': ['positive', 'neutral', 'negative'],
            'comment_message': ['I love this bank service', 'The mobile app works fine', 'Customer service was terrible']
        }
        
        df_test = pd.DataFrame(sample_data)
        
        # Add context information exactly as in notebook
        df_test = df_test.copy()
        df_test['country'] = country
        df_test['brand_name'] = brand_name
        
        # Add unique ID exactly as in notebook
        if 'uid' not in df_test.columns:
            df_test.insert(0, 'uid', range(1, len(df_test) + 1))
        
        # Get classification prompts
        classifications_to_run = gemini_client.get_classification_prompts(brand_name, sentiment_prompt)
        
        # Create temporary output directory
        with tempfile.TemporaryDirectory() as temp_dir:
            # Run the pipeline
            output_filename = gemini_client.run_multi_classification_pipeline(
                df_to_process=df_test,
                classifications=classifications_to_run,
                output_dir=temp_dir,
                max_workers=10,  # Smaller for testing
                brand_name=brand_name
            )
            
            # Read and return the results
            result_df = pd.read_csv(output_filename)
            
            # Log results for verification
            logger.info(f"Test Results Summary:")
            logger.info(f"Total test rows processed: {len(result_df)}")
            logger.info(f"Test result columns: {result_df.columns.tolist()}")
            
            # Show all test results since it's small
            if len(result_df) > 0:
                logger.info("All test results:")
                for idx, row in result_df.iterrows():
                    logger.info(f"Test Row {idx + 1}:")
                    logger.info(f"  Text: {row.get('comment_message', 'N/A')}")
                    logger.info(f"  Category: {row.get('category_classification', 'N/A')}")
                    logger.info(f"  Sentiment: {row.get('sentiment_classification', 'N/A')}")
                    logger.info(f"  Product: {row.get('product_classification', 'N/A')}")
            
            return {
                "message": "Test completed successfully",
                "input_data": df_test.to_dict('records'),
                "results": result_df.to_dict('records'),
                "output_file": output_filename
            }
            
    except Exception as e:
        logger.error(f"Test failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
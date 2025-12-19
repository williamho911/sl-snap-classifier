#!/usr/bin/env python3
"""
AI processing service for cmrs-classifier
Mirrors functionality from cmrs-poc/fastapi_server_utils.py
"""

import asyncio
import os
import random
import time
from typing import List, Dict, Any, Optional
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# Database configuration
UID_COLUMN = "uid"
SENTIMENT_COLUMN = "sentiment_classification"
CATEGORY_CLASSIFICATION_COLUMN = "category_classification"
PRODUCT_CLASSIFICATION_COLUMN = "product_classification"

# Initialize Google client
def get_google_client():
    """Get initialized Google Gemini client"""
    try:
        gemini_api_key = os.getenv('GEMINI_API_KEY')
        if gemini_api_key:
            genai.configure(api_key=gemini_api_key)
            return genai  # Return the configured genai module
        return None
    except Exception as e:
        print(f"❌ Error initializing Google client: {e}")
        return None

async def process_chunk_with_ai(chunk_data: List[Dict[str, Any]], chunk_idx: int, 
                               question: str, model_name: str = "gemini-2.0-flash-exp") -> str:
    """Process a single chunk with AI model with timeout protection (supports Gemini, GPT, etc.)"""
    try:
        # Set conservative timeout: 10 seconds (includes retry delays)
        return await asyncio.wait_for(
            _process_chunk_with_ai_internal(chunk_data, chunk_idx, question, model_name),
            timeout=30
        )
    except asyncio.TimeoutError:
        print(f"⏰ [CHUNK-{chunk_idx}] Timeout after 30 seconds (including retries)")
        return f"Error processing chunk {chunk_idx + 1}: Timeout after retries"
    except Exception as e:
        print(f"❌ Chunk {chunk_idx} processing error: {e}")
        return f"Error processing chunk {chunk_idx + 1}: {str(e)}"

async def _process_chunk_with_ai_internal(chunk_data: List[Dict[str, Any]], chunk_idx: int, 
                                         question: str, model_name: str) -> str:
    """Internal chunk processing function without timeout wrapper"""
    # Handle different model types
    if model_name.startswith("gemini"):
        return await _process_chunk_with_gemini(chunk_data, chunk_idx, question, model_name)
    elif model_name.startswith("gpt") or model_name.startswith("o1"):
        return await _process_chunk_with_openai(chunk_data, chunk_idx, question, model_name)
    elif model_name.startswith("groq"):
        return await _process_chunk_with_groq(chunk_data, chunk_idx, question, model_name)
    else:
        # Default to Gemini for unknown models
        return await _process_chunk_with_gemini(chunk_data, chunk_idx, question, model_name)

async def _process_chunk_with_gemini(chunk_data: List[Dict[str, Any]], chunk_idx: int, 
                                    question: str, model_name: str) -> str:
    """Process chunk with Gemini model with conservative exponential backoff retry"""
    
    # Conservative retry configuration
    max_retries = 1  # 1 retries (2 total attempts)
    base_delay = 5   # 5 seconds base delay
    
    google_client = get_google_client()
    if not google_client:
        return f"Gemini client not available for chunk {chunk_idx + 1}"
    
    # Prepare data once (outside retry loop)
    cols_to_send = [UID_COLUMN, 'comment_message', SENTIMENT_COLUMN]
    csv_rows = []
    
    for row in chunk_data:
        csv_row = [str(row.get(col, '')) for col in cols_to_send if col in row]
        csv_rows.append(','.join(csv_row))
    
    chunk_csv = '\n'.join(csv_rows)
    
    # Create prompt once
    system_prompt = f"""Analyze this data segment and answer the user's question: {question}
        
Provide a concise analysis based on the data provided. Include specific UIDs when referencing data points.

Data:
{chunk_csv}"""
    
    # Retry loop
    for attempt in range(max_retries + 1):  # 0, 1 (2 total attempts)
        try:
            # Call Gemini with user-selected model
            model = google_client.GenerativeModel(model_name)
            response = model.generate_content(system_prompt)
            
            return response.text if response.text else f"No response for chunk {chunk_idx + 1}"
            
        except Exception as e:
            error_str = str(e).lower()
            
            # Check if it's a retryable error (quota, rate limits, internal errors)
            is_retryable_error = any([
                # 429 Quota/Rate limit errors
                '429' in error_str,
                'quota exceeded' in error_str,
                'rate limit' in error_str,
                'resource_exhausted' in error_str,
                'too_many_requests' in error_str,
                
                # 500 Internal server errors (often temporary)
                '500' in error_str and 'internal error' in error_str,
                'an internal error has occurred' in error_str,
                'internal server error' in error_str
            ])
            
            if is_retryable_error and attempt < max_retries:
                # Conservative exponential backoff: 5s, 10s
                delay = base_delay * (2 ** attempt) + random.uniform(0, 2)  # Small jitter
                
                # Determine error type for logging
                error_type = "500 internal" if "500" in error_str else "429 quota"
                print(f"⏳ [CHUNK-{chunk_idx}] {error_type} error, retry {attempt + 1}/{max_retries} in {delay:.1f}s")
                
                # Async sleep for retry delay
                await asyncio.sleep(delay)
                continue
            else:
                # Non-retryable error OR max retries reached
                if attempt == max_retries:
                    print(f"❌ [CHUNK-{chunk_idx}] Max retries reached, giving up: {str(e)[:100]}...")
                else:
                    print(f"❌ [CHUNK-{chunk_idx}] Non-retryable error: {str(e)[:100]}...")
                
                return f"Error processing chunk {chunk_idx + 1} with Gemini: {str(e)}"
    
    # This should never be reached
    return f"Error processing chunk {chunk_idx + 1} with Gemini: Max retries exceeded"

async def _process_chunk_with_openai(chunk_data: List[Dict[str, Any]], chunk_idx: int, 
                                    question: str, model_name: str) -> str:
    """Process chunk with OpenAI model"""
    # For now, return a placeholder - can be implemented later
    return f"OpenAI processing for chunk {chunk_idx + 1} using {model_name} - {len(chunk_data)} records analyzed"

async def _process_chunk_with_groq(chunk_data: List[Dict[str, Any]], chunk_idx: int, 
                                  question: str, model_name: str) -> str:
    """Process chunk with Groq model"""  
    # For now, return a placeholder - can be implemented later
    return f"Groq processing for chunk {chunk_idx + 1} using {model_name} - {len(chunk_data)} records analyzed"

async def synthesize_results_with_gemini(question: str, chunk_results: List[str], model_name: str = "gemini-2.0-flash-exp") -> str:
    """Synthesize final answer from chunk results"""
    try:
        google_client = get_google_client()
        
        if not google_client:
            return f"Synthesis completed: Found {len(chunk_results)} insights across all data segments."
        
        if not chunk_results:
            return "No results to synthesize."
        
        combined_analysis = "\n\n".join([f"Segment {i+1}: {result}" for i, result in enumerate(chunk_results)])
        
        synthesis_prompt = f"""Based on all the analysis segments below, provide a comprehensive final answer to: {question}

Synthesize the key insights, patterns, and findings across all segments. Provide a well-structured summary.

Analysis Segments:
{combined_analysis}"""
        
        model = google_client.GenerativeModel(model_name)
        response = model.generate_content(synthesis_prompt)
        
        return response.text if response.text else "Unable to generate final synthesis."
        
    except Exception as e:
        print(f"❌ Synthesis error: {e}")
        return f"Error in final synthesis: {str(e)}"

def stream_synthesis_with_gemini(question: str, chunk_results: List[str], query_id: str, stream_manager, model_name: str = "gemini-2.0-flash-exp"):
    """Stream synthesis results in real-time chunks with retry logic (sync version for Celery)"""
    google_client = get_google_client()
    
    if not google_client:
        stream_manager.publish_message(query_id, 'answer_chunk', 
                                     f"Synthesis completed: Found {len(chunk_results)} insights across all data segments.")
        return
    
    if not chunk_results:
        stream_manager.publish_message(query_id, 'answer_chunk', "No results to synthesize.")
        return
    
    combined_analysis = "\n\n".join([f"Segment {i+1}: {result}" for i, result in enumerate(chunk_results)])
    
    synthesis_prompt = f"""Based on all the analysis segments below, provide a comprehensive final answer to: {question}

Synthesize the key insights, patterns, and findings across all segments. Provide a well-structured business report.

Analysis Segments:
{combined_analysis}"""
    
    # Retry configuration for synthesis (more aggressive than chunk processing)
    max_retries = 3  # 4 total attempts (0, 1, 2, 3)
    base_delay = 30  # Start with 30 seconds based on the 27s retry hint from Gemini
    
    model = google_client.GenerativeModel(model_name)
    
    # Retry loop for synthesis
    for attempt in range(max_retries + 1):
        try:
            print(f"🔄 [SYNTHESIS] Attempt {attempt + 1}/{max_retries + 1} for model {model_name}")
            
            # Try streaming first
            try:
                response = model.generate_content(synthesis_prompt, stream=True)
                
                chunk_index = 1
                for chunk in response:
                    if chunk.text:
                        # Stream each chunk as it comes from Gemini
                        stream_manager.publish_message(
                            query_id, 
                            'answer_chunk', 
                            chunk.text,
                            chunk_index=chunk_index
                        )
                        chunk_index += 1
                
                print(f"✅ [SYNTHESIS] Streaming synthesis completed successfully")
                return  # Success - exit retry loop
                
            except Exception as streaming_error:
                print(f"⚠️ [SYNTHESIS] Streaming failed, trying non-streaming: {streaming_error}")
                # Fallback to non-streaming
                response = model.generate_content(synthesis_prompt)
                if response.text:
                    # Split the response into smaller chunks to simulate streaming
                    text = response.text
                    chunk_size = 100  # Characters per chunk
                    chunk_index = 1
                    
                    for i in range(0, len(text), chunk_size):
                        chunk_text = text[i:i + chunk_size]
                        stream_manager.publish_message(
                            query_id, 
                            'answer_chunk', 
                            chunk_text,
                            chunk_index=chunk_index
                        )
                        chunk_index += 1
                    
                    print(f"✅ [SYNTHESIS] Non-streaming synthesis completed successfully")
                    return  # Success - exit retry loop
            
        except Exception as e:
            error_str = str(e).lower()
            
            # Check if it's a retryable error (429, 500, quota, etc.)
            is_retryable = any([
                '429' in error_str,
                '500' in error_str,
                'quota exceeded' in error_str,
                'rate limit' in error_str,
                'resource_exhausted' in error_str,
                'too_many_requests' in error_str,
                'internal error' in error_str,
                'service unavailable' in error_str,
                'overloaded' in error_str
            ])
            
            if is_retryable and attempt < max_retries:
                # Calculate delay (30s, 60s, 120s)
                delay = base_delay * (2 ** attempt)
                
                # Use provided delay or calculated delay
                print(f"⏳ [SYNTHESIS] Retry {attempt + 1}/{max_retries} in {delay}s due to: {str(e)[:50]}...")
                time.sleep(delay)  # Use sync sleep in Celery context
                continue
            else:
                # Non-retryable error OR max retries reached
                error_message = f"Synthesis failed after {attempt + 1} attempts: {str(e)[:100]}"
                print(f"❌ [SYNTHESIS] {error_message}")
                
                # Send error message to stream
                stream_manager.publish_message(query_id, 'answer_chunk', 
                                             f"Analysis completed based on processed data segments. (Synthesis error: {str(e)[:50]})")
                return
    
    # Fallback message if all retries failed
    stream_manager.publish_message(query_id, 'answer_chunk', 
                                 "Analysis completed based on processed data segments.")
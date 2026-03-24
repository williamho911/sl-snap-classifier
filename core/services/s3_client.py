import boto3
import pandas as pd
import tempfile
import os
from typing import Iterator, Optional
from botocore.exceptions import ClientError, NoCredentialsError
import logging

from core.config import config

logger = logging.getLogger(__name__)


class S3Client:
    def __init__(self):
        """Initialize S3 client with configuration from config."""
        try:
            self.s3_client = boto3.client(
                's3',
                aws_access_key_id=config.AWS_S3_ACCESS_KEY_ID,
                aws_secret_access_key=config.AWS_S3_SECRET_ACCESS_KEY,
                region_name=config.AWS_S3_BUCKET_REGION
            )
            self.bucket_name = config.AWS_S3_BUCKET_NAME
            
            # Test connection
            self._test_connection()
            logger.info(f"S3 client initialized successfully for bucket: {self.bucket_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize S3 client: {str(e)}")
            raise ConnectionError(f"S3 client initialization failed: {str(e)}")
    
    def _test_connection(self):
        """Test S3 connection by listing bucket contents."""
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == '404':
                raise ConnectionError(f"Bucket '{self.bucket_name}' does not exist")
            elif error_code == '403':
                raise ConnectionError(f"Access denied to bucket '{self.bucket_name}'")
            else:
                raise ConnectionError(f"S3 connection test failed: {str(e)}")
    
    def download_file_to_temp(self, s3_key: str) -> str:
        """
        Download S3 file to temporary location and return temp file path.
        
        Args:
            s3_key: S3 object key (file path in bucket)
            
        Returns:
            str: Path to temporary file
        """
        try:
            # Create temporary file with proper extension
            file_extension = os.path.splitext(s3_key)[1]
            temp_file = tempfile.NamedTemporaryFile(
                delete=False, 
                suffix=file_extension or '.xlsx'
            )
            temp_file_path = temp_file.name
            temp_file.close()
            
            # Download file from S3
            logger.info(f"Downloading {s3_key} from S3 bucket {self.bucket_name}")
            self.s3_client.download_file(
                Bucket=self.bucket_name,
                Key=s3_key,
                Filename=temp_file_path
            )
            
            # Verify file was downloaded
            if not os.path.exists(temp_file_path):
                raise FileNotFoundError(f"Failed to download file from S3: {s3_key}")
            
            file_size = os.path.getsize(temp_file_path)
            logger.info(f"Successfully downloaded {s3_key} ({file_size} bytes) to {temp_file_path}")
            
            return temp_file_path
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'NoSuchKey':
                raise FileNotFoundError(f"File not found in S3: {s3_key}")
            else:
                raise Exception(f"S3 download failed: {str(e)}")
        except Exception as e:
            logger.error(f"Error downloading file from S3: {str(e)}")
            raise
    
    def stream_excel_in_batches(
        self, 
        s3_key: str, 
        batch_size: int = 100,
        sheet_name: Optional[str] = None
    ) -> Iterator[pd.DataFrame]:
        """
        Stream Excel file from S3 and yield batches of specified size.
        
        Args:
            s3_key: S3 object key (file path in bucket)
            batch_size: Number of rows per batch
            sheet_name: Specific sheet name to read (default: first sheet)
            
        Yields:
            pd.DataFrame: Batches of Excel data
        """
        temp_file_path = None
        try:
            # Download file to temporary location
            temp_file_path = self.download_file_to_temp(s3_key)
            
            # If no sheet name specified, determine the first sheet name to avoid dict return
            if sheet_name is None:
                # Get all sheet names
                excel_file = pd.ExcelFile(temp_file_path, engine='openpyxl')
                sheet_name = excel_file.sheet_names[0]  # Use first sheet
                logger.info(f"No sheet specified, using first sheet: {sheet_name}")
            
            # Read the entire Excel file ONCE into memory then slice batches.
            # Previously, pd.read_excel() was called per batch inside the loop.
            # pandas' _infer_types C extension (numpy) is not thread-safe and
            # caused SIGSEGV when other ThreadPoolExecutor threads existed in
            # the process.  Reading once avoids repeated C-level type inference.
            full_df = pd.read_excel(
                temp_file_path,
                engine='openpyxl',
                sheet_name=sheet_name,
                dtype=str,  # Read all columns as strings to prevent pandas
                            # misreading hex-like IDs as scientific notation floats
            )

            # Handle case where sheet_name=None returns a dict of DataFrames
            if isinstance(full_df, dict):
                first_sheet_name = list(full_df.keys())[0]
                full_df = full_df[first_sheet_name]
                logger.info(f"Multiple sheets detected, using first sheet: {first_sheet_name}")

            total_rows = len(full_df)
            logger.info(f"Excel file has {total_rows} total rows, processing in batches of {batch_size}")

            # Slice in-memory DataFrame into batches
            batch_number = 0
            for start_row in range(0, total_rows, batch_size):
                end_row = min(start_row + batch_size, total_rows)

                batch_df = full_df.iloc[start_row:end_row].copy()

                if batch_df.empty:
                    logger.warning(f"Batch {batch_number} is empty, stopping iteration")
                    break

                batch_number += 1
                logger.info(f"Yielding batch {batch_number}: rows {start_row + 1} to {end_row}")

                # Add batch metadata using attrs (safer than direct attribute assignment)
                batch_df.attrs['batch_info'] = {
                    'batch_number': batch_number,
                    'start_row': start_row + 1,  # 1-indexed for user display
                    'end_row': end_row,
                    'total_rows': total_rows,
                    'is_last_batch': end_row >= total_rows
                }

                yield batch_df
                
        except Exception as e:
            logger.error(f"Error streaming Excel file from S3: {str(e)}")
            raise
        finally:
            # Clean up temporary file
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                    logger.info(f"Cleaned up temporary file: {temp_file_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file: {str(e)}")
    
    def _get_excel_row_count(self, file_path: str, sheet_name: Optional[str] = None) -> int:
        """Get total number of rows in Excel file."""
        try:
            # If no sheet name specified, get the first sheet name
            if sheet_name is None:
                excel_file = pd.ExcelFile(file_path, engine='openpyxl')
                sheet_name = excel_file.sheet_names[0]  # Use first sheet
            
            # Read entire file to get row count
            full_df = pd.read_excel(file_path, engine='openpyxl', sheet_name=sheet_name)
            
            return len(full_df)
        except Exception as e:
            logger.error(f"Failed to get row count: {str(e)}")
            # Fallback: estimate based on file size (rough estimate)
            return 1000  # Default estimate
    
    def file_exists(self, s3_key: str) -> bool:
        """Check if file exists in S3 bucket."""
        try:
            self.s3_client.head_object(Bucket=self.bucket_name, Key=s3_key)
            return True
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                return False
            else:
                raise
    
    def get_file_metadata(self, s3_key: str) -> dict:
        """Get file metadata from S3."""
        try:
            response = self.s3_client.head_object(Bucket=self.bucket_name, Key=s3_key)
            return {
                'file_size': response.get('ContentLength', 0),
                'last_modified': response.get('LastModified'),
                'content_type': response.get('ContentType', ''),
                'etag': response.get('ETag', '').strip('"')
            }
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                raise FileNotFoundError(f"File not found in S3: {s3_key}")
            else:
                raise Exception(f"Failed to get file metadata: {str(e)}")
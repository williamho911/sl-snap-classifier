"""
Column Mapping API Endpoints

Handles data harmonization by allowing users to map their custom column names
to the system's expected field names before classification.
"""

from typing import Optional, Dict, Any, List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.repositories import ColumnMappingRepository
from core.factory import Factory
from core.services.column_mapping_service import (
    column_mapping_service,
    REQUIRED_FIELDS,
    OPTIONAL_FIELDS,
    FIELD_DESCRIPTIONS
)
from core.services.s3_client import S3Client

column_mapping_router = APIRouter()


# ============== Request/Response Models ==============

class PreviewMappingRequest(BaseModel):
    """Request for getting file preview with auto-detected mappings."""
    s3_key: str = Field(..., description="S3 key of the uploaded file")
    preview_rows: int = Field(default=10, ge=1, le=100, description="Number of preview rows")
    document_id: str = Field(..., description="Document ID for reference")


class AutoMappingResponse(BaseModel):
    """Auto-detected mapping for a single field."""
    source_column: Optional[str] = None
    confidence: float = 0.0
    match_reason: str = "No match found"


class FieldInfo(BaseModel):
    """Information about a system field."""
    name: str
    description: str
    required: bool


class PreviewMappingResponse(BaseModel):
    """Response for file preview with auto-detected mappings."""
    success: bool = True
    file_info: Dict[str, Any]
    source_columns: List[str]
    preview_data: List[Dict[str, Any]]
    auto_mappings: Dict[str, AutoMappingResponse]
    required_fields: List[FieldInfo]
    optional_fields: List[FieldInfo]
    validation_warnings: List[str]


class ConfirmMappingRequest(BaseModel):
    """Request for confirming column mappings."""
    document_id: str = Field(..., description="Document ID")
    s3_key: str = Field(..., description="S3 key of the uploaded file")
    filename: Optional[str] = Field(None, description="Original filename")
    column_mapping: Dict[str, Optional[str]] = Field(
        ...,
        description="Mapping of system fields to source columns"
    )
    created_by: Optional[str] = Field(None, description="User who created the mapping")


class ValidationResult(BaseModel):
    """Validation result for column mappings."""
    is_valid: bool
    required_fields_mapped: List[str]
    missing_required: List[str]
    warnings: List[str]


class ConfirmMappingResponse(BaseModel):
    """Response for confirming column mappings."""
    success: bool
    validation: ValidationResult
    mapping_id: Optional[str] = None
    can_proceed_to_classifier: bool = False
    message: str = ""


class GetMappingResponse(BaseModel):
    """Response for getting a saved mapping."""
    success: bool
    mapping: Optional[Dict[str, Any]] = None
    message: str = ""


# ============== API Endpoints ==============

@column_mapping_router.post("/preview-mapping", response_model=PreviewMappingResponse)
async def get_preview_mapping(
    request: PreviewMappingRequest,
    column_mapping_repo: ColumnMappingRepository = Depends(Factory().get_column_mapping_repository)
):
    """
    Get file preview with auto-detected column mappings.

    Reads the file from S3, extracts column headers and preview rows,
    and uses fuzzy matching to auto-detect column mappings.
    """
    try:
        # Initialize S3 client
        s3_client = S3Client()

        # Check if file exists
        if not s3_client.file_exists(request.s3_key):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File not found in S3: {request.s3_key}"
            )

        # Get file metadata
        file_metadata = s3_client.get_file_metadata(request.s3_key)

        # Download file and read preview
        temp_file_path = s3_client.download_file_to_temp(request.s3_key)

        try:
            import pandas as pd
            import os

            # Determine file type from extension
            filename = request.s3_key.split('/')[-1]
            file_ext = filename.lower().split('.')[-1]

            # Read file
            if file_ext in ['xlsx', 'xls']:
                df = pd.read_excel(temp_file_path, engine='openpyxl')
            elif file_ext == 'csv':
                df = pd.read_csv(temp_file_path)
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported file format: {file_ext}"
                )

            # Get columns and total rows
            source_columns = df.columns.tolist()
            total_rows = len(df)
            total_columns = len(source_columns)

            # Get preview data
            preview_df = df.head(request.preview_rows)
            preview_data = []
            for _, row in preview_df.iterrows():
                row_dict = {}
                for col in source_columns:
                    value = row[col]
                    if pd.isna(value):
                        row_dict[col] = ""
                    else:
                        row_dict[col] = str(value)
                preview_data.append(row_dict)

            # Auto-detect mappings
            auto_mappings_raw = column_mapping_service.auto_detect_mappings(source_columns)

            # Convert to response format
            auto_mappings = {}
            for field, mapping in auto_mappings_raw.items():
                auto_mappings[field] = AutoMappingResponse(
                    source_column=mapping.source_column,
                    confidence=mapping.confidence,
                    match_reason=mapping.match_reason
                )

            # Generate validation warnings
            validation_warnings = []
            for field in REQUIRED_FIELDS:
                if not auto_mappings[field].source_column:
                    validation_warnings.append(f"Required field '{field}' has no auto-detected mapping")

            # Build field info
            required_fields = [
                FieldInfo(
                    name=field,
                    description=FIELD_DESCRIPTIONS.get(field, ""),
                    required=True
                )
                for field in REQUIRED_FIELDS
            ]

            optional_fields = [
                FieldInfo(
                    name=field,
                    description=FIELD_DESCRIPTIONS.get(field, ""),
                    required=False
                )
                for field in OPTIONAL_FIELDS
            ]

            return PreviewMappingResponse(
                success=True,
                file_info={
                    "filename": filename,
                    "total_rows": total_rows,
                    "total_columns": total_columns,
                    "file_size": file_metadata.get('file_size', 0)
                },
                source_columns=source_columns,
                preview_data=preview_data,
                auto_mappings=auto_mappings,
                required_fields=required_fields,
                optional_fields=optional_fields,
                validation_warnings=validation_warnings
            )

        finally:
            # Clean up temp file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in preview-mapping: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing file: {str(e)}"
        )


@column_mapping_router.post("/confirm-mapping", response_model=ConfirmMappingResponse)
async def confirm_column_mapping(
    request: ConfirmMappingRequest,
    column_mapping_repo: ColumnMappingRepository = Depends(Factory().get_column_mapping_repository)
):
    """
    Validate and save column mapping configuration.

    Validates that all required fields are mapped and saves the
    mapping configuration for use during classification.
    """
    try:
        # Validate the mapping
        validation = column_mapping_service.validate_mapping(request.column_mapping)

        if not validation.is_valid:
            return ConfirmMappingResponse(
                success=False,
                validation=ValidationResult(
                    is_valid=False,
                    required_fields_mapped=validation.required_fields_mapped,
                    missing_required=validation.missing_required,
                    warnings=validation.warnings
                ),
                can_proceed_to_classifier=False,
                message=f"Missing required fields: {', '.join(validation.missing_required)}"
            )

        # Get file info for storing
        s3_client = S3Client()
        file_metadata = {}
        try:
            if s3_client.file_exists(request.s3_key):
                temp_file_path = s3_client.download_file_to_temp(request.s3_key)
                try:
                    import pandas as pd
                    import os
                    file_ext = request.s3_key.lower().split('.')[-1]
                    if file_ext in ['xlsx', 'xls']:
                        df = pd.read_excel(temp_file_path, engine='openpyxl')
                    elif file_ext == 'csv':
                        df = pd.read_csv(temp_file_path)
                    file_metadata = {
                        "total_rows": str(len(df)),
                        "total_columns": str(len(df.columns))
                    }
                finally:
                    if os.path.exists(temp_file_path):
                        os.unlink(temp_file_path)
        except Exception as e:
            print(f"Warning: Could not get file metadata: {e}")

        # Check if mapping already exists for this document
        existing_mapping = await column_mapping_repo.find_by_document_id(request.document_id)

        if existing_mapping:
            # Update existing mapping
            updated_mapping = await column_mapping_repo.update_mapping(
                mapping_id=existing_mapping.id,
                column_mapping=request.column_mapping,
                is_confirmed=True
            )
            mapping_id = str(updated_mapping.id)
        else:
            # Create new mapping
            new_mapping = await column_mapping_repo.create_mapping(
                document_id=request.document_id,
                s3_key=request.s3_key,
                mapping=request.column_mapping,
                filename=request.filename,
                total_rows=file_metadata.get("total_rows"),
                total_columns=file_metadata.get("total_columns"),
                created_by=request.created_by,
                is_confirmed=True
            )
            mapping_id = str(new_mapping.id)

        return ConfirmMappingResponse(
            success=True,
            validation=ValidationResult(
                is_valid=True,
                required_fields_mapped=validation.required_fields_mapped,
                missing_required=[],
                warnings=validation.warnings
            ),
            mapping_id=mapping_id,
            can_proceed_to_classifier=True,
            message="Column mapping saved successfully"
        )

    except Exception as e:
        print(f"Error in confirm-mapping: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error saving mapping: {str(e)}"
        )


@column_mapping_router.get("/mapping/{document_id}", response_model=GetMappingResponse)
async def get_column_mapping(
    document_id: str,
    column_mapping_repo: ColumnMappingRepository = Depends(Factory().get_column_mapping_repository)
):
    """
    Get saved column mapping for a document.
    """
    try:
        mapping = await column_mapping_repo.find_confirmed_by_document_id(document_id)

        if not mapping:
            return GetMappingResponse(
                success=False,
                mapping=None,
                message="No confirmed mapping found for this document"
            )

        return GetMappingResponse(
            success=True,
            mapping=mapping.to_dict(),
            message="Mapping retrieved successfully"
        )

    except Exception as e:
        print(f"Error getting mapping: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving mapping: {str(e)}"
        )


@column_mapping_router.delete("/mapping/{document_id}")
async def delete_column_mapping(
    document_id: str,
    column_mapping_repo: ColumnMappingRepository = Depends(Factory().get_column_mapping_repository)
):
    """
    Delete column mappings for a document.
    """
    try:
        deleted_count = await column_mapping_repo.delete_by_document_id(document_id)

        return {
            "success": True,
            "deleted_count": deleted_count,
            "message": f"Deleted {deleted_count} mapping(s) for document {document_id}"
        }

    except Exception as e:
        print(f"Error deleting mapping: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting mapping: {str(e)}"
        )


@column_mapping_router.get("/field-info")
async def get_field_info():
    """
    Get information about all system fields for UI display.
    """
    return {
        "required_fields": [
            {
                "name": field,
                "description": FIELD_DESCRIPTIONS.get(field, ""),
                "required": True
            }
            for field in REQUIRED_FIELDS
        ],
        "optional_fields": [
            {
                "name": field,
                "description": FIELD_DESCRIPTIONS.get(field, ""),
                "required": False
            }
            for field in OPTIONAL_FIELDS
        ]
    }

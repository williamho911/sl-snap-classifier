from uuid import uuid4
from datetime import datetime

from sqlalchemy import Column, String, DateTime, Text, Boolean
from sqlalchemy.dialects.postgresql import UUID, JSON

from core.database import Base
from core.database.mixins import TimestampMixin


class ColumnMapping(Base, TimestampMixin):
    """
    Stores column mappings for uploaded documents.

    This allows users to map their custom column names to the system's
    expected field names before classification.
    """
    __tablename__ = "column_mappings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)

    # Reference to the document (stored as string since documents are in cmrs-backend)
    document_id = Column(String(255), nullable=False, index=True)

    # S3 key of the uploaded file
    s3_key = Column(String(500), nullable=False)

    # Original filename
    filename = Column(String(255), nullable=True)

    # The column mapping configuration
    # Format: {"uid": "Record ID", "comment_message": "Message Body", ...}
    mapping = Column(JSON, nullable=False)

    # Auto-detected mappings with confidence scores (for reference)
    # Format: {"uid": {"source_column": "Record ID", "confidence": 0.85}, ...}
    auto_detected = Column(JSON, nullable=True)

    # File metadata
    total_rows = Column(String(50), nullable=True)
    total_columns = Column(String(50), nullable=True)

    # Whether the mapping has been confirmed by the user
    is_confirmed = Column(Boolean, default=False)

    # User who created the mapping (optional)
    created_by = Column(String(255), nullable=True)

    __mapper_args__ = {"eager_defaults": True}

    def __repr__(self):
        return f"<ColumnMapping(id={self.id}, document_id='{self.document_id}', is_confirmed={self.is_confirmed})>"

    def to_dict(self):
        """Convert to dictionary for API responses"""
        return {
            "id": str(self.id),
            "document_id": self.document_id,
            "s3_key": self.s3_key,
            "filename": self.filename,
            "mapping": self.mapping,
            "auto_detected": self.auto_detected,
            "total_rows": self.total_rows,
            "total_columns": self.total_columns,
            "is_confirmed": self.is_confirmed,
            "created_by": self.created_by,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }

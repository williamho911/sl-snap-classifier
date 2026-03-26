from uuid import uuid4
from datetime import datetime

from sqlalchemy import BigInteger, Boolean, Column, Index, String, DateTime, Text, JSON, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from core.database import Base
from core.database.mixins import TimestampMixin


class Comment(Base, TimestampMixin):
    __tablename__ = "comments"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)

    # Dataset relationship
    dataset_id = Column(UUID(as_uuid=True), ForeignKey('datasets.id', ondelete='CASCADE'), nullable=False)
    dataset = relationship("Dataset", back_populates="comments")

    # Unique identifier for tracking (from original data)
    uid = Column(String(255), nullable=True)

    # Original data fields
    original_post_title = Column(Text, nullable=True)
    original_sentiment = Column(Text, nullable=True)
    comment_message = Column(Text, nullable=True)  # Changed to nullable for error tracking
    commenter_name = Column(Text, nullable=True)
    comment_date = Column(DateTime, nullable=True)
    comment_id = Column(BigInteger, nullable=True)
    country = Column(Text, nullable=True)
    brand_name = Column(JSON, nullable=True)  # Changed from Text to JSON to store array of brands

    # Classification results (JSON fields)
    category_classification = Column(JSON, nullable=True)
    chunk = Column(Text, nullable=True)
    product_classification = Column(JSON, nullable=True)
    sentiment_classification = Column(JSON, nullable=True)

    # Row tracking (original row number from file, excluding header)
    row_number = Column(BigInteger, nullable=True)

    # Validation/Error tracking
    has_error = Column(Boolean, default=False, nullable=False)
    error_message = Column(Text, nullable=True)

    __table_args__ = (
        # Composite index for the CTE filter (every agent query starts with this)
        Index('ix_comments_dataset_id_has_error', 'dataset_id', 'has_error'),
        # B-tree indexes for common query patterns
        Index('ix_comments_comment_date', 'comment_date'),
        Index('ix_comments_uid', 'uid'),
        # GIN indexes for JSONB columns are created via raw SQL in the migration
        # (SQLAlchemy ORM doesn't natively support GIN index declarations)
    )

    __mapper_args__ = {"eager_defaults": True}

    def __repr__(self):
        return f"<Comment(id={self.id}, commenter_name='{self.commenter_name}', brand_name='{self.brand_name}', has_error={self.has_error})>"
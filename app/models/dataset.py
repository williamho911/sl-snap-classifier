from uuid import uuid4
from datetime import datetime

from sqlalchemy import Column, Index, String, DateTime, Text, JSON
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from core.database import Base
from core.database.mixins import TimestampMixin


class Dataset(Base, TimestampMixin):
    __tablename__ = "datasets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    identifier = Column(String(255), nullable=False, unique=True)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    filter_options = Column(JSON, nullable=True)
    tenant_slug = Column(String(255), nullable=False, default="default", server_default="default", index=True)
    deleted_at = Column(DateTime, nullable=True)

    # Relationship to comments
    comments = relationship("Comment", back_populates="dataset", lazy="dynamic")

    __mapper_args__ = {"eager_defaults": True}
    
    def __repr__(self):
        return f"<Dataset(id={self.id}, identifier='{self.identifier}', name='{self.name}')>"
    
    @property
    def is_active(self):
        """Check if dataset is active (not soft deleted)"""
        return self.deleted_at is None
    
    def soft_delete(self):
        """Soft delete the dataset"""
        self.deleted_at = datetime.utcnow()
    
    def restore(self):
        """Restore a soft deleted dataset"""
        self.deleted_at = None
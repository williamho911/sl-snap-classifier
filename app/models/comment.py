from uuid import uuid4
from datetime import datetime

from sqlalchemy import BigInteger, Column, String, DateTime, Text, JSON
from sqlalchemy.dialects.postgresql import UUID

from core.database import Base
from core.database.mixins import TimestampMixin


class Comment(Base, TimestampMixin):
    __tablename__ = "comments"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    
    # Original data fields
    original_post_title = Column(Text, nullable=True)
    original_sentiment = Column(Text, nullable=True)
    comment_message = Column(Text, nullable=False)
    commenter_name = Column(Text, nullable=True)
    comment_date = Column(DateTime, nullable=True)
    comment_id = Column(BigInteger, nullable=True)
    country = Column(Text, nullable=True)
    brand_name = Column(Text, nullable=True)
    
    # Classification results (JSON fields)
    category_classification = Column(JSON, nullable=True)
    chunk = Column(Text, nullable=True)
    product_classification = Column(JSON, nullable=True)
    sentiment_classification = Column(JSON, nullable=True)

    __mapper_args__ = {"eager_defaults": True}

    def __repr__(self):
        return f"<Comment(id={self.id}, commenter_name='{self.commenter_name}', brand_name='{self.brand_name}')>"
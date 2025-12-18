from typing import List, Optional
from uuid import UUID
import pandas as pd
import json
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.repository import BaseRepository
from app.models.comment import Comment


class CommentRepository(BaseRepository[Comment]):
    """Repository for Comment model with batch operations."""

    async def create_from_dataframe_batch(
        self, 
        df_batch: pd.DataFrame,
        session: Optional[AsyncSession] = None
    ) -> List[Comment]:
        """
        Create multiple Comment records from a DataFrame batch.
        
        Args:
            df_batch: DataFrame containing classification results
            session: Optional database session
            
        Returns:
            List of created Comment objects
        """
        comments = []
        
        for _, row in df_batch.iterrows():
            # Parse JSON fields safely
            category_classification = self._parse_json_field(row.get('category_classification'))
            product_classification = self._parse_json_field(row.get('product_classification'))
            sentiment_classification = self._parse_json_field(row.get('sentiment_classification'))
            
            # Handle datetime conversion
            comment_date = self._parse_datetime(row.get('comment_date'))
            
            comment = Comment(
                original_post_title=str(row.get('original_post_title', '')) if pd.notna(row.get('original_post_title')) else None,
                original_sentiment=str(row.get('original_sentiment', '')) if pd.notna(row.get('original_sentiment')) else None,
                comment_message=str(row.get('comment_message', '')) if pd.notna(row.get('comment_message')) else '',
                commenter_name=str(row.get('commenter_name', '')) if pd.notna(row.get('commenter_name')) else None,
                comment_date=comment_date,
                comment_id=int(row.get('comment_id')) if pd.notna(row.get('comment_id')) and row.get('comment_id') != '' else None,
                country=str(row.get('country', '')) if pd.notna(row.get('country')) else None,
                brand_name=str(row.get('brand_name', '')) if pd.notna(row.get('brand_name')) else None,
                category_classification=category_classification,
                chunk=str(row.get('chunk', '')) if pd.notna(row.get('chunk')) else None,
                product_classification=product_classification,
                sentiment_classification=sentiment_classification
            )
            
            comments.append(comment)
        
        # Use the session from parent class or provided session
        db_session = session if session is not None else self.session
        
        # Bulk create all comments
        db_session.add_all(comments)
        await db_session.commit()
        
        # Refresh all objects to get their IDs
        for comment in comments:
            await db_session.refresh(comment)
        
        return comments
    
    def _parse_json_field(self, value) -> Optional[dict]:
        """Parse JSON field with error handling."""
        if pd.isna(value) or value is None or value == '':
            return None
            
        if isinstance(value, (dict, list)):
            return value
            
        if isinstance(value, str):
            try:
                return json.loads(value)
            except (json.JSONDecodeError, ValueError):
                # Return as-is if not valid JSON
                return {"raw_value": str(value)}
        
        return {"raw_value": str(value)}
    
    def _parse_datetime(self, value) -> Optional[datetime]:
        """Parse datetime field with error handling."""
        if pd.isna(value) or value is None:
            return None
            
        if isinstance(value, datetime):
            return value
            
        if isinstance(value, pd.Timestamp):
            return value.to_pydatetime()
            
        if isinstance(value, str):
            try:
                # Try to parse string datetime
                return pd.to_datetime(value).to_pydatetime()
            except (ValueError, TypeError):
                return None
        
        return None
    
    async def get_by_brand_and_country(
        self, 
        brand_name: str, 
        country: str,
        limit: int = 100
    ) -> List[Comment]:
        """Get comments by brand and country."""
        query = select(Comment).filter(
            Comment.brand_name == brand_name,
            Comment.country == country
        ).order_by(Comment.created_at.desc()).limit(limit)
        
        result = await self.session.execute(query)
        return result.scalars().all()
    
    async def count_by_brand(self, brand_name: str) -> int:
        """Count comments for a specific brand."""
        query = select(Comment).filter(Comment.brand_name == brand_name)
        result = await self.session.execute(query)
        return len(result.scalars().all())
    
    async def get_classification_stats(self, brand_name: Optional[str] = None) -> dict:
        """Get classification statistics."""
        query = select(Comment)
        if brand_name:
            query = query.filter(Comment.brand_name == brand_name)
            
        result = await self.session.execute(query)
        comments = result.scalars().all()
        
        # Calculate statistics
        total_comments = len(comments)
        
        # Category distribution
        categories = {}
        sentiments = {}
        
        for comment in comments:
            # Count categories
            if comment.category_classification:
                category_data = comment.category_classification
                if isinstance(category_data, list) and len(category_data) > 0:
                    category_name = category_data[0].get('category_name', 'Unknown')
                    categories[category_name] = categories.get(category_name, 0) + 1
                elif isinstance(category_data, dict):
                    category_name = category_data.get('category_name', 'Unknown')
                    categories[category_name] = categories.get(category_name, 0) + 1
            
            # Count sentiments
            if comment.sentiment_classification:
                sentiment_data = comment.sentiment_classification
                if isinstance(sentiment_data, list) and len(sentiment_data) > 0:
                    main_sentiment = sentiment_data[0].get('main_sentiment', 'Unknown')
                    sentiments[main_sentiment] = sentiments.get(main_sentiment, 0) + 1
                elif isinstance(sentiment_data, dict):
                    main_sentiment = sentiment_data.get('main_sentiment', 'Unknown')
                    sentiments[main_sentiment] = sentiments.get(main_sentiment, 0) + 1
        
        return {
            'total_comments': total_comments,
            'category_distribution': categories,
            'sentiment_distribution': sentiments,
            'brand_name': brand_name
        }
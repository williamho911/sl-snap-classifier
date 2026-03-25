from typing import Any, Dict, List, Optional, Union
from uuid import UUID
import math
import logging
import pandas as pd
import json
from datetime import datetime, timedelta

from sqlalchemy import select, inspect as sa_inspect
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.types import BigInteger, Integer, SmallInteger, String, Text, Boolean, DateTime, JSON
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from core.repository import BaseRepository
from app.models.comment import Comment

logger = logging.getLogger(__name__)

# PostgreSQL type limits
_INT16_MIN, _INT16_MAX = -(2**15), (2**15) - 1
_INT32_MIN, _INT32_MAX = -(2**31), (2**31) - 1
_INT64_MIN, _INT64_MAX = -(2**63), (2**63) - 1


def _safe_int(value, min_val: int, max_val: int) -> Optional[int]:
    """Safely coerce a value to an integer within [min_val, max_val], or return None."""
    try:
        if value is None or value == '':
            return None
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if pd.isna(value):
            return None
        # bool before int — Python bool is a subclass of int
        if isinstance(value, bool):
            return None

        if isinstance(value, (int, float)):
            int_val = int(value)
            return int_val if min_val <= int_val <= max_val else None

        str_value = str(value).strip()
        if not str_value:
            return None

        # Try int first to avoid float precision loss on large numeric strings
        try:
            int_val = int(str_value)
            return int_val if min_val <= int_val <= max_val else None
        except ValueError:
            pass

        parsed = float(str_value)
        if not math.isfinite(parsed):
            return None
        int_val = int(parsed)
        return int_val if min_val <= int_val <= max_val else None
    except (ValueError, TypeError, OverflowError, ArithmeticError):
        return None


def _safe_str(value, max_length: Optional[int] = None) -> Optional[str]:
    """Safely coerce a value to a string, truncating if max_length is set."""
    try:
        if value is None:
            return None
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if pd.isna(value):
            return None
        s = str(value)
        if max_length is not None and len(s) > max_length:
            s = s[:max_length]
        return s
    except (ValueError, TypeError):
        return None


def _safe_bool(value) -> Optional[bool]:
    """Safely coerce a value to a boolean, handling string representations correctly."""
    try:
        if value is None:
            return None
        if pd.isna(value):
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ('true', '1', 'yes'):
                return True
            if lowered in ('false', '0', 'no', ''):
                return False
            return None  # Unrecognised string — don't guess
        return bool(value)
    except (ValueError, TypeError):
        return None


def _safe_datetime(value) -> Optional[datetime]:
    """Safely coerce a value to a datetime."""
    try:
        if value is None:
            return None
        if pd.isna(value):
            return None
        if isinstance(value, datetime):
            return value
        if isinstance(value, pd.Timestamp):
            return value.to_pydatetime()
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            return pd.to_datetime(stripped).to_pydatetime()
        return None
    except (ValueError, TypeError, OverflowError):
        return None


def _build_column_type_map(model_class) -> Dict[str, Any]:
    """
    Build a mapping of column_name -> SQLAlchemy TypeEngine instance for a model.
    """
    mapper = sa_inspect(model_class)
    return {col.key: col.type for col in mapper.columns}


# Cache column types once at module level to avoid per-field introspection
_COMMENT_COLUMN_TYPES: Optional[Dict[str, Any]] = None


def _get_comment_column_types() -> Dict[str, Any]:
    global _COMMENT_COLUMN_TYPES
    if _COMMENT_COLUMN_TYPES is None:
        _COMMENT_COLUMN_TYPES = _build_column_type_map(Comment)
    return _COMMENT_COLUMN_TYPES


def sanitize_for_postgres(column_name: str, value):
    """
    Sanitize a value so it is safe to insert into the given Comment column.

    Inspects the SQLAlchemy column type and coerces/clamps/truncates accordingly.
    Returns None for any value that cannot be safely stored.
    """
    try:
        col_types = _get_comment_column_types()
        col_type = col_types.get(column_name)
        if col_type is None:
            return value  # Unknown column, pass through

        # Integer types (check SmallInteger/BigInteger before Integer — they are subclasses)
        if isinstance(col_type, BigInteger):
            return _safe_int(value, _INT64_MIN, _INT64_MAX)
        if isinstance(col_type, SmallInteger):
            return _safe_int(value, _INT16_MIN, _INT16_MAX)
        if isinstance(col_type, Integer):
            return _safe_int(value, _INT32_MIN, _INT32_MAX)

        # String with length limit
        if isinstance(col_type, String) and not isinstance(col_type, Text):
            return _safe_str(value, max_length=col_type.length)

        # Unbounded text
        if isinstance(col_type, Text):
            return _safe_str(value)

        # Boolean
        if isinstance(col_type, Boolean):
            return _safe_bool(value)

        # DateTime
        if isinstance(col_type, DateTime):
            return _safe_datetime(value)

        # JSON / UUID — pass through
        if isinstance(col_type, (JSON, PG_UUID)):
            return value

        return value
    except Exception as exc:
        logger.warning(
            "sanitize_for_postgres failed for column=%s value=%r: %s", column_name, value, exc
        )
        return None


class CommentRepository(BaseRepository[Comment]):
    """Repository for Comment model with batch operations."""

    async def create_from_dataframe_batch(
        self,
        df_batch: pd.DataFrame,
        dataset_id: Optional[UUID] = None,
        session: Optional[AsyncSession] = None,
        start_row_number: int = 1
    ) -> List[Comment]:
        """
        Create multiple Comment records from a DataFrame batch with validation.

        Args:
            df_batch: DataFrame containing classification results
            dataset_id: UUID of the dataset to associate comments with
            session: Optional database session
            start_row_number: Starting row number (default 1, excluding header row)

        Returns:
            List of created Comment objects (includes both valid and invalid records)
        """
        comments = []
        parse_skipped = 0

        for idx, (_, row) in enumerate(df_batch.iterrows()):
            try:
                # Validate the row and collect errors
                validation_errors = self._validate_row(row)

                # Parse JSON fields safely
                category_classification = self._parse_json_field(row.get('category_classification'))
                product_classification = self._parse_json_field(row.get('product_classification'))
                sentiment_classification = self._parse_json_field(row.get('sentiment_classification'))

                # Ensure main_sentiment is always populated from sentiment_scores if missing
                sentiment_classification = self._ensure_main_sentiment(sentiment_classification)

                # Handle datetime conversion with error tracking
                comment_date, date_error = self._parse_datetime_with_error(row.get('comment_date'))
                if date_error:
                    validation_errors.append(date_error)

                # Set error flags based on all validation errors
                has_error = len(validation_errors) > 0
                error_message = "; ".join(validation_errors) if validation_errors else None

                # Parse brand_name (can be comma-separated like "SC,DBS" or single value "SC")
                brand_name = self._parse_brand_name(row.get('brand_name'))

                # Sanitize every field against its PostgreSQL column type
                comment = Comment(
                    original_post_title=sanitize_for_postgres('original_post_title', row.get('original_post_title')),
                    original_sentiment=sanitize_for_postgres('original_sentiment', row.get('original_sentiment')),
                    comment_message=sanitize_for_postgres('comment_message', row.get('comment_message')),
                    commenter_name=sanitize_for_postgres('commenter_name', row.get('commenter_name')),
                    comment_date=comment_date,  # Already parsed by _parse_datetime_with_error
                    comment_id=sanitize_for_postgres('comment_id', row.get('comment_id')),
                    country=sanitize_for_postgres('country', row.get('country')),
                    brand_name=brand_name,  # Already parsed by _parse_brand_name (JSON)
                    category_classification=category_classification,  # Already parsed (JSON)
                    chunk=sanitize_for_postgres('chunk', row.get('chunk')),
                    product_classification=product_classification,  # Already parsed (JSON)
                    sentiment_classification=sentiment_classification,  # Already parsed (JSON)
                    dataset_id=dataset_id,
                    uid=sanitize_for_postgres('uid', row.get('uid')),
                    row_number=sanitize_for_postgres('row_number', start_row_number + idx),
                    has_error=has_error,
                    error_message=sanitize_for_postgres('error_message', error_message)
                )

                comments.append(comment)

            except Exception as e:
                row_num = start_row_number + idx
                uid = row.get('uid', 'unknown')
                logger.warning("Parse error at row %d (uid=%s): %s", row_num, uid, e)
                parse_skipped += 1
                continue

        if parse_skipped > 0:
            logger.info("Parsing complete: %d parsed, %d skipped", len(comments), parse_skipped)

        if not comments:
            return []

        # Use the session from parent class or provided session
        db_session = session if session is not None else self.session

        # Try bulk insert first; if it fails, fall back to one-by-one
        try:
            db_session.add_all(comments)
            await db_session.commit()
        except Exception as bulk_err:
            logger.warning("Bulk insert failed (%s), falling back to row-by-row insert", bulk_err)
            await db_session.rollback()

            saved_comments = []
            insert_skipped = 0
            for comment in comments:
                try:
                    db_session.add(comment)
                    await db_session.commit()
                    await db_session.refresh(comment)
                    saved_comments.append(comment)
                except Exception as row_err:
                    await db_session.rollback()
                    logger.warning(
                        "Insert error at row %s (uid=%s): %s",
                        comment.row_number, comment.uid, row_err
                    )
                    insert_skipped += 1

            logger.info(
                "Row-by-row insert complete: %d saved, %d insert errors, %d parse errors",
                len(saved_comments), insert_skipped, parse_skipped
            )
            return saved_comments

        return comments

    def _validate_row(self, row: pd.Series) -> List[str]:
        """
        Validate a row and return list of validation errors.

        Required fields: uid, comment_message, comment_date, brand_name

        Args:
            row: DataFrame row to validate

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        # Check required fields
        uid = row.get('uid')
        if pd.isna(uid) or uid is None or str(uid).strip() == '':
            errors.append("uid is missing")

        comment_message = row.get('comment_message')
        if pd.isna(comment_message) or comment_message is None or str(comment_message).strip() == '':
            errors.append("comment_message is missing")

        comment_date = row.get('comment_date')
        if pd.isna(comment_date) or comment_date is None or str(comment_date).strip() == '':
            errors.append("comment_date is missing")

        brand_name = row.get('brand_name')
        if pd.isna(brand_name) or brand_name is None or str(brand_name).strip() == '':
            errors.append("brand_name is missing")

        return errors

    def _parse_datetime_with_error(self, value) -> tuple[Optional[datetime], Optional[str]]:
        """
        Parse datetime field with error handling, returning both value and error message.

        Args:
            value: Value to parse

        Returns:
            Tuple of (parsed_datetime, error_message)
        """
        if pd.isna(value) or value is None:
            return None, None

        if isinstance(value, datetime):
            return value, None

        if isinstance(value, pd.Timestamp):
            return value.to_pydatetime(), None

        if isinstance(value, str):
            value_str = str(value).strip()
            if not value_str:
                return None, None
            try:
                # Try to parse string datetime
                return pd.to_datetime(value).to_pydatetime(), None
            except (ValueError, TypeError) as e:
                return None, f"Invalid date format for comment_date: '{value}'"

        return None, f"Unknown date type for comment_date: {type(value).__name__}"

    async def get_validation_summary(self, dataset_id: UUID) -> dict:
        """
        Get validation summary for a dataset.

        Args:
            dataset_id: UUID of the dataset

        Returns:
            Dictionary with validation statistics and error breakdown
        """
        from sqlalchemy import func

        # Get total count
        total_query = select(func.count(Comment.id)).filter(Comment.dataset_id == dataset_id)
        total_result = await self.session.execute(total_query)
        total_count = total_result.scalar() or 0

        # Get error count
        error_query = select(func.count(Comment.id)).filter(
            Comment.dataset_id == dataset_id,
            Comment.has_error == True
        )
        error_result = await self.session.execute(error_query)
        error_count = error_result.scalar() or 0

        # Get error breakdown by analyzing error_message patterns
        error_breakdown = {}
        if error_count > 0:
            error_comments_query = select(Comment.error_message).filter(
                Comment.dataset_id == dataset_id,
                Comment.has_error == True,
                Comment.error_message.isnot(None)
            )
            error_comments_result = await self.session.execute(error_comments_query)
            error_messages = error_comments_result.scalars().all()

            # Parse error messages to get breakdown
            for msg in error_messages:
                if msg:
                    # Split by semicolon to get individual errors
                    individual_errors = [e.strip() for e in msg.split(';')]
                    for error in individual_errors:
                        if error:
                            error_breakdown[error] = error_breakdown.get(error, 0) + 1

        valid_count = total_count - error_count

        return {
            'total_records': total_count,
            'valid_records': valid_count,
            'invalid_records': error_count,
            'validation_rate': f"{(valid_count / total_count * 100):.1f}%" if total_count > 0 else "0%",
            'error_breakdown': error_breakdown
        }

    async def get_invalid_records(
        self,
        dataset_id: UUID,
        limit: int = 100,
        offset: int = 0
    ) -> dict:
        """
        Get invalid records for a dataset.

        Args:
            dataset_id: UUID of the dataset
            limit: Maximum number of records to return
            offset: Number of records to skip

        Returns:
            Dictionary with invalid records and pagination info
        """
        from sqlalchemy import func

        # Get total count of invalid records
        count_query = select(func.count(Comment.id)).filter(
            Comment.dataset_id == dataset_id,
            Comment.has_error == True
        )
        count_result = await self.session.execute(count_query)
        total_count = count_result.scalar() or 0

        # Get invalid records with pagination, ordered by row_number
        records_query = select(Comment).filter(
            Comment.dataset_id == dataset_id,
            Comment.has_error == True
        ).order_by(Comment.row_number.asc()).offset(offset).limit(limit)

        records_result = await self.session.execute(records_query)
        invalid_comments = records_result.scalars().all()

        # Convert to list of dicts for JSON serialization
        records = []
        for comment in invalid_comments:
            records.append({
                'id': str(comment.id),
                'row_number': comment.row_number,
                'uid': comment.uid,
                'original_post_title': comment.original_post_title,
                'comment_message': comment.comment_message[:200] + '...' if comment.comment_message and len(comment.comment_message) > 200 else comment.comment_message,
                'commenter_name': comment.commenter_name,
                'comment_date': comment.comment_date.isoformat() if comment.comment_date else None,
                'brand_name': comment.brand_name,
                'country': comment.country,
                'error_message': comment.error_message,
                'created_at': comment.created_at.isoformat() if comment.created_at else None
            })

        return {
            'records': records,
            'total': total_count,
            'limit': limit,
            'offset': offset,
            'has_more': (offset + limit) < total_count
        }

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

    def _ensure_main_sentiment(self, data) -> Optional[dict]:
        """
        Ensure sentiment_classification has main_sentiment populated.
        If main_sentiment is missing, derive it from sentiment_scores.

        Args:
            data: Parsed sentiment classification (dict or list)

        Returns:
            Updated sentiment classification with main_sentiment guaranteed
        """
        if not data:
            return data

        allowed = ["Positive", "Neutral", "Negative"]

        # Handle array format
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    self._populate_main_sentiment(item, allowed)
            return data

        # Handle dict format
        if isinstance(data, dict):
            self._populate_main_sentiment(data, allowed)

        return data

    def _populate_main_sentiment(self, item: dict, allowed: list):
        """
        Populate main_sentiment in a single sentiment item if missing.

        Args:
            item: Single sentiment classification dict
            allowed: List of allowed sentiment values
        """
        if not isinstance(item, dict):
            return

        # Check if main_sentiment exists and is valid
        main_sentiment = item.get('main_sentiment')
        if isinstance(main_sentiment, str) and main_sentiment.strip() in allowed:
            return  # Already valid

        # Derive from sentiment_scores
        sentiment_scores = item.get('sentiment_scores')
        if isinstance(sentiment_scores, dict) and sentiment_scores:
            # Get the sentiment with the highest score
            max_sentiment = max(sentiment_scores, key=lambda k: sentiment_scores.get(k, 0))
            if max_sentiment in allowed:
                item['main_sentiment'] = max_sentiment

    def _parse_brand_name(self, value) -> Optional[List[str]]:
        """
        Parse brand_name field from comma-separated string to array.

        Examples:
            "SC,DBS" -> ["SC", "DBS"]
            "SC" -> ["SC"]
            "SC,HSBC,DBS" -> ["SC", "HSBC", "DBS"]
            "SC or Standard Chartered" -> ["SC or Standard Chartered"]

        Args:
            value: Brand name value from DataFrame (can be string or None)

        Returns:
            List of brand names or None if empty
        """
        if pd.isna(value) or value is None or value == '':
            return None

        # Convert to string if not already
        brand_str = str(value).strip()

        if not brand_str:
            return None

        # Split by comma and clean up whitespace
        brands = [brand.strip() for brand in brand_str.split(',')]

        # Filter out empty strings
        brands = [brand for brand in brands if brand]

        return brands if brands else None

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

    async def get_by_dataset_id(self, dataset_id: UUID) -> List[Comment]:
        """
        Get all valid (non-error) comments for a dataset, ordered by comment_date.

        Args:
            dataset_id: UUID of the dataset

        Returns:
            List of Comment objects without errors
        """
        query = select(Comment).filter(
            Comment.dataset_id == dataset_id,
            Comment.has_error.is_(False)
        ).order_by(Comment.comment_date.asc())
        result = await self.session.execute(query)
        return result.scalars().all()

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

    async def get_all_filter_options(self) -> dict:
        """
        Get unique filter values across all datasets.

        Extracts unique sentiments, categories, products, and brands from all
        comments in the system.

        Returns:
            Dictionary with keys: sentiments, categories, products, brands (sorted lists)
        """
        from sqlalchemy import text

        categories_set = set()
        products_set = set()
        brands_set = set()
        sentiments_set = set()

        try:
            # Extract unique sentiment values using PostgreSQL JSON functions
            # Handle both array format [{"main_sentiment": "..."}] and object format {"main_sentiment": "..."}
            sentiment_query = text("""
                SELECT DISTINCT main_sentiment FROM (
                    -- Array format
                    SELECT elem->>'main_sentiment' as main_sentiment
                    FROM comments,
                         jsonb_array_elements(sentiment_classification::jsonb) as elem
                    WHERE sentiment_classification IS NOT NULL
                      AND jsonb_typeof(sentiment_classification::jsonb) = 'array'
                      AND elem->>'main_sentiment' IS NOT NULL
                      AND elem->>'main_sentiment' != ''
                    UNION
                    -- Object format
                    SELECT sentiment_classification->>'main_sentiment' as main_sentiment
                    FROM comments
                    WHERE sentiment_classification IS NOT NULL
                      AND jsonb_typeof(sentiment_classification::jsonb) = 'object'
                      AND sentiment_classification->>'main_sentiment' IS NOT NULL
                      AND sentiment_classification->>'main_sentiment' != ''
                ) combined
            """)
            result = await self.session.execute(sentiment_query)
            for row in result:
                if row.main_sentiment:
                    sentiments_set.add(row.main_sentiment.strip())

            # Extract unique category names using PostgreSQL JSON functions
            # Handle both array format [{"category_name": "..."}] and object format {"category_name": "..."}
            category_query = text("""
                SELECT DISTINCT category_name FROM (
                    -- Array format
                    SELECT elem->>'category_name' as category_name
                    FROM comments,
                         jsonb_array_elements(category_classification::jsonb) as elem
                    WHERE category_classification IS NOT NULL
                      AND jsonb_typeof(category_classification::jsonb) = 'array'
                      AND elem->>'category_name' IS NOT NULL
                      AND elem->>'category_name' != ''
                      AND elem->>'category_name' !~ '^[0-9]+$'
                    UNION
                    -- Object format
                    SELECT category_classification->>'category_name' as category_name
                    FROM comments
                    WHERE category_classification IS NOT NULL
                      AND jsonb_typeof(category_classification::jsonb) = 'object'
                      AND category_classification->>'category_name' IS NOT NULL
                      AND category_classification->>'category_name' != ''
                      AND category_classification->>'category_name' !~ '^[0-9]+$'
                ) combined
            """)
            result = await self.session.execute(category_query)
            for row in result:
                if row.category_name:
                    categories_set.add(row.category_name.strip())

            # Extract unique product names using PostgreSQL JSON functions
            # Handle both array format [{"product_name": "..."}] and object format {"product_name": "..."}
            product_query = text("""
                SELECT DISTINCT product_name FROM (
                    -- Array format
                    SELECT elem->>'product_name' as product_name
                    FROM comments,
                         jsonb_array_elements(product_classification::jsonb) as elem
                    WHERE product_classification IS NOT NULL
                      AND jsonb_typeof(product_classification::jsonb) = 'array'
                      AND elem->>'product_name' IS NOT NULL
                      AND elem->>'product_name' != ''
                      AND elem->>'product_name' != 'None'
                    UNION
                    -- Object format
                    SELECT product_classification->>'product_name' as product_name
                    FROM comments
                    WHERE product_classification IS NOT NULL
                      AND jsonb_typeof(product_classification::jsonb) = 'object'
                      AND product_classification->>'product_name' IS NOT NULL
                      AND product_classification->>'product_name' != ''
                      AND product_classification->>'product_name' != 'None'
                ) combined
            """)
            result = await self.session.execute(product_query)
            for row in result:
                if row.product_name:
                    products_set.add(row.product_name.strip())

            # Extract unique brands - brand_name is stored as JSON array
            brand_query = text("""
                SELECT DISTINCT jsonb_array_elements_text(brand_name::jsonb) as brand
                FROM comments
                WHERE brand_name IS NOT NULL
                  AND brand_name::text != 'null'
                  AND brand_name::text != '[]'
            """)
            result = await self.session.execute(brand_query)
            for row in result:
                if row.brand and row.brand.strip():
                    brands_set.add(row.brand.strip())

        except Exception as e:
            print(f"⚠️ Error in optimized filter query, falling back to limited scan: {e}")
            # Rollback the failed transaction before fallback
            await self.session.rollback()
            # Fallback: Query only required columns with LIMIT to prevent OOM
            query = select(
                Comment.sentiment_classification,
                Comment.category_classification,
                Comment.product_classification,
                Comment.brand_name
            ).limit(10000)
            result = await self.session.execute(query)

            for row in result:
                if row.sentiment_classification:
                    sentiment = self._extract_main_sentiment(row.sentiment_classification)
                    if sentiment:
                        sentiments_set.add(sentiment)

                if row.category_classification:
                    category = self._extract_category_name(row.category_classification)
                    if category:
                        categories_set.add(category)

                if row.product_classification:
                    products = self._extract_product_names(row.product_classification)
                    if products:
                        products_set.update(products)

                if row.brand_name:
                    if isinstance(row.brand_name, list):
                        brands_set.update(row.brand_name)
                    elif isinstance(row.brand_name, str):
                        brands = [b.strip() for b in row.brand_name.split(',') if b.strip()]
                        brands_set.update(brands)

        return {
            'sentiments': sorted(list(sentiments_set)),
            'categories': sorted(list(categories_set)),
            'products': sorted(list(products_set)),
            'brands': sorted(list(brands_set))
        }

    def _extract_category_name(self, data: dict) -> Optional[str]:
        """
        Extract category name from category_classification JSON.
        Adapted from POC app_core.py:extract_category_name()

        Input is already a Python dict/list (not JSON string).

        Args:
            data: Category classification data (dict or list)

        Returns:
            Category name string or None
        """
        if not data:
            return None

        # Handle array format [{"category_name": "..."}]
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    cat_name = item.get('category_name')
                    if isinstance(cat_name, str) and cat_name.strip():
                        if not cat_name.strip().isdigit():
                            return cat_name.strip()
            return None

        # Handle object format {"category_name": "..."}
        elif isinstance(data, dict):
            cat_name = data.get('category_name')
            if isinstance(cat_name, str) and cat_name.strip():
                if not cat_name.strip().isdigit():
                    return cat_name.strip()

        return None

    def _extract_product_names(self, data: dict) -> Optional[List[str]]:
        """
        Extract product names from product_classification JSON.
        Adapted from POC app_core.py:extract_product_name()

        Input is already a Python dict/list (not JSON string).

        Args:
            data: Product classification data (dict or list)

        Returns:
            List of product names or None
        """
        if not data:
            return None

        product_names = []

        # Handle array format [{"product_name": "..."}]
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    prod_name = item.get('product_name')
                    if isinstance(prod_name, str) and prod_name.strip():
                        if not prod_name.strip().isdigit():
                            product_names.append(prod_name.strip())

        # Handle object format {"product_name": "..."}
        elif isinstance(data, dict):
            prod_name = data.get('product_name')
            if isinstance(prod_name, str) and prod_name.strip():
                if not prod_name.strip().isdigit():
                    product_names.append(prod_name.strip())

        return product_names if product_names else None

    def _parse_date(self, date_value: Union[str, datetime, None]) -> Optional[datetime]:
        """Parse date from string or datetime object."""
        if date_value is None:
            return None
        if isinstance(date_value, datetime):
            return date_value
        if isinstance(date_value, str):
            try:
                # Try ISO format first (2025-12-22T00:00:00)
                if 'T' in date_value:
                    return datetime.fromisoformat(date_value.replace('Z', '+00:00'))
                # Try date only format (2025-12-22)
                return datetime.strptime(date_value, '%Y-%m-%d')
            except (ValueError, TypeError):
                return None
        return None

    async def filter_comments(
        self,
        sentiments: Optional[List[str]] = None,
        categories: Optional[List[str]] = None,
        products: Optional[List[str]] = None,
        brands: Optional[List[str]] = None,
        datasets: Optional[List[str]] = None,
        start_date: Optional[Union[str, datetime]] = None,
        end_date: Optional[Union[str, datetime]] = None
    ) -> List[Comment]:
        """
        Filter comments based on provided criteria.
        Matches POC filter_dataset_complete logic adapted for PostgreSQL.

        Args:
            sentiments: List of sentiment values to filter by (e.g., ['positive', 'negative'])
            categories: List of category names to filter by
            products: List of product names to filter by
            brands: List of brand names to filter by
            datasets: List of dataset names to filter by
            start_date: Filter comments from this date (inclusive)
            end_date: Filter comments until this date (inclusive, end of day)

        Returns:
            List of filtered Comment objects
        """
        from sqlalchemy import text

        # Parse dates
        parsed_start_date = self._parse_date(start_date)
        parsed_end_date = self._parse_date(end_date)

        # Adjust end_date to end of day (23:59:59) for inclusive filtering
        if parsed_end_date:
            if parsed_end_date.hour == 0 and parsed_end_date.minute == 0 and parsed_end_date.second == 0:
                parsed_end_date = parsed_end_date.replace(hour=23, minute=59, second=59)

        print(f"📅 Date filter: start_date={parsed_start_date}, end_date={parsed_end_date}")
        print(f"📊 Other filters: datasets={datasets}, brands={brands}, sentiments={sentiments}")
        print(f"📊 Category/Product filters: categories={categories}, products={products}")

        # Build SQL query with ALL filters applied in database (no Python filtering)
        where_conditions = ["c.has_error = false"]
        params = {}

        # Dataset filter (join with datasets table)
        if datasets:
            where_conditions.append("d.name = ANY(:datasets)")
            params['datasets'] = datasets

        # Date range filters
        if parsed_start_date:
            where_conditions.append("c.comment_date >= :start_date")
            params['start_date'] = parsed_start_date
        if parsed_end_date:
            where_conditions.append("c.comment_date <= :end_date")
            params['end_date'] = parsed_end_date

        # Brand filter - check if any brand in filter matches any brand in comment's JSONB array
        if brands:
            where_conditions.append("c.brand_name::jsonb ?| :brands")
            params['brands'] = brands

        # Sentiment filter - extract main_sentiment from JSON (handles both array and object format)
        if sentiments:
            # Capitalize first letter to match stored values (Positive, Negative, Neutral)
            capitalized_sentiments = [s.capitalize() for s in sentiments]
            where_conditions.append("""
                (COALESCE(
                    c.sentiment_classification->0->>'main_sentiment',
                    c.sentiment_classification->>'main_sentiment'
                ) = ANY(:sentiments))
            """)
            params['sentiments'] = capitalized_sentiments

        # Category filter - check if any category in the JSON array matches
        # Handle both array format [{"category_name": "..."}] and object format {"category_name": "..."}
        if categories:
            where_conditions.append("""
                (
                    (jsonb_typeof(c.category_classification::jsonb) = 'array' AND EXISTS (
                        SELECT 1 FROM jsonb_array_elements(c.category_classification::jsonb) as cat
                        WHERE cat->>'category_name' = ANY(:categories)
                    ))
                    OR
                    (jsonb_typeof(c.category_classification::jsonb) = 'object' AND
                        c.category_classification->>'category_name' = ANY(:categories))
                )
            """)
            params['categories'] = categories

        # Product filter - check if any product in the JSON array matches
        # Handle both array format [{"product_name": "..."}] and object format {"product_name": "..."}
        if products:
            where_conditions.append("""
                (
                    (jsonb_typeof(c.product_classification::jsonb) = 'array' AND EXISTS (
                        SELECT 1 FROM jsonb_array_elements(c.product_classification::jsonb) as prod
                        WHERE prod->>'product_name' = ANY(:products)
                    ))
                    OR
                    (jsonb_typeof(c.product_classification::jsonb) = 'object' AND
                        c.product_classification->>'product_name' = ANY(:products))
                )
            """)
            params['products'] = products

        where_clause = " AND ".join(where_conditions)

        # Build full query - select all comment columns
        query = text(f"""
            SELECT c.id, c.dataset_id, c.uid, c.original_post_title, c.original_sentiment,
                   c.comment_message, c.commenter_name, c.comment_date, c.comment_id,
                   c.country, c.brand_name, c.category_classification, c.chunk,
                   c.product_classification, c.sentiment_classification, c.row_number,
                   c.has_error, c.error_message, c.created_at, c.updated_at
            FROM comments c
            LEFT JOIN datasets d ON c.dataset_id = d.id
            WHERE {where_clause}
        """)

        print(f"🔍 Executing optimized SQL query with all filters...")
        result = await self.session.execute(query, params)
        rows = result.fetchall()

        # Convert raw rows to Comment objects
        comments = []
        for row in rows:
            comment = Comment(
                id=row[0],
                dataset_id=row[1],
                uid=row[2],
                original_post_title=row[3],
                original_sentiment=row[4],
                comment_message=row[5],
                commenter_name=row[6],
                comment_date=row[7],
                comment_id=row[8],
                country=row[9],
                brand_name=row[10],
                category_classification=row[11],
                chunk=row[12],
                product_classification=row[13],
                sentiment_classification=row[14],
                row_number=row[15],
                has_error=row[16],
                error_message=row[17],
                created_at=row[18],
                updated_at=row[19]
            )
            comments.append(comment)

        print(f"📊 SQL filter result: {len(comments)} comments (all filters applied in database)")

        return comments

    def _extract_main_sentiment(self, data: dict) -> Optional[str]:
        """
        Extract main sentiment from sentiment_classification JSON.
        Matches POC logic from app_core.py

        Args:
            data: Sentiment classification data (dict or list)

        Returns:
            Sentiment string (Positive/Neutral/Negative) or None
        """
        if not data:
            return None

        # Handle array format
        if isinstance(data, list) and len(data) > 0:
            data = data[0]

        # Extract main_sentiment from dict
        if isinstance(data, dict):
            main_sentiment = data.get('main_sentiment')
            if isinstance(main_sentiment, str):
                allowed = ["Positive", "Neutral", "Negative"]
                if main_sentiment.strip() in allowed:
                    return main_sentiment.strip()

        return None

    async def generate_sentiment_chart_data(
        self,
        comments: List[Comment]
    ) -> dict:
        """
        Generate sentiment distribution chart data.
        Matches POC generate_sentiment_chart_data logic.

        Args:
            comments: List of Comment objects to analyze

        Returns:
            Dictionary with labels, data, colors, and total
        """
        if not comments:
            return {'labels': [], 'data': [], 'colors': [], 'total': 0}

        # Extract sentiments and count them
        sentiment_counts = {}
        for comment in comments:
            if comment.sentiment_classification:
                sentiment = self._extract_main_sentiment(comment.sentiment_classification)
                if sentiment:
                    sentiment_counts[sentiment] = sentiment_counts.get(sentiment, 0) + 1

        if not sentiment_counts:
            return {'labels': [], 'data': [], 'colors': [], 'total': 0}

        total_sentiments = sum(sentiment_counts.values())

        # Color mapping for sentiments (matching POC)
        sentiment_color_map = {
            'Positive': '#28a745',
            'Negative': '#dc3545',
            'Neutral': '#ffc107'
        }

        # Create labels with percentages
        labels = [f"{label} ({count/total_sentiments:.2%})" for label, count in sentiment_counts.items()]
        data = list(sentiment_counts.values())
        colors = [sentiment_color_map.get(label, '#6c757d') for label in sentiment_counts.keys()]

        return {
            'labels': labels,
            'data': data,
            'colors': colors,
            'total': total_sentiments
        }

    async def generate_category_chart_data(
        self,
        comments: List[Comment],
        top_n: int = 10
    ) -> dict:
        """
        Generate top categories chart data.
        Matches POC generate_category_chart_data logic.

        Args:
            comments: List of Comment objects to analyze
            top_n: Number of top categories to return

        Returns:
            Dictionary with labels, data, colors, and total
        """
        if not comments:
            return {'labels': [], 'data': [], 'colors': [], 'total': 0}

        # Extract categories and count them
        category_counts = {}
        for comment in comments:
            if comment.category_classification:
                category = self._extract_category_name(comment.category_classification)
                if category:
                    category_counts[category] = category_counts.get(category, 0) + 1

        if not category_counts:
            return {'labels': [], 'data': [], 'colors': [], 'total': 0}

        # Get top N categories
        sorted_categories = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
        total_categories = sum(count for _, count in sorted_categories)

        # Color palette for categories (matching POC)
        color_palette = ['#007bff', '#6610f2', '#6f42c1', '#e83e8c', '#fd7e14',
                        '#20c997', '#17a2b8', '#ffc107', '#dc3545', '#343a40']

        # Create labels with percentages
        labels = [f"{category} ({count/total_categories:.2%})" for category, count in sorted_categories]
        data = [count for _, count in sorted_categories]
        colors = color_palette[:len(labels)]

        return {
            'labels': labels,
            'data': data,
            'colors': colors,
            'total': total_categories
        }

    async def generate_product_chart_data(
        self,
        comments: List[Comment],
        top_n: int = 10
    ) -> dict:
        """
        Generate top products chart data.
        Matches POC generate_product_chart_data logic.

        Args:
            comments: List of Comment objects to analyze
            top_n: Number of top products to return

        Returns:
            Dictionary with labels, data, colors, and total
        """
        if not comments:
            return {'labels': [], 'data': [], 'colors': [], 'total': 0}

        # Extract products and count them (products can be lists)
        product_counts = {}
        for comment in comments:
            if comment.product_classification:
                products = self._extract_product_names(comment.product_classification)
                if products:
                    for product in products:
                        product_counts[product] = product_counts.get(product, 0) + 1

        if not product_counts:
            return {'labels': [], 'data': [], 'colors': [], 'total': 0}

        # Get top N products
        sorted_products = sorted(product_counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
        total_products = sum(count for _, count in sorted_products)

        # Color palette for products (matching POC - reversed palette)
        color_palette = ['#17a2b8', '#20c997', '#fd7e14', '#e83e8c', '#6f42c1',
                        '#6610f2', '#007bff', '#ffc107', '#dc3545', '#343a40']

        # Create labels with percentages
        labels = [f"{product} ({count/total_products:.2%})" for product, count in sorted_products]
        data = [count for _, count in sorted_products]
        colors = color_palette[:len(labels)]

        return {
            'labels': labels,
            'data': data,
            'colors': colors,
            'total': total_products
        }

    async def generate_charts_optimized(
        self,
        filters: dict = None
    ) -> dict:
        """
        Generate all chart data using optimized SQL queries.
        Does NOT load all comments into memory - uses SQL aggregation.

        Args:
            filters: Optional dict with sentiments, categories, products, brands, datasets, start_date, end_date

        Returns:
            Dictionary with sentiment_data, category_data, product_data, total_rows
        """
        from sqlalchemy import text

        # Parse and adjust dates for inclusive filtering
        end_date = self._parse_date(filters.get('end_date')) if filters else None
        if end_date and isinstance(end_date, datetime) and end_date.hour == 0 and end_date.minute == 0 and end_date.second == 0:
            # Adjust to end of day (23:59:59) for inclusive filtering
            end_date = end_date.replace(hour=23, minute=59, second=59)

        start_date = self._parse_date(filters.get('start_date')) if filters else None

        # Build WHERE clause for filters
        where_conditions = ["1=1"]
        params = {}

        if filters:
            if filters.get('datasets'):
                where_conditions.append("d.name = ANY(:datasets)")
                params['datasets'] = filters['datasets']
            if filters.get('brands'):
                where_conditions.append("c.brand_name::jsonb ?| :brands")
                params['brands'] = filters['brands']
            if filters.get('sentiments'):
                # Filter by sentiment - handle both array and object JSON formats
                # Capitalize first letter to match stored values (Positive, Negative, Neutral)
                capitalized_sentiments = [s.capitalize() for s in filters['sentiments']]
                where_conditions.append("""
                    (COALESCE(
                        c.sentiment_classification->0->>'main_sentiment',
                        c.sentiment_classification->>'main_sentiment'
                    ) = ANY(:sentiments))
                """)
                params['sentiments'] = capitalized_sentiments
            if filters.get('categories'):
                # Filter by category - check if any category in the array matches
                # Handle both array format [{"category_name": "..."}] and object format {"category_name": "..."}
                where_conditions.append("""
                    (
                        (jsonb_typeof(c.category_classification::jsonb) = 'array' AND EXISTS (
                            SELECT 1 FROM jsonb_array_elements(c.category_classification::jsonb) as cat
                            WHERE cat->>'category_name' = ANY(:categories)
                        ))
                        OR
                        (jsonb_typeof(c.category_classification::jsonb) = 'object' AND
                            c.category_classification->>'category_name' = ANY(:categories))
                    )
                """)
                params['categories'] = filters['categories']
            if filters.get('products'):
                # Filter by product - check if any product in the array matches
                # Handle both array format [{"product_name": "..."}] and object format {"product_name": "..."}
                where_conditions.append("""
                    (
                        (jsonb_typeof(c.product_classification::jsonb) = 'array' AND EXISTS (
                            SELECT 1 FROM jsonb_array_elements(c.product_classification::jsonb) as prod
                            WHERE prod->>'product_name' = ANY(:products)
                        ))
                        OR
                        (jsonb_typeof(c.product_classification::jsonb) = 'object' AND
                            c.product_classification->>'product_name' = ANY(:products))
                    )
                """)
                params['products'] = filters['products']
            if filters.get('start_date'):
                where_conditions.append("c.comment_date >= :start_date")
                params['start_date'] = start_date
            if filters.get('end_date'):
                where_conditions.append("c.comment_date <= :end_date")
                params['end_date'] = end_date

        where_clause = " AND ".join(where_conditions)

        # Get total count
        count_query = text(f"""
            SELECT COUNT(*) as total
            FROM comments c
            LEFT JOIN datasets d ON c.dataset_id = d.id
            WHERE {where_clause}
        """)
        result = await self.session.execute(count_query, params)
        total_rows = result.scalar() or 0

        # Sentiment distribution
        sentiment_query = text(f"""
            SELECT
                COALESCE(
                    sentiment_classification->0->>'main_sentiment',
                    sentiment_classification->>'main_sentiment'
                ) as sentiment,
                COUNT(*) as count
            FROM comments c
            LEFT JOIN datasets d ON c.dataset_id = d.id
            WHERE {where_clause}
              AND sentiment_classification IS NOT NULL
            GROUP BY sentiment
            ORDER BY count DESC
        """)
        result = await self.session.execute(sentiment_query, params)
        sentiment_rows = result.fetchall()

        sentiment_color_map = {
            'Positive': '#28a745',
            'Negative': '#dc3545',
            'Neutral': '#ffc107'
        }
        total_sentiments = sum(row.count for row in sentiment_rows if row.sentiment)
        sentiment_data = {
            'labels': [f"{row.sentiment} ({row.count/total_sentiments:.2%})" for row in sentiment_rows if row.sentiment],
            'data': [row.count for row in sentiment_rows if row.sentiment],
            'colors': [sentiment_color_map.get(row.sentiment, '#6c757d') for row in sentiment_rows if row.sentiment],
            'total': total_sentiments
        }

        # Category distribution (top 10)
        # Handle both array format [{"category_name": "..."}] and object format {"category_name": "..."}
        category_query = text(f"""
            SELECT category, SUM(count) as count FROM (
                -- Array format: extract from jsonb_array_elements
                SELECT
                    elem->>'category_name' as category,
                    COUNT(*) as count
                FROM comments c
                LEFT JOIN datasets d ON c.dataset_id = d.id,
                jsonb_array_elements(c.category_classification::jsonb) as elem
                WHERE {where_clause}
                  AND c.category_classification IS NOT NULL
                  AND jsonb_typeof(c.category_classification::jsonb) = 'array'
                  AND elem->>'category_name' IS NOT NULL
                  AND elem->>'category_name' != ''
                GROUP BY elem->>'category_name'
                UNION ALL
                -- Object format: extract directly
                SELECT
                    c.category_classification->>'category_name' as category,
                    COUNT(*) as count
                FROM comments c
                LEFT JOIN datasets d ON c.dataset_id = d.id
                WHERE {where_clause}
                  AND c.category_classification IS NOT NULL
                  AND jsonb_typeof(c.category_classification::jsonb) = 'object'
                  AND c.category_classification->>'category_name' IS NOT NULL
                  AND c.category_classification->>'category_name' != ''
                GROUP BY c.category_classification->>'category_name'
            ) combined
            GROUP BY category
            ORDER BY count DESC
            LIMIT 10
        """)
        result = await self.session.execute(category_query, params)
        category_rows = result.fetchall()

        color_palette = ['#007bff', '#6610f2', '#6f42c1', '#e83e8c', '#fd7e14',
                        '#20c997', '#17a2b8', '#ffc107', '#dc3545', '#343a40']
        total_categories = sum(row.count for row in category_rows)
        category_data = {
            'labels': [f"{row.category} ({row.count/total_categories:.2%})" if total_categories > 0 else row.category for row in category_rows],
            'data': [row.count for row in category_rows],
            'colors': color_palette[:len(category_rows)],
            'total': total_categories
        }

        # Product distribution (top 10)
        # Handle both array format [{"product_name": "..."}] and object format {"product_name": "..."}
        product_query = text(f"""
            SELECT product, SUM(count) as count FROM (
                -- Array format: extract from jsonb_array_elements
                SELECT
                    elem->>'product_name' as product,
                    COUNT(*) as count
                FROM comments c
                LEFT JOIN datasets d ON c.dataset_id = d.id,
                jsonb_array_elements(c.product_classification::jsonb) as elem
                WHERE {where_clause}
                  AND c.product_classification IS NOT NULL
                  AND jsonb_typeof(c.product_classification::jsonb) = 'array'
                  AND elem->>'product_name' IS NOT NULL
                  AND elem->>'product_name' != ''
                  AND elem->>'product_name' != 'None'
                GROUP BY elem->>'product_name'
                UNION ALL
                -- Object format: extract directly
                SELECT
                    c.product_classification->>'product_name' as product,
                    COUNT(*) as count
                FROM comments c
                LEFT JOIN datasets d ON c.dataset_id = d.id
                WHERE {where_clause}
                  AND c.product_classification IS NOT NULL
                  AND jsonb_typeof(c.product_classification::jsonb) = 'object'
                  AND c.product_classification->>'product_name' IS NOT NULL
                  AND c.product_classification->>'product_name' != ''
                  AND c.product_classification->>'product_name' != 'None'
                GROUP BY c.product_classification->>'product_name'
            ) combined
            GROUP BY product
            ORDER BY count DESC
            LIMIT 10
        """)
        result = await self.session.execute(product_query, params)
        product_rows = result.fetchall()

        product_color_palette = ['#17a2b8', '#20c997', '#fd7e14', '#e83e8c', '#6f42c1',
                                '#6610f2', '#007bff', '#ffc107', '#dc3545', '#343a40']
        total_products = sum(row.count for row in product_rows)
        product_data = {
            'labels': [f"{row.product} ({row.count/total_products:.2%})" if total_products > 0 else row.product for row in product_rows],
            'data': [row.count for row in product_rows],
            'colors': product_color_palette[:len(product_rows)],
            'total': total_products
        }

        return {
            'sentiment_data': sentiment_data,
            'category_data': category_data,
            'product_data': product_data,
            'total_rows': total_rows
        }

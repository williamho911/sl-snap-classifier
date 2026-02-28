#!/usr/bin/env python3
"""
Database service for cmrs-classifier
Mirrors functionality from cmrs-poc/fastapi_server_utils.py

Supports both PostgreSQL (source of truth) and OpenSearch (read-optimized replica).
"""

import asyncio
import aiosqlite
import sqlite3
import json
import os
import random
import time
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

from core.config import config

# Database configuration
DB_PATH = "database/all_datasets.db"
UID_COLUMN = "uid"
SENTIMENT_COLUMN = "sentiment_classification"
CATEGORY_CLASSIFICATION_COLUMN = "category_classification"
PRODUCT_CLASSIFICATION_COLUMN = "product_classification"

# SQLite Helper Class (exact copy from cmrs-poc)
class AsyncSQLiteHelper:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._connection = None
        
    async def connect(self) -> aiosqlite.Connection:
        if self._connection is None:
            self._connection = await aiosqlite.connect(str(self.db_path))
            self._connection.row_factory = aiosqlite.Row
        return self._connection
    
    async def close(self):
        if self._connection:
            await self._connection.close()
            self._connection = None
    
    async def __aenter__(self):
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
    
    async def fetch_all_comments(self, table_name: str = "comments", 
                                limit: Optional[int] = None,
                                filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Fetch filtered comments from database"""
        connection = await self.connect()
        query = f"SELECT * FROM {table_name}"
        where_clauses = []
        
        if filters:
            # Handle datasets filtering first (most restrictive filter)
            if 'datasets' in filters and filters['datasets']:
                dataset_list = "', '".join(filters['datasets'])
                where_clauses.append(f"dataset_name IN ('{dataset_list}')")
            
            # Handle JSON filtering with error handling
            json_conditions = []
            
            # Handle brand filtering - brands are stored as JSON arrays like ["HSBC"]
            if 'brands' in filters and filters['brands']:
                brand_conditions = []
                for brand in filters['brands']:
                    # Use LIKE pattern matching to find brands within JSON arrays
                    brand_conditions.append(f"brand_name LIKE '%\"{brand}\"%'")
                if brand_conditions:
                    json_conditions.append(f"({' OR '.join(brand_conditions)})")
            
            # Handle sentiment filtering - use LIKE for simpler matching
            if 'sentiments' in filters and filters['sentiments']:
                sentiment_conditions = []
                for sentiment in filters['sentiments']:
                    sentiment_title = sentiment.title()
                    # Use simpler pattern matching without complex quote escaping
                    sentiment_conditions.append(f"sentiment_classification LIKE '%main_sentiment%{sentiment_title}%'")
                
                if sentiment_conditions:
                    json_conditions.append(f"({' OR '.join(sentiment_conditions)})")
            
            # Handle category filtering with JSON validation
            if 'categories' in filters and filters['categories']:
                category_conditions = []
                for category in filters['categories']:
                    # Use simpler pattern matching
                    category_conditions.append(f"category_classification LIKE '%category_name%{category}%'")
                if category_conditions:
                    json_conditions.append(f"({' OR '.join(category_conditions)})")
            
            # Handle product filtering with JSON validation  
            if 'products' in filters and filters['products']:
                product_conditions = []
                for product in filters['products']:
                    # Use simpler pattern matching
                    product_conditions.append(f"product_classification LIKE '%product_name%{product}%'")
                if product_conditions:
                    json_conditions.append(f"({' OR '.join(product_conditions)})")
            
            # Add JSON conditions with validation
            if json_conditions:
                # Add basic JSON validation to avoid malformed JSON errors
                valid_json_condition = "sentiment_classification IS NOT NULL AND category_classification IS NOT NULL AND product_classification IS NOT NULL"
                where_clauses.append(f"({valid_json_condition} AND {' AND '.join(json_conditions)})")
        
        if where_clauses:
            query += f" WHERE {' AND '.join(where_clauses)}"
        
        if limit:
            query += f" LIMIT {limit}"
        
        print(f"📝 Executing query: {query}")
        
        try:
            async with connection.execute(query) as cursor:
                rows = await cursor.fetchall()
                print(f"✅ Query returned {len(rows)} rows")
                return [dict(row) for row in rows]
                
        except Exception as e:
            print(f"❌ Query execution failed: {e}")
            raise e

async def fetch_comments_from_db(db_path: str, table_name: str = "comments",
                                limit: Optional[int] = None,
                                filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Quick function to fetch comments from database."""
    async with AsyncSQLiteHelper(db_path) as db:
        return await db.fetch_all_comments(table_name=table_name, limit=limit, filters=filters)


async def fetch_comments_from_opensearch(
    tenant_slug: str,
    filters: Optional[Dict[str, Any]] = None,
    max_rows: int = 50000
) -> List[Dict[str, Any]]:
    """
    Fetch comments from OpenSearch for AMA processing.
    This is the primary data source when OpenSearch is enabled.

    Falls back to PostgreSQL if OpenSearch is unavailable or returns no results.

    Args:
        tenant_slug: Tenant slug (e.g., 'acme-corp')
        filters: Dictionary with optional keys:
            - datasets: List of dataset names
            - brands: List of brand names
            - sentiments: List of sentiment values (Positive, Neutral, Negative)
            - categories: List of category names
            - products: List of product names
            - start_date: Start date for filtering
            - end_date: End date for filtering
        max_rows: Maximum number of rows to return

    Returns:
        List of comment dictionaries matching the format expected by AI processing
    """
    from core.services.opensearch_service import get_opensearch_service

    print(f"📊 [OPENSEARCH] Fetching comments for tenant '{tenant_slug}' with filters: {filters}")

    try:
        os_service = get_opensearch_service()

        # Check if index exists for this tenant
        if not os_service.index_exists(tenant_slug):
            print(f"⚠️ [OPENSEARCH] Index for tenant '{tenant_slug}' does not exist, falling back to PostgreSQL")
            return await fetch_comments_from_postgres(filters=filters, tenant_slug=tenant_slug)

        # Fetch from OpenSearch
        results = os_service.fetch_comments_for_ama(tenant_slug, filters, max_rows)

        if not results:
            print(f"⚠️ [OPENSEARCH] No results found, falling back to PostgreSQL")
            return await fetch_comments_from_postgres(filters=filters, tenant_slug=tenant_slug)

        print(f"✅ [OPENSEARCH] Found {len(results)} comments")
        return results

    except Exception as e:
        print(f"❌ [OPENSEARCH] Error fetching comments: {e}, falling back to PostgreSQL")
        return await fetch_comments_from_postgres(filters=filters, tenant_slug=tenant_slug)


async def fetch_comments_from_postgres(
    filters: Optional[Dict[str, Any]] = None,
    tenant_slug: str = "default",
) -> List[Dict[str, Any]]:
    """
    Fetch comments from PostgreSQL database using existing CommentRepository.

    This replaces the SQLite-based fetch_comments_from_db for production use.
    Uses the same filter format as the SQLite version for compatibility.

    Designed to work in Celery worker context (outside FastAPI request context).

    Args:
        filters: Dictionary with optional keys:
            - datasets: List of dataset names
            - brands: List of brand names
            - sentiments: List of sentiment values (Positive, Neutral, Negative)
            - categories: List of category names
            - products: List of product names
            - start_date: Start date for filtering (ISO format string or datetime)
            - end_date: End date for filtering (ISO format string or datetime)
        tenant_slug: Tenant identifier for data isolation

    Returns:
        List of comment dictionaries matching the format expected by AI processing
    """
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import sessionmaker
    from core.config import config
    from app.repositories.comment import CommentRepository
    from app.models.comment import Comment

    print(f"📊 [POSTGRES] Fetching comments with filters: {filters}")

    # Create a standalone async engine and session for Celery context
    # (not using the scoped session which depends on FastAPI context vars)
    engine = create_async_engine(config.database_url, pool_recycle=3600)
    async_session_factory = sessionmaker(
        engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session_factory() as db_session:
        try:
            # Initialize repository with model and session
            repo = CommentRepository(Comment, db_session)

            # Extract filter parameters (matching SQLite filter format)
            sentiments = filters.get('sentiments', []) if filters else []
            categories = filters.get('categories', []) if filters else []
            products = filters.get('products', []) if filters else []
            brands = filters.get('brands', []) if filters else []
            datasets = filters.get('datasets', []) if filters else []
            start_date = filters.get('start_date') if filters else None
            end_date = filters.get('end_date') if filters else None

            # Use existing filter_comments method
            comments = await repo.filter_comments(
                sentiments=sentiments if sentiments else None,
                categories=categories if categories else None,
                products=products if products else None,
                brands=brands if brands else None,
                datasets=datasets if datasets else None,
                start_date=start_date,
                end_date=end_date
            )

            print(f"✅ [POSTGRES] Found {len(comments)} comments after filtering")

            # Convert Comment objects to dicts (matching SQLite format)
            result = []
            for comment in comments:
                # Convert to dict format expected by AI processing
                comment_dict = {
                    'uid': comment.uid,
                    'original_post_title': comment.original_post_title,
                    'original_sentiment': comment.original_sentiment,
                    'comment_message': comment.comment_message,
                    'commenter_name': comment.commenter_name,
                    'comment_date': comment.comment_date.isoformat() if comment.comment_date else None,
                    'comment_id': comment.comment_id,
                    'country': comment.country,
                    'brand_name': comment.brand_name,  # Already JSON array in PostgreSQL
                    'category_classification': comment.category_classification,
                    'chunk': comment.chunk,
                    'product_classification': comment.product_classification,
                    'sentiment_classification': comment.sentiment_classification,
                    'dataset_id': str(comment.dataset_id) if comment.dataset_id else None,
                }
                result.append(comment_dict)

            return result

        finally:
            await db_session.close()
            await engine.dispose()


def normalize_uids_for_lookup(uids: List[str]) -> List[str]:
    """
    Normalize UIDs to handle both new format (UID00001) and legacy format (1, 2, 3).

    Returns a list of all possible UID formats to search for.
    """
    import re
    all_uids = set()

    for uid in uids:
        if not uid:
            continue
        uid_str = str(uid).strip()
        all_uids.add(uid_str)  # Add original

        # If it has UID prefix, also add the plain number version
        if uid_str.upper().startswith('UID'):
            # Extract number part
            num_part = re.sub(r'^UID', '', uid_str, flags=re.IGNORECASE)
            num_part = num_part.lstrip('0') or '0'  # Remove leading zeros, keep at least '0'
            all_uids.add(num_part)
            # Also add with leading zeros stripped but as string
            try:
                all_uids.add(str(int(num_part)))
            except ValueError:
                pass
        else:
            # If it's a plain number, also add the UID format
            try:
                num = int(uid_str)
                all_uids.add(f"UID{num:05d}")
            except ValueError:
                pass

    return list(all_uids)


async def lookup_comments_by_uids(
    uids: List[str],
    dataset_name: Optional[str] = None,
    tenant_slug: str = "default",
) -> List[Dict[str, Any]]:
    """
    Lookup comments by their UIDs from PostgreSQL database.

    Designed to work in standalone context (API endpoint or Celery worker).

    Handles both new UID format (UID00001) and legacy format (1, 2, 3) for
    backward compatibility.

    Args:
        uids: List of UID strings to lookup
        dataset_name: Optional dataset name to filter by (ignored if no match)
        tenant_slug: Tenant identifier for data isolation

    Returns:
        List of comment dictionaries matching the UIDs
    """
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import sessionmaker
    from core.config import config
    from app.models.comment import Comment
    from app.models.dataset import Dataset

    # Normalize UIDs to search for both formats (new: UID00001, legacy: 1)
    normalized_uids = normalize_uids_for_lookup(uids)
    print(f"🔍 [POSTGRES] Looking up UIDs: {uids[:5]}... (normalized to {len(normalized_uids)} variants), dataset: {dataset_name}")

    # Create a standalone async engine and session
    engine = create_async_engine(config.database_url, pool_recycle=3600)
    async_session_factory = sessionmaker(
        engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session_factory() as db_session:
        try:
            # Build base query - always JOIN datasets for tenant isolation
            query = (
                select(Comment)
                .join(Dataset, Comment.dataset_id == Dataset.id)
                .filter(
                    Comment.uid.in_(normalized_uids),
                    Comment.has_error == False,
                    Dataset.tenant_slug == tenant_slug,
                )
            )

            # Try with dataset name filter first if provided
            if dataset_name:
                dataset_query = query.filter(Dataset.name == dataset_name)
                result = await db_session.execute(dataset_query)
                comments = result.scalars().all()

                # If no results with dataset filter, try without it (but still tenant-scoped)
                if not comments:
                    print(f"⚠️ [POSTGRES] No results with dataset '{dataset_name}', trying without dataset filter")
                    result = await db_session.execute(query)
                    comments = result.scalars().all()
            else:
                result = await db_session.execute(query)
                comments = result.scalars().all()

            print(f"✅ [POSTGRES] Found {len(comments)} comments for {len(uids)} UIDs")

            # Convert Comment objects to dicts with display columns
            rows_data = []
            for comment in comments:
                row_dict = {
                    'uid': comment.uid,
                    'comment_message': comment.comment_message,
                    'commenter_name': comment.commenter_name,
                    'comment_date': comment.comment_date.isoformat() if comment.comment_date else None,
                    'original_post_title': comment.original_post_title,
                    'brand_name': comment.brand_name,
                    'country': comment.country,
                }
                rows_data.append(row_dict)

            return rows_data

        finally:
            await db_session.close()
            await engine.dispose()
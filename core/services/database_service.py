#!/usr/bin/env python3
"""
Database service for cmrs-classifier
Mirrors functionality from cmrs-poc/fastapi_server_utils.py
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
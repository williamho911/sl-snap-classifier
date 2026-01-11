#!/usr/bin/env python3
"""
Sync PostgreSQL comments to OpenSearch

Usage:
    python scripts/sync_to_opensearch.py                     # Sync all comments
    python scripts/sync_to_opensearch.py --dataset "My Data" # Sync specific dataset
    python scripts/sync_to_opensearch.py --recreate          # Recreate index and sync all
    python scripts/sync_to_opensearch.py --count             # Just show counts
"""

import os
import sys
import argparse
import asyncio
from datetime import datetime
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from core.config import config
from core.services.opensearch_service import get_opensearch_service


BATCH_SIZE = 1000


async def get_postgres_session():
    """Create async PostgreSQL session."""
    engine = create_async_engine(config.database_url, pool_recycle=3600)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, async_session


async def get_dataset_names(session: AsyncSession) -> list:
    """Get all dataset names from PostgreSQL."""
    result = await session.execute(text("""
        SELECT DISTINCT d.name
        FROM datasets d
        JOIN comments c ON c.dataset_id = d.id
        WHERE c.has_error = false
        ORDER BY d.name
    """))
    return [row[0] for row in result.fetchall()]


async def get_comments_count(session: AsyncSession, dataset_name: Optional[str] = None) -> int:
    """Get count of comments to sync."""
    if dataset_name:
        result = await session.execute(text("""
            SELECT COUNT(*) FROM comments c
            JOIN datasets d ON c.dataset_id = d.id
            WHERE c.has_error = false AND d.name = :dataset_name
        """), {"dataset_name": dataset_name})
    else:
        result = await session.execute(text("""
            SELECT COUNT(*) FROM comments WHERE has_error = false
        """))
    return result.scalar() or 0


async def fetch_comments_batch(session: AsyncSession, offset: int, limit: int,
                               dataset_name: Optional[str] = None) -> list:
    """Fetch a batch of comments from PostgreSQL."""
    if dataset_name:
        query = text("""
            SELECT
                c.id, c.dataset_id, c.uid, c.original_post_title, c.original_sentiment,
                c.comment_message, c.commenter_name, c.comment_date, c.comment_id,
                c.country, c.brand_name, c.category_classification, c.chunk,
                c.product_classification, c.sentiment_classification, c.row_number,
                c.has_error, c.error_message, c.created_at, c.updated_at,
                d.name as dataset_name
            FROM comments c
            JOIN datasets d ON c.dataset_id = d.id
            WHERE c.has_error = false AND d.name = :dataset_name
            ORDER BY c.id
            OFFSET :offset LIMIT :limit
        """)
        result = await session.execute(query, {
            "dataset_name": dataset_name,
            "offset": offset,
            "limit": limit
        })
    else:
        query = text("""
            SELECT
                c.id, c.dataset_id, c.uid, c.original_post_title, c.original_sentiment,
                c.comment_message, c.commenter_name, c.comment_date, c.comment_id,
                c.country, c.brand_name, c.category_classification, c.chunk,
                c.product_classification, c.sentiment_classification, c.row_number,
                c.has_error, c.error_message, c.created_at, c.updated_at,
                d.name as dataset_name
            FROM comments c
            JOIN datasets d ON c.dataset_id = d.id
            WHERE c.has_error = false
            ORDER BY c.id
            OFFSET :offset LIMIT :limit
        """)
        result = await session.execute(query, {"offset": offset, "limit": limit})

    rows = result.fetchall()
    columns = ['id', 'dataset_id', 'uid', 'original_post_title', 'original_sentiment',
               'comment_message', 'commenter_name', 'comment_date', 'comment_id',
               'country', 'brand_name', 'category_classification', 'chunk',
               'product_classification', 'sentiment_classification', 'row_number',
               'has_error', 'error_message', 'created_at', 'updated_at', 'dataset_name']

    return [dict(zip(columns, row)) for row in rows]


async def sync_to_opensearch(dataset_name: Optional[str] = None, recreate: bool = False):
    """Sync comments from PostgreSQL to OpenSearch."""
    print("=" * 60)
    print("PostgreSQL to OpenSearch Sync")
    print("=" * 60)

    # Initialize services
    os_service = get_opensearch_service()

    # Check OpenSearch health
    health = os_service.health_check()
    if health.get('status') == 'error':
        print(f"OpenSearch not available: {health.get('error')}")
        print("Make sure OpenSearch is running: docker-compose up -d opensearch")
        return

    print(f"OpenSearch cluster: {health.get('cluster_name')} ({health.get('status')})")

    # Recreate index if requested
    if recreate:
        print("\nRecreating index...")
        os_service.delete_index()
        os_service.create_index()
    else:
        # Ensure index exists
        os_service.create_index()

    # Connect to PostgreSQL
    print("\nConnecting to PostgreSQL...")
    engine, async_session_factory = await get_postgres_session()

    async with async_session_factory() as session:
        # Get dataset info
        if dataset_name:
            print(f"Syncing dataset: {dataset_name}")
        else:
            datasets = await get_dataset_names(session)
            print(f"Found {len(datasets)} datasets: {', '.join(datasets[:5])}{'...' if len(datasets) > 5 else ''}")

        # Get total count
        total_count = await get_comments_count(session, dataset_name)
        print(f"Total comments to sync: {total_count:,}")

        if total_count == 0:
            print("No comments to sync.")
            await engine.dispose()
            return

        # Sync in batches
        synced = 0
        errors = 0
        offset = 0

        print(f"\nSyncing in batches of {BATCH_SIZE}...")

        while offset < total_count:
            # Fetch batch
            comments = await fetch_comments_batch(session, offset, BATCH_SIZE, dataset_name)

            if not comments:
                break

            # Transform to OpenSearch format
            documents = []
            for comment in comments:
                doc = os_service.transform_comment_for_indexing(
                    comment,
                    dataset_name=comment.get('dataset_name'),
                    tenant_id="default"
                )
                documents.append(doc)

            # Bulk index
            result = os_service.bulk_index(documents)
            synced += result['success']
            errors += result['errors']

            offset += BATCH_SIZE
            progress = min(offset, total_count)
            print(f"  Progress: {progress:,}/{total_count:,} ({100*progress/total_count:.1f}%)")

        print(f"\nSync complete!")
        print(f"  Synced: {synced:,}")
        print(f"  Errors: {errors:,}")

        # Verify count in OpenSearch
        os_count = os_service.get_document_count()
        print(f"  OpenSearch total: {os_count:,}")

    await engine.dispose()


async def show_counts(dataset_name: Optional[str] = None):
    """Show document counts in PostgreSQL and OpenSearch."""
    print("=" * 60)
    print("Document Counts")
    print("=" * 60)

    # OpenSearch count
    os_service = get_opensearch_service()
    health = os_service.health_check()

    if health.get('status') != 'error':
        os_count = os_service.get_document_count()
        print(f"OpenSearch: {os_count:,} documents")
    else:
        print(f"OpenSearch: Not available ({health.get('error')})")

    # PostgreSQL count
    engine, async_session_factory = await get_postgres_session()
    async with async_session_factory() as session:
        pg_count = await get_comments_count(session, dataset_name)
        print(f"PostgreSQL: {pg_count:,} comments")

        # Show per-dataset counts
        datasets = await get_dataset_names(session)
        print(f"\nDatasets ({len(datasets)}):")
        for ds in datasets:
            count = await get_comments_count(session, ds)
            print(f"  - {ds}: {count:,}")

    await engine.dispose()


def parse_args():
    parser = argparse.ArgumentParser(description='Sync PostgreSQL to OpenSearch')
    parser.add_argument('--dataset', '-d', type=str, help='Specific dataset to sync')
    parser.add_argument('--recreate', '-r', action='store_true', help='Recreate index before sync')
    parser.add_argument('--count', '-c', action='store_true', help='Show counts only')
    return parser.parse_args()


def main():
    args = parse_args()

    if args.count:
        asyncio.run(show_counts(args.dataset))
    else:
        asyncio.run(sync_to_opensearch(args.dataset, args.recreate))


if __name__ == "__main__":
    main()

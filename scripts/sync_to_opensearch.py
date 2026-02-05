#!/usr/bin/env python3
"""
Sync PostgreSQL comments to OpenSearch

Supports multi-tenant architecture with one index per tenant.
Index naming: cmrs-{tenant-slug}-comments

Usage:
    python scripts/sync_to_opensearch.py --tenant acme-corp                  # Sync all data for tenant
    python scripts/sync_to_opensearch.py --tenant acme-corp --dataset "Data" # Sync specific dataset
    python scripts/sync_to_opensearch.py --tenant acme-corp --recreate       # Recreate index and sync
    python scripts/sync_to_opensearch.py --tenant acme-corp --count          # Show counts only
    python scripts/sync_to_opensearch.py --list-tenants                      # List all tenant indexes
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


async def sync_to_opensearch(tenant_slug: str, dataset_name: Optional[str] = None,
                             recreate: bool = False):
    """Sync comments from PostgreSQL to OpenSearch for a specific tenant."""
    print("=" * 60)
    print(f"PostgreSQL to OpenSearch Sync - Tenant: {tenant_slug}")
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

    # Get index name for tenant
    index_name = os_service.get_index_name(tenant_slug)
    print(f"Target index: {index_name}")

    # Recreate index if requested
    if recreate:
        print("\nRecreating index...")
        os_service.delete_index(tenant_slug)
        os_service.create_index(tenant_slug)
    else:
        # Ensure index exists
        os_service.create_index(tenant_slug)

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
                    tenant_slug=tenant_slug
                )
                documents.append(doc)

            # Bulk index
            result = os_service.bulk_index(tenant_slug, documents)
            synced += result['success']
            errors += result['errors']

            offset += BATCH_SIZE
            progress = min(offset, total_count)
            print(f"  Progress: {progress:,}/{total_count:,} ({100*progress/total_count:.1f}%)")

        print(f"\nSync complete!")
        print(f"  Synced: {synced:,}")
        print(f"  Errors: {errors:,}")

        # Verify count in OpenSearch
        os_service.refresh_index(tenant_slug)
        os_count = os_service.get_document_count(tenant_slug)
        print(f"  OpenSearch total: {os_count:,}")

    await engine.dispose()


async def show_counts(tenant_slug: str, dataset_name: Optional[str] = None):
    """Show document counts in PostgreSQL and OpenSearch for a tenant."""
    print("=" * 60)
    print(f"Document Counts - Tenant: {tenant_slug}")
    print("=" * 60)

    # OpenSearch count
    os_service = get_opensearch_service()
    health = os_service.health_check()

    if health.get('status') != 'error':
        index_name = os_service.get_index_name(tenant_slug)
        if os_service.index_exists(tenant_slug):
            os_count = os_service.get_document_count(tenant_slug)
            print(f"OpenSearch ({index_name}): {os_count:,} documents")
        else:
            print(f"OpenSearch: Index '{index_name}' does not exist")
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


def list_tenant_indexes():
    """List all tenant indexes in OpenSearch."""
    print("=" * 60)
    print("OpenSearch Tenant Indexes")
    print("=" * 60)

    os_service = get_opensearch_service()
    health = os_service.health_check()

    if health.get('status') == 'error':
        print(f"OpenSearch not available: {health.get('error')}")
        return

    print(f"Cluster: {health.get('cluster_name')} ({health.get('status')})")

    indexes = os_service.list_tenant_indexes()
    if indexes:
        print(f"\nFound {len(indexes)} tenant indexes:")
        for idx in sorted(indexes):
            # Extract tenant slug from index name
            # Format: cmrs-{tenant-slug}-comments
            parts = idx.replace('cmrs-', '').replace('-comments', '')
            tenant_slug = parts
            try:
                # Get document count
                count = os_service.client.count(index=idx).get('count', 0)
                print(f"  - {idx}: {count:,} documents (tenant: {tenant_slug})")
            except Exception as e:
                print(f"  - {idx}: Error getting count ({e})")
    else:
        print("\nNo tenant indexes found.")


def parse_args():
    parser = argparse.ArgumentParser(description='Sync PostgreSQL to OpenSearch (multi-tenant)')
    parser.add_argument('--tenant', '-t', type=str, help='Tenant slug (required for sync)')
    parser.add_argument('--dataset', '-d', type=str, help='Specific dataset to sync')
    parser.add_argument('--recreate', '-r', action='store_true', help='Recreate index before sync')
    parser.add_argument('--count', '-c', action='store_true', help='Show counts only')
    parser.add_argument('--list-tenants', '-l', action='store_true', help='List all tenant indexes')
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_tenants:
        list_tenant_indexes()
        return

    if not args.tenant and not args.list_tenants:
        print("Error: --tenant is required for sync operations")
        print("Use --list-tenants to see existing indexes")
        print("Example: python scripts/sync_to_opensearch.py --tenant acme-corp")
        sys.exit(1)

    if args.count:
        asyncio.run(show_counts(args.tenant, args.dataset))
    else:
        asyncio.run(sync_to_opensearch(args.tenant, args.dataset, args.recreate))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Create OpenSearch index for a new tenant

This script creates a new tenant index with the predefined mapping.
Use this when onboarding a new tenant before syncing their data.

Index naming: cmrs-{tenant-slug}-comments

Usage:
    python scripts/create_tenant_index.py --tenant acme-corp
    python scripts/create_tenant_index.py --tenant acme-corp --recreate
    python scripts/create_tenant_index.py --tenant acme-corp --check
"""

import os
import sys
import argparse


# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from core.services.opensearch_service import get_opensearch_service


def create_tenant_index(tenant_slug: str, recreate: bool = False):
    """Create an OpenSearch index for a tenant."""
    print("=" * 60)
    print(f"Create Tenant Index: {tenant_slug}")
    print("=" * 60)

    os_service = get_opensearch_service()

    # Check OpenSearch health
    health = os_service.health_check()
    if health.get('status') == 'error':
        print(f"OpenSearch not available: {health.get('error')}")
        print("Make sure OpenSearch is running: docker-compose up -d opensearch")
        sys.exit(1)

    print(f"Cluster: {health.get('cluster_name')} ({health.get('status')})")

    # Get index name
    index_name = os_service.get_index_name(tenant_slug)
    print(f"\nIndex name: {index_name}")

    # Check if index exists
    exists = os_service.index_exists(tenant_slug)
    if exists:
        print(f"Index already exists: {index_name}")
        if recreate:
            print("Deleting existing index...")
            os_service.delete_index(tenant_slug)
            print(f"Creating new index...")
            os_service.create_index(tenant_slug)
            print(f"Index recreated successfully")
        else:
            print("Use --recreate to delete and recreate the index")
    else:
        print(f"Creating index...")
        os_service.create_index(tenant_slug)
        print(f"Index created successfully")

    # Show mapping info
    print(f"\nMapping loaded from: {os_service.MAPPING_FILE}")


def check_tenant_index(tenant_slug: str):
    """Check if a tenant index exists and show its stats."""
    print("=" * 60)
    print(f"Check Tenant Index: {tenant_slug}")
    print("=" * 60)

    os_service = get_opensearch_service()

    # Check OpenSearch health
    health = os_service.health_check()
    if health.get('status') == 'error':
        print(f"OpenSearch not available: {health.get('error')}")
        sys.exit(1)

    print(f"Cluster: {health.get('cluster_name')} ({health.get('status')})")

    # Get index name
    index_name = os_service.get_index_name(tenant_slug)
    print(f"\nIndex name: {index_name}")

    # Check if index exists
    exists = os_service.index_exists(tenant_slug)
    if exists:
        print(f"Status: EXISTS")

        # Get document count
        count = os_service.get_document_count(tenant_slug)
        print(f"Documents: {count:,}")

        # Get index settings
        try:
            settings = os_service.client.indices.get_settings(index=index_name)
            idx_settings = settings.get(index_name, {}).get('settings', {}).get('index', {})
            print(f"\nSettings:")
            print(f"  - Shards: {idx_settings.get('number_of_shards', 'N/A')}")
            print(f"  - Replicas: {idx_settings.get('number_of_replicas', 'N/A')}")
            print(f"  - Refresh interval: {idx_settings.get('refresh_interval', 'N/A')}")
        except Exception as e:
            print(f"Could not get settings: {e}")

        # Get filter options as a quick health check
        try:
            filter_opts = os_service.get_filter_options(tenant_slug)
            print(f"\nFilter options (quick health check):")
            print(f"  - Datasets: {len(filter_opts.get('datasets', []))}")
            print(f"  - Sentiments: {len(filter_opts.get('sentiments', []))}")
            print(f"  - Categories: {len(filter_opts.get('categories', []))}")
            print(f"  - Products: {len(filter_opts.get('products', []))}")
            print(f"  - Brands: {len(filter_opts.get('brands', []))}")
        except Exception as e:
            print(f"Could not get filter options: {e}")
    else:
        print(f"Status: DOES NOT EXIST")
        print("Use --create to create the index")


def parse_args():
    parser = argparse.ArgumentParser(description='Create OpenSearch index for a tenant')
    parser.add_argument('--tenant', '-t', type=str, required=True, help='Tenant slug (e.g., acme-corp)')
    parser.add_argument('--recreate', '-r', action='store_true', help='Recreate index if it exists')
    parser.add_argument('--check', '-c', action='store_true', help='Check if index exists and show stats')
    return parser.parse_args()


def main():
    args = parse_args()

    if args.check:
        check_tenant_index(args.tenant)
    else:
        create_tenant_index(args.tenant, args.recreate)


if __name__ == "__main__":
    main()

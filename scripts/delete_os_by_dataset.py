"""
Delete documents from OpenSearch by dataset_id.

Usage:
    poetry run python scripts/delete_os_by_dataset.py <tenant_slug> <dataset_id>

Example:
    poetry run python scripts/delete_os_by_dataset.py hsbc-demo-mar6 123
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.services.opensearch_service import get_opensearch_service


def main():
    if len(sys.argv) != 3:
        print("Usage: python scripts/delete_os_by_dataset.py <tenant_slug> <dataset_id>")
        sys.exit(1)

    tenant_slug = sys.argv[1]
    dataset_id = sys.argv[2]

    os_service = get_opensearch_service()
    index_name = os_service.get_index_name(tenant_slug)

    # Check how many docs match before deleting
    count_body = {
        "query": {"term": {"dataset_id": dataset_id}}
    }
    count_resp = os_service.client.count(index=index_name, body=count_body)
    total = count_resp.get("count", 0)

    if total == 0:
        print(f"No documents found for dataset_id={dataset_id} in {index_name}")
        return

    # Delete by query
    result = os_service.client.delete_by_query(
        index=index_name,
        body=count_body,
        refresh=True,
    )

    deleted = result.get("deleted", 0)
    failures = result.get("failures", [])
    print(f"Deleted {deleted} documents.")
    if failures:
        print(f"Failures: {len(failures)}")
        for f in failures[:5]:
            print(f"  {f}")


if __name__ == "__main__":
    main()

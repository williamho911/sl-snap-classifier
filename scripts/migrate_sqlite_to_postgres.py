#!/usr/bin/env python3
"""
SQLite to PostgreSQL Migration Script

Migrates data from SQLite database (all_datasets.db) to PostgreSQL (datasets & comments tables).

Usage:
    python scripts/migrate_sqlite_to_postgres.py
    python scripts/migrate_sqlite_to_postgres.py --dataset_name "My Dataset"
    python scripts/migrate_sqlite_to_postgres.py --list-datasets

Environment Variables Required:
    DB_HOST         - PostgreSQL host
    DB_PORT         - PostgreSQL port (default: 5432)
    DB_DATABASE     - PostgreSQL database name
    DB_USERNAME     - PostgreSQL username
    DB_PASSWORD     - PostgreSQL password
    SQLITE_DB_PATH  - Path to SQLite database (default: database/all_datasets.db)

Optional:
    BATCH_SIZE      - Number of records per batch (default: 1000)
    DRY_RUN         - Set to 'true' to preview without inserting (default: false)
"""

import os
import sys
import json
import sqlite3
import argparse
from uuid import uuid4
from datetime import datetime
from typing import Optional, Dict, Any, List

import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration from environment
DB_HOST = os.getenv('DB_HOST', 'localhost')
DB_PORT = int(os.getenv('DB_PORT', '5432'))
DB_DATABASE = os.getenv('DB_DATABASE', 'cmrs')
DB_USERNAME = os.getenv('DB_USERNAME', 'postgres')
DB_PASSWORD = os.getenv('DB_PASSWORD', '')
SQLITE_DB_PATH = os.getenv('SQLITE_DB_PATH', 'database/all_datasets.db')
BATCH_SIZE = int(os.getenv('BATCH_SIZE', '1000'))
DRY_RUN = os.getenv('DRY_RUN', 'false').lower() == 'true'


def get_postgres_connection():
    """Create PostgreSQL connection."""
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        database=DB_DATABASE,
        user=DB_USERNAME,
        password=DB_PASSWORD
    )


def get_sqlite_connection():
    """Create SQLite connection."""
    if not os.path.exists(SQLITE_DB_PATH):
        raise FileNotFoundError(f"SQLite database not found: {SQLITE_DB_PATH}")
    return sqlite3.connect(SQLITE_DB_PATH)


def parse_json_safe(value: str) -> Optional[Any]:
    """Safely parse JSON or Python dict string, return None on failure."""
    if not value:
        return None
    try:
        # First try standard JSON
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        pass

    # Try parsing as Python literal (handles single quotes)
    try:
        import ast
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        pass

    return None


def ensure_array_format(data: Any) -> Optional[list]:
    """
    Ensure data is in array format for consistent storage.
    Wraps single objects in an array: {...} -> [{...}]
    """
    if data is None:
        return None
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    return None


def parse_datetime_safe(value: str) -> Optional[datetime]:
    """Parse datetime string in various formats."""
    if not value:
        return None

    formats = [
        '%Y-%m-%d %H:%M:%S.%f',
        '%Y-%m-%d %H:%M:%S',
        '%Y-%m-%d',
        '%d-%m-%Y %H:%M:%S',
        '%d/%m/%Y %H:%M:%S',
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value.strip(), fmt)
        except (ValueError, AttributeError):
            continue

    return None


def parse_comment_id_safe(value: str) -> Optional[int]:
    """Parse comment_id to integer."""
    if not value:
        return None
    try:
        float_val = float(value)
        # Check for infinity or NaN
        if float_val != float_val or float_val == float('inf') or float_val == float('-inf'):
            return None
        int_val = int(float_val)
        # Check PostgreSQL bigint range
        if int_val < -9223372036854775808 or int_val > 9223372036854775807:
            return None
        return int_val
    except (ValueError, TypeError, OverflowError):
        return None


def extract_main_sentiment(sentiment_classification: Any) -> Optional[str]:
    """Extract main sentiment from sentiment_classification JSON."""
    if not sentiment_classification:
        return None

    try:
        if isinstance(sentiment_classification, str):
            sentiment_classification = json.loads(sentiment_classification)

        if isinstance(sentiment_classification, list) and len(sentiment_classification) > 0:
            return sentiment_classification[0].get('main_sentiment')
        elif isinstance(sentiment_classification, dict):
            return sentiment_classification.get('main_sentiment')
    except (json.JSONDecodeError, TypeError, KeyError, IndexError):
        pass

    return None


def get_unique_datasets(sqlite_conn, dataset_name: Optional[str] = None) -> List[str]:
    """Get unique dataset names from SQLite."""
    cursor = sqlite_conn.cursor()
    if dataset_name:
        cursor.execute(
            "SELECT DISTINCT dataset_name FROM comments WHERE dataset_name = ?",
            (dataset_name,)
        )
    else:
        cursor.execute("SELECT DISTINCT dataset_name FROM comments WHERE dataset_name IS NOT NULL")
    return [row[0] for row in cursor.fetchall()]


def list_datasets(sqlite_conn) -> None:
    """List all available datasets with their record counts."""
    cursor = sqlite_conn.cursor()
    cursor.execute("""
        SELECT dataset_name, COUNT(*) as count
        FROM comments
        WHERE dataset_name IS NOT NULL
        GROUP BY dataset_name
        ORDER BY count DESC
    """)

    print("\nAvailable datasets:")
    print("-" * 60)
    total = 0
    for row in cursor.fetchall():
        print(f"  {row[0]}: {row[1]:,} records")
        total += row[1]
    print("-" * 60)
    print(f"  Total: {total:,} records")
    print()


def create_datasets_in_postgres(pg_conn, dataset_names: List[str]) -> Dict[str, str]:
    """
    Create datasets in PostgreSQL and return mapping of name -> id.
    Returns existing datasets if they already exist.
    """
    cursor = pg_conn.cursor()
    dataset_map = {}

    for name in dataset_names:
        # Check if dataset already exists
        cursor.execute(
            "SELECT id FROM datasets WHERE identifier = %s OR name = %s",
            (name, name)
        )
        result = cursor.fetchone()

        if result:
            dataset_map[name] = str(result[0])
            print(f"  Dataset exists: {name} -> {dataset_map[name]}")
        else:
            # Create new dataset
            dataset_id = str(uuid4())
            now = datetime.utcnow()

            if not DRY_RUN:
                cursor.execute(
                    """
                    INSERT INTO datasets (id, identifier, name, description, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (dataset_id, name, name, f"Migrated from SQLite: {name}", now, now)
                )

            dataset_map[name] = dataset_id
            print(f"  Created dataset: {name} -> {dataset_id}")

    if not DRY_RUN:
        pg_conn.commit()

    return dataset_map


def check_has_error(row: Dict[str, Any]) -> tuple:
    """
    Check if the row has errors and return (has_error, error_message).
    Uses parse_json_safe to handle both JSON and Python dict formats.
    """
    errors = []

    # Check for empty/missing required fields
    if not row.get('comment_message') or str(row.get('comment_message', '')).strip() == '':
        errors.append("Missing comment_message")

    # Check for invalid JSON/dict fields using parse_json_safe (handles both formats)
    if row.get('category_classification'):
        parsed = parse_json_safe(row['category_classification'])
        if parsed is None:
            errors.append("Invalid category_classification format")

    if row.get('sentiment_classification'):
        parsed = parse_json_safe(row['sentiment_classification'])
        if parsed is None:
            errors.append("Invalid sentiment_classification format")

    if row.get('product_classification'):
        parsed = parse_json_safe(row['product_classification'])
        if parsed is None:
            errors.append("Invalid product_classification format")

    if errors:
        return True, "; ".join(errors)

    return False, None


def transform_row(row: Dict[str, Any], dataset_map: Dict[str, str], row_number: int) -> Optional[tuple]:
    """
    Transform SQLite row to PostgreSQL format.
    Returns tuple ready for insertion or None if invalid.
    """
    dataset_name = row.get('dataset_name')
    if not dataset_name or dataset_name not in dataset_map:
        return None

    dataset_id = dataset_map[dataset_name]

    # Parse JSON fields
    brand_name = parse_json_safe(row.get('brand_name'))
    category_classification = parse_json_safe(row.get('category_classification'))
    sentiment_classification = parse_json_safe(row.get('sentiment_classification'))
    product_classification = parse_json_safe(row.get('product_classification'))

    # Normalize to array format: {...} -> [{...}]
    category_classification = ensure_array_format(category_classification)
    sentiment_classification = ensure_array_format(sentiment_classification)
    product_classification = ensure_array_format(product_classification)

    # Skip rows where any classification field is empty
    if not category_classification or not sentiment_classification or not product_classification:
        return None

    # Extract main sentiment for original_sentiment field
    original_sentiment = extract_main_sentiment(row.get('sentiment_classification'))

    # Check for errors
    has_error, error_message = check_has_error(row)

    now = datetime.utcnow()

    return (
        str(uuid4()),                                          # id
        dataset_id,                                            # dataset_id
        str(row.get('uid', '')),                              # uid (convert to string)
        row.get('original_post_title'),                       # original_post_title
        original_sentiment,                                    # original_sentiment
        row.get('comment_message'),                           # comment_message
        row.get('commenter_name'),                            # commenter_name
        parse_datetime_safe(row.get('comment_date')),         # comment_date
        parse_comment_id_safe(row.get('comment_id')),         # comment_id
        row.get('country'),                                   # country
        json.dumps(brand_name) if brand_name else None,       # brand_name (JSON)
        json.dumps(category_classification) if category_classification else None,  # category_classification
        row.get('chunk'),                                     # chunk
        json.dumps(product_classification) if product_classification else None,    # product_classification
        json.dumps(sentiment_classification) if sentiment_classification else None, # sentiment_classification
        row_number,                                           # row_number
        has_error,                                            # has_error
        error_message,                                        # error_message
        now,                                                  # created_at
        now,                                                  # updated_at
    )


def migrate_comments(sqlite_conn, pg_conn, dataset_map: Dict[str, str], dataset_name: Optional[str] = None):
    """Migrate comments from SQLite to PostgreSQL, optionally filtered by dataset."""
    sqlite_cursor = sqlite_conn.cursor()
    pg_cursor = pg_conn.cursor()

    # Get total count
    if dataset_name:
        sqlite_cursor.execute("SELECT COUNT(*) FROM comments WHERE dataset_name = ?", (dataset_name,))
    else:
        sqlite_cursor.execute("SELECT COUNT(*) FROM comments")
    total_count = sqlite_cursor.fetchone()[0]
    print(f"\nTotal records to migrate: {total_count:,}")

    # Fetch all columns
    if dataset_name:
        sqlite_cursor.execute("""
            SELECT
                uid, original_post_title, comment_message, commenter_name,
                comment_date, comment_id, country, brand_name, chunk,
                category_classification, sentiment_classification,
                product_classification, dataset_name
            FROM comments
            WHERE dataset_name = ?
        """, (dataset_name,))
    else:
        sqlite_cursor.execute("""
            SELECT
                uid, original_post_title, comment_message, commenter_name,
                comment_date, comment_id, country, brand_name, chunk,
                category_classification, sentiment_classification,
                product_classification, dataset_name
            FROM comments
        """)

    columns = [desc[0] for desc in sqlite_cursor.description]

    batch = []
    migrated_count = 0
    error_count = 0
    skipped_count = 0

    insert_sql = """
        INSERT INTO comments (
            id, dataset_id, uid, original_post_title, original_sentiment,
            comment_message, commenter_name, comment_date, comment_id, country,
            brand_name, category_classification, chunk, product_classification,
            sentiment_classification, row_number, has_error, error_message,
            created_at, updated_at
        ) VALUES %s
        ON CONFLICT (id) DO NOTHING
    """

    row_number = 0
    for row_tuple in sqlite_cursor:
        row_number += 1
        row = dict(zip(columns, row_tuple))

        try:
            transformed = transform_row(row, dataset_map, row_number)
            if transformed:
                batch.append(transformed)
                if transformed[16]:  # has_error index
                    error_count += 1
            else:
                skipped_count += 1
        except Exception as e:
            print(f"  Error transforming row {row_number}: {e}")
            skipped_count += 1
            continue

        # Insert batch
        if len(batch) >= BATCH_SIZE:
            if not DRY_RUN:
                try:
                    execute_values(pg_cursor, insert_sql, batch)
                    pg_conn.commit()
                except Exception as e:
                    print(f"  Error inserting batch: {e}")
                    pg_conn.rollback()

            migrated_count += len(batch)
            print(f"  Migrated: {migrated_count:,} / {total_count:,} ({100*migrated_count/total_count:.1f}%)")
            batch = []

    # Insert remaining batch
    if batch:
        if not DRY_RUN:
            try:
                execute_values(pg_cursor, insert_sql, batch)
                pg_conn.commit()
            except Exception as e:
                print(f"  Error inserting final batch: {e}")
                pg_conn.rollback()
        migrated_count += len(batch)

    print(f"\nMigration complete:")
    print(f"  Total migrated: {migrated_count:,}")
    print(f"  With errors: {error_count:,}")
    print(f"  Skipped: {skipped_count:,}")


def verify_migration(pg_conn):
    """Verify the migration by checking counts."""
    cursor = pg_conn.cursor()

    print("\nVerification:")

    # Count datasets
    cursor.execute("SELECT COUNT(*) FROM datasets")
    dataset_count = cursor.fetchone()[0]
    print(f"  Datasets in PostgreSQL: {dataset_count}")

    # Count comments
    cursor.execute("SELECT COUNT(*) FROM comments")
    comment_count = cursor.fetchone()[0]
    print(f"  Comments in PostgreSQL: {comment_count}")

    # Count by dataset
    cursor.execute("""
        SELECT d.name, COUNT(c.id) as count
        FROM datasets d
        LEFT JOIN comments c ON c.dataset_id = d.id
        GROUP BY d.id, d.name
        ORDER BY count DESC
    """)

    print("\n  Comments per dataset:")
    for row in cursor.fetchall():
        print(f"    {row[0]}: {row[1]:,}")

    # Count errors
    cursor.execute("SELECT COUNT(*) FROM comments WHERE has_error = true")
    error_count = cursor.fetchone()[0]
    print(f"\n  Comments with errors: {error_count:,}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Migrate data from SQLite to PostgreSQL',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/migrate_sqlite_to_postgres.py                          # Migrate all datasets
  python scripts/migrate_sqlite_to_postgres.py --dataset_name "2025 Data"  # Migrate specific dataset
  python scripts/migrate_sqlite_to_postgres.py --list-datasets          # List available datasets
        """
    )
    parser.add_argument(
        '--dataset_name', '-d',
        type=str,
        default=None,
        help='Name of specific dataset to migrate (migrates all if not specified)'
    )
    parser.add_argument(
        '--list-datasets', '-l',
        action='store_true',
        help='List available datasets and exit'
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("SQLite to PostgreSQL Migration")
    print("=" * 60)

    # Handle list-datasets option
    if args.list_datasets:
        try:
            sqlite_conn = get_sqlite_connection()
            list_datasets(sqlite_conn)
            sqlite_conn.close()
            return
        except Exception as e:
            print(f"\nError: {e}")
            sys.exit(1)

    if DRY_RUN:
        print("\n*** DRY RUN MODE - No data will be inserted ***\n")

    print(f"Configuration:")
    print(f"  SQLite DB: {SQLITE_DB_PATH}")
    print(f"  PostgreSQL: {DB_USERNAME}@{DB_HOST}:{DB_PORT}/{DB_DATABASE}")
    print(f"  Batch size: {BATCH_SIZE}")
    if args.dataset_name:
        print(f"  Filter: dataset_name = '{args.dataset_name}'")

    try:
        # Connect to databases
        print("\nConnecting to databases...")
        sqlite_conn = get_sqlite_connection()
        pg_conn = get_postgres_connection()
        print("  Connected successfully!")

        # Get unique datasets (filtered if specified)
        print("\nExtracting unique datasets from SQLite...")
        dataset_names = get_unique_datasets(sqlite_conn, args.dataset_name)

        if not dataset_names:
            if args.dataset_name:
                print(f"\n  ERROR: Dataset '{args.dataset_name}' not found!")
                print("  Use --list-datasets to see available datasets.")
                sys.exit(1)
            else:
                print("  No datasets found in SQLite database.")
                sys.exit(1)

        print(f"  Found {len(dataset_names)} dataset(s) to migrate")
        for name in dataset_names:
            print(f"    - {name}")

        # Create datasets in PostgreSQL
        print("\nCreating/verifying datasets in PostgreSQL...")
        dataset_map = create_datasets_in_postgres(pg_conn, dataset_names)

        # Migrate comments
        print("\nMigrating comments...")
        migrate_comments(sqlite_conn, pg_conn, dataset_map, args.dataset_name)

        # Verify
        if not DRY_RUN:
            verify_migration(pg_conn)

        print("\n" + "=" * 60)
        print("Migration completed successfully!")
        print("=" * 60)

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        if 'sqlite_conn' in locals():
            sqlite_conn.close()
        if 'pg_conn' in locals():
            pg_conn.close()


if __name__ == "__main__":
    main()

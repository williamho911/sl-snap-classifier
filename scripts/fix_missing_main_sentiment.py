#!/usr/bin/env python3
"""
Fix missing main_sentiment in sentiment_classification

Finds all records where sentiment_classification has sentiment_scores but no main_sentiment,
and adds main_sentiment based on the highest score.

Usage:
    python scripts/fix_missing_main_sentiment.py           # Dry run (show what would be fixed)
    python scripts/fix_missing_main_sentiment.py --apply   # Apply the fixes
"""

import os
import sys
import argparse
import asyncio
from typing import Optional, Dict, Any

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from core.config import config


BATCH_SIZE = 1000


def calculate_main_sentiment(sentiment_scores: Dict[str, float]) -> Optional[str]:
    """
    Calculate main_sentiment from sentiment_scores.
    Returns the sentiment with the highest score.
    """
    if not sentiment_scores or not isinstance(sentiment_scores, dict):
        return None

    try:
        # Get the sentiment with the highest score
        # items() returns tuples like ('Positive', 0.7)
        max_sentiment = max(sentiment_scores.items(), key=lambda x: x[1] if x[1] is not None else 0)
        return max_sentiment[0]  # Return the key (Positive, Neutral, or Negative)
    except (ValueError, TypeError, IndexError):
        return None


async def get_postgres_session():
    """Create async PostgreSQL session."""
    engine = create_async_engine(config.database_url, pool_recycle=3600)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, async_session


async def find_records_missing_main_sentiment(session: AsyncSession) -> int:
    """Count records missing main_sentiment but having sentiment_scores."""
    # Find records where sentiment_classification exists and has sentiment_scores
    # but doesn't have main_sentiment
    query = text("""
        SELECT COUNT(*)
        FROM comments
        WHERE sentiment_classification IS NOT NULL
          AND sentiment_classification::text != 'null'
          AND sentiment_classification::text != '[]'
          AND (
              -- Array format: first element has sentiment_scores but no main_sentiment
              (jsonb_typeof(sentiment_classification::jsonb) = 'array'
               AND sentiment_classification::jsonb->0->>'sentiment_scores' IS NOT NULL
               AND sentiment_classification::jsonb->0->>'main_sentiment' IS NULL)
              OR
              -- Object format: has sentiment_scores but no main_sentiment
              (jsonb_typeof(sentiment_classification::jsonb) = 'object'
               AND sentiment_classification::jsonb->>'sentiment_scores' IS NOT NULL
               AND sentiment_classification::jsonb->>'main_sentiment' IS NULL)
          )
    """)
    result = await session.execute(query)
    return result.scalar() or 0


async def fetch_records_to_fix(session: AsyncSession, offset: int, limit: int) -> list:
    """Fetch a batch of records that need fixing."""
    query = text("""
        SELECT id, sentiment_classification
        FROM comments
        WHERE sentiment_classification IS NOT NULL
          AND sentiment_classification::text != 'null'
          AND sentiment_classification::text != '[]'
          AND (
              -- Array format: first element has sentiment_scores but no main_sentiment
              (jsonb_typeof(sentiment_classification::jsonb) = 'array'
               AND sentiment_classification::jsonb->0->>'sentiment_scores' IS NOT NULL
               AND sentiment_classification::jsonb->0->>'main_sentiment' IS NULL)
              OR
              -- Object format: has sentiment_scores but no main_sentiment
              (jsonb_typeof(sentiment_classification::jsonb) = 'object'
               AND sentiment_classification::jsonb->>'sentiment_scores' IS NOT NULL
               AND sentiment_classification::jsonb->>'main_sentiment' IS NULL)
          )
        ORDER BY id
        OFFSET :offset LIMIT :limit
    """)
    result = await session.execute(query, {"offset": offset, "limit": limit})
    return result.fetchall()


async def fix_missing_main_sentiment(apply: bool = False):
    """Fix records missing main_sentiment."""
    print("=" * 60)
    print("Fix Missing main_sentiment in sentiment_classification")
    print("=" * 60)

    if not apply:
        print("\n*** DRY RUN MODE - No changes will be made ***\n")

    # Connect to PostgreSQL
    print("Connecting to PostgreSQL...")
    engine, async_session_factory = await get_postgres_session()

    async with async_session_factory() as session:
        # Count records to fix
        total_to_fix = await find_records_missing_main_sentiment(session)
        print(f"Records missing main_sentiment: {total_to_fix:,}")

        if total_to_fix == 0:
            print("\nNo records need fixing!")
            await engine.dispose()
            return

        # Process in batches
        fixed_count = 0
        error_count = 0
        offset = 0

        print(f"\nProcessing in batches of {BATCH_SIZE}...")

        while offset < total_to_fix:
            records = await fetch_records_to_fix(session, offset, BATCH_SIZE)

            if not records:
                break

            for record in records:
                record_id = record[0]
                sentiment_classification = record[1]

                try:
                    # Parse the JSON
                    if isinstance(sentiment_classification, str):
                        import json
                        data = json.loads(sentiment_classification)
                    else:
                        data = sentiment_classification

                    # Handle array format
                    if isinstance(data, list) and len(data) > 0:
                        item = data[0]
                        if 'sentiment_scores' in item and 'main_sentiment' not in item:
                            scores = item['sentiment_scores']
                            main_sentiment = calculate_main_sentiment(scores)

                            if main_sentiment:
                                item['main_sentiment'] = main_sentiment

                                if apply:
                                    import json
                                    await session.execute(
                                        text("""
                                            UPDATE comments
                                            SET sentiment_classification = :new_value,
                                                updated_at = NOW()
                                            WHERE id = :id
                                        """),
                                        {"id": record_id, "new_value": json.dumps(data)}
                                    )

                                fixed_count += 1

                                if fixed_count <= 5:
                                    print(f"  Fixed: id={record_id}, scores={scores}, main_sentiment={main_sentiment}")

                    # Handle object format
                    elif isinstance(data, dict):
                        if 'sentiment_scores' in data and 'main_sentiment' not in data:
                            scores = data['sentiment_scores']
                            main_sentiment = calculate_main_sentiment(scores)

                            if main_sentiment:
                                data['main_sentiment'] = main_sentiment

                                if apply:
                                    import json
                                    await session.execute(
                                        text("""
                                            UPDATE comments
                                            SET sentiment_classification = :new_value,
                                                updated_at = NOW()
                                            WHERE id = :id
                                        """),
                                        {"id": record_id, "new_value": json.dumps([data])}  # Wrap in array for consistency
                                    )

                                fixed_count += 1

                                if fixed_count <= 5:
                                    print(f"  Fixed: id={record_id}, scores={scores}, main_sentiment={main_sentiment}")

                except Exception as e:
                    error_count += 1
                    if error_count <= 5:
                        print(f"  Error processing id={record_id}: {e}")

            if apply:
                await session.commit()

            offset += BATCH_SIZE
            progress = min(offset, total_to_fix)
            print(f"  Progress: {progress:,}/{total_to_fix:,} ({100*progress/total_to_fix:.1f}%)")

        print(f"\n{'Fixed' if apply else 'Would fix'}: {fixed_count:,} records")
        print(f"Errors: {error_count:,}")

        if not apply and fixed_count > 0:
            print("\nRun with --apply to apply the fixes:")
            print("  python scripts/fix_missing_main_sentiment.py --apply")

    await engine.dispose()


def parse_args():
    parser = argparse.ArgumentParser(description='Fix missing main_sentiment')
    parser.add_argument('--apply', '-a', action='store_true',
                        help='Apply the fixes (default is dry run)')
    return parser.parse_args()


def main():
    args = parse_args()
    asyncio.run(fix_missing_main_sentiment(apply=args.apply))


if __name__ == "__main__":
    main()

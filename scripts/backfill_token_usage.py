#!/usr/bin/env python3
"""
Backfill token usage for existing chat messages.

Migrates prompt_tokens/completion_tokens → input_tokens/output_tokens.
If old keys exist, copies values and removes old keys.
Otherwise, estimates with litellm.token_counter (no API calls).

Usage:
    python scripts/backfill_token_usage.py                         # Dry run
    python scripts/backfill_token_usage.py --apply                 # Apply changes
    python scripts/backfill_token_usage.py --apply --batch-size 50
    python scripts/backfill_token_usage.py --apply --limit 100     # For testing
"""

import os
import sys
import argparse
import asyncio
import json
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from litellm import token_counter

from core.config import config
from core.services.litellm_client import resolve_model_alias


DEFAULT_BATCH_SIZE = 100
DEFAULT_MODEL = "gemini/gemini-2.5-flash"


def resolve_model(metadata: Optional[dict], chat_model: Optional[str]) -> str:
    """Resolve the model to use for token counting.

    Priority:
    1. message_metadata['model'] → resolve alias
    2. chats.model → resolve alias
    3. Fallback to DEFAULT_MODEL
    """
    candidates = []

    if metadata and metadata.get("model"):
        candidates.append(metadata["model"])

    if chat_model:
        candidates.append(chat_model)

    for candidate in candidates:
        try:
            resolved = resolve_model_alias(candidate)
            if resolved and resolved != "auto":
                return resolved
        except Exception:
            continue

    return DEFAULT_MODEL


async def get_postgres_session():
    """Create async PostgreSQL session."""
    engine = create_async_engine(config.database_url, pool_recycle=3600)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, async_session


async def count_target_messages(session: AsyncSession) -> int:
    """Count assistant messages that need token backfill."""
    result = await session.execute(text("""
        SELECT COUNT(*)
        FROM chat_messages
        WHERE role = 'assistant'
          AND content IS NOT NULL
          AND (message_metadata IS NULL
               OR message_metadata->>'input_tokens' IS NULL)
    """))
    return result.scalar() or 0


async def fetch_batch(session: AsyncSession, offset: int, limit: int) -> list:
    """Fetch a batch of assistant messages needing backfill, joined with chat model."""
    result = await session.execute(text("""
        SELECT cm.id,
               cm.chat_id,
               cm.sequence,
               cm.content,
               cm.message_metadata,
               c.model AS chat_model
        FROM chat_messages cm
        JOIN chats c ON c.id = cm.chat_id
        WHERE cm.role = 'assistant'
          AND cm.content IS NOT NULL
          AND (cm.message_metadata IS NULL
               OR cm.message_metadata->>'input_tokens' IS NULL)
        ORDER BY cm.created_at
        OFFSET :offset LIMIT :limit
    """), {"offset": offset, "limit": limit})
    return result.fetchall()


async def fetch_prior_messages(session: AsyncSession, chat_id, sequence: int) -> list:
    """Fetch all messages in a chat before the given sequence number."""
    result = await session.execute(text("""
        SELECT role, content
        FROM chat_messages
        WHERE chat_id = :chat_id
          AND sequence < :sequence
          AND content IS NOT NULL
        ORDER BY sequence
    """), {"chat_id": str(chat_id), "sequence": sequence})
    return result.fetchall()


def compute_tokens(model: str, prior_rows: list, content: str) -> tuple[int, int]:
    """Compute input and output tokens using litellm.token_counter."""
    prior_messages = [{"role": row[0], "content": row[1]} for row in prior_rows]

    try:
        input_tokens = token_counter(model=model, messages=prior_messages) if prior_messages else 0
    except Exception:
        input_tokens = token_counter(model=DEFAULT_MODEL, messages=prior_messages) if prior_messages else 0

    try:
        output_tokens = token_counter(model=model, messages=[{"role": "assistant", "content": content}])
    except Exception:
        output_tokens = token_counter(model=DEFAULT_MODEL, messages=[{"role": "assistant", "content": content}])

    return input_tokens, output_tokens


async def backfill(apply: bool = False, batch_size: int = DEFAULT_BATCH_SIZE, limit: Optional[int] = None):
    """Main backfill loop."""
    print("=" * 60)
    print("Backfill Token Usage for Chat Messages")
    print("=" * 60)

    if not apply:
        print("\n*** DRY RUN MODE - No changes will be made ***\n")

    print("Connecting to PostgreSQL...")
    engine, async_session_factory = await get_postgres_session()

    async with async_session_factory() as session:
        total = await count_target_messages(session)
        effective_total = min(total, limit) if limit else total
        print(f"Messages needing backfill: {total:,}")
        if limit:
            print(f"Processing at most {limit:,} (--limit applied)")

        if total == 0:
            print("\nNothing to do!")
            await engine.dispose()
            return

        updated_count = 0
        error_count = 0
        offset = 0
        sample_shown = 0

        print(f"\nProcessing in batches of {batch_size}...")

        while offset < effective_total:
            current_limit = min(batch_size, effective_total - offset)
            rows = await fetch_batch(session, offset, current_limit)

            if not rows:
                break

            for row in rows:
                msg_id, chat_id, sequence, content, message_metadata, chat_model = row

                try:
                    if isinstance(message_metadata, str):
                        metadata = json.loads(message_metadata)
                    else:
                        metadata = message_metadata or {}

                    # If old keys exist, copy their values; otherwise estimate
                    if "prompt_tokens" in metadata and "completion_tokens" in metadata:
                        input_tokens = metadata["prompt_tokens"]
                        output_tokens = metadata["completion_tokens"]
                    else:
                        model = resolve_model(metadata, chat_model)
                        prior_rows = await fetch_prior_messages(session, chat_id, sequence)
                        input_tokens, output_tokens = compute_tokens(model, prior_rows, content)

                    total_tokens = input_tokens + output_tokens

                    new_metadata = metadata | {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": total_tokens,
                        "token_estimate": "prompt_tokens" not in metadata,
                    }

                    # Remove old keys
                    new_metadata.pop("prompt_tokens", None)
                    new_metadata.pop("completion_tokens", None)

                    if sample_shown < 5:
                        print(
                            f"  Sample: id={msg_id}, "
                            f"input={input_tokens}, output={output_tokens}, "
                            f"total={total_tokens}"
                        )
                        sample_shown += 1

                    if apply:
                        await session.execute(text("""
                            UPDATE chat_messages
                            SET message_metadata = :metadata
                            WHERE id = :id
                        """), {"id": str(msg_id), "metadata": json.dumps(new_metadata)})

                    updated_count += 1

                except Exception as e:
                    error_count += 1
                    if error_count <= 5:
                        print(f"  Error processing id={msg_id}: {e}")

            if apply:
                await session.commit()

            offset += batch_size
            progress = min(offset, effective_total)
            print(f"  Progress: {progress:,}/{effective_total:,} ({100 * progress / effective_total:.1f}%)")

        print(f"\n{'Updated' if apply else 'Would update'}: {updated_count:,} messages")
        print(f"Errors: {error_count:,}")

        if not apply and updated_count > 0:
            print("\nRun with --apply to apply the changes:")
            print("  python scripts/backfill_token_usage.py --apply")

    await engine.dispose()


def parse_args():
    parser = argparse.ArgumentParser(description="Backfill token usage for existing chat messages")
    parser.add_argument("--apply", "-a", action="store_true",
                        help="Apply the changes (default is dry run)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Number of messages per batch (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--limit", type=int, default=None,
                        help="Maximum number of messages to process (for testing)")
    return parser.parse_args()


def main():
    args = parse_args()
    asyncio.run(backfill(apply=args.apply, batch_size=args.batch_size, limit=args.limit))


if __name__ == "__main__":
    main()

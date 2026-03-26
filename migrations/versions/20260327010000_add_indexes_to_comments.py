"""Add performance indexes to comments table for smolagent SQL queries.

Indexes target the CTE filter pattern (dataset_id + has_error),
common query columns (comment_date, uid), and GIN indexes for
JSONB columns queried by the analytics agent.

Revision ID: 20260327010000
Revises: 20260316010000
Create Date: 2026-03-27
"""
from alembic import op

revision = '20260327010000'
down_revision = '20260316010000'
branch_labels = None
depends_on = None


def upgrade():
    # B-tree indexes for CTE filter and common queries
    op.create_index(
        'ix_comments_dataset_id_has_error',
        'comments',
        ['dataset_id', 'has_error'],
        if_not_exists=True,
    )
    op.create_index(
        'ix_comments_comment_date',
        'comments',
        ['comment_date'],
        if_not_exists=True,
    )
    op.create_index(
        'ix_comments_uid',
        'comments',
        ['uid'],
        if_not_exists=True,
    )

    # GIN indexes for JSON columns (cast to jsonb for GIN support)
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_comments_brand_name_gin "
        "ON comments USING gin ((brand_name::jsonb))"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_comments_sentiment_classification_gin "
        "ON comments USING gin ((sentiment_classification::jsonb))"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_comments_category_classification_gin "
        "ON comments USING gin ((category_classification::jsonb))"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_comments_product_classification_gin "
        "ON comments USING gin ((product_classification::jsonb))"
    )


def downgrade():
    op.execute("DROP INDEX IF EXISTS ix_comments_product_classification_gin")
    op.execute("DROP INDEX IF EXISTS ix_comments_category_classification_gin")
    op.execute("DROP INDEX IF EXISTS ix_comments_sentiment_classification_gin")
    op.execute("DROP INDEX IF EXISTS ix_comments_brand_name_gin")
    op.drop_index('ix_comments_uid', table_name='comments')
    op.drop_index('ix_comments_comment_date', table_name='comments')
    op.drop_index('ix_comments_dataset_id_has_error', table_name='comments')

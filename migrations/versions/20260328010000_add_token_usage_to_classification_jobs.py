"""Add token_usage to classification_jobs for LLM token tracking.

Revision ID: 20260328010000
Revises: 20260327010000
Create Date: 2026-03-28
"""
from alembic import op
import sqlalchemy as sa

revision = '20260328010000'
down_revision = '20260327010000'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('classification_jobs', sa.Column('token_usage', sa.JSON(), nullable=True))


def downgrade():
    op.drop_column('classification_jobs', 'token_usage')

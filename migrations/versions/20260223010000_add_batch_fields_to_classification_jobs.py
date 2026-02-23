"""add batch fields to classification_jobs

Revision ID: 20260223010000
Revises: 20260113010000
Create Date: 2026-02-23 01:00:00.000000

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = '20260223010000'
down_revision = '20260113010000'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('classification_jobs',
        sa.Column('is_batch_mode', sa.Boolean(), server_default='false', nullable=False))
    op.add_column('classification_jobs',
        sa.Column('gemini_batch_job_name', sa.String(500), nullable=True))


def downgrade():
    op.drop_column('classification_jobs', 'gemini_batch_job_name')
    op.drop_column('classification_jobs', 'is_batch_mode')

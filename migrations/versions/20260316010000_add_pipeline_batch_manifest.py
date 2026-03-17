"""Add batch_manifest and completed_batches to classification_jobs for pipeline.

Revision ID: 20260316010000
Revises: b5ea126ad5e1
Create Date: 2026-03-16
"""
from alembic import op
import sqlalchemy as sa

revision = '20260316010000'
down_revision = 'b5ea126ad5e1'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('classification_jobs', sa.Column('batch_manifest', sa.JSON(), nullable=True))
    op.add_column('classification_jobs', sa.Column('completed_batches', sa.Integer(), nullable=False, server_default='0'))


def downgrade():
    op.drop_column('classification_jobs', 'completed_batches')
    op.drop_column('classification_jobs', 'batch_manifest')

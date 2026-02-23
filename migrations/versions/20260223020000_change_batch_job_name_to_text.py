"""change batch job name to text

Revision ID: 20260223020000
Revises: 20260223010000
Create Date: 2026-02-23 02:00:00.000000

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = '20260223020000'
down_revision = '20260223010000'
branch_labels = None
depends_on = None


def upgrade():
    op.alter_column(
        'classification_jobs',
        'gemini_batch_job_name',
        type_=sa.Text(),
        existing_type=sa.String(500),
        existing_nullable=True,
    )


def downgrade():
    op.alter_column(
        'classification_jobs',
        'gemini_batch_job_name',
        type_=sa.String(500),
        existing_type=sa.Text(),
        existing_nullable=True,
    )

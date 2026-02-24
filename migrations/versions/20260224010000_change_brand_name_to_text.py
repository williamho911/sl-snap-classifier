"""change brand_name to text in classification_jobs

Revision ID: 20260224010000
Revises: 20260223020000
Create Date: 2026-02-24 01:00:00.000000

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = '20260224010000'
down_revision = '20260223020000'
branch_labels = None
depends_on = None


def upgrade():
    op.alter_column(
        'classification_jobs',
        'brand_name',
        type_=sa.Text(),
        existing_type=sa.String(255),
        existing_nullable=True,
    )


def downgrade():
    op.alter_column(
        'classification_jobs',
        'brand_name',
        type_=sa.String(255),
        existing_type=sa.Text(),
        existing_nullable=True,
    )

"""add filter_options to datasets

Revision ID: 20260226010000
Revises: 20260224010000
Create Date: 2026-02-26 01:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSON

# revision identifiers, used by Alembic.
revision = '20260226010000'
down_revision = '20260224010000'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('datasets', sa.Column('filter_options', JSON, nullable=True))


def downgrade():
    op.drop_column('datasets', 'filter_options')

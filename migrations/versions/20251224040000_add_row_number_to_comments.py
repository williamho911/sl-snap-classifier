"""add row_number to comments

Revision ID: h7k8l9m0n1o2
Revises: g6j7k8l9m0n1
Create Date: 2025-12-24 04:00:00.000000

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = 'h7k8l9m0n1o2'
down_revision = 'g6j7k8l9m0n1'
branch_labels = None
depends_on = None


def upgrade():
    # Add row_number column to track original row from file
    op.add_column('comments', sa.Column('row_number', sa.BigInteger(), nullable=True))


def downgrade():
    op.drop_column('comments', 'row_number')

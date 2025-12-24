"""add error tracking to comments

Revision ID: g6j7k8l9m0n1
Revises: f5i6j7k8l9m0
Create Date: 2025-12-24 03:00:00.000000

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = 'g6j7k8l9m0n1'
down_revision = 'f5i6j7k8l9m0'
branch_labels = None
depends_on = None


def upgrade():
    # Add has_error boolean column with default False
    op.add_column('comments', sa.Column('has_error', sa.Boolean(), nullable=False, server_default='false'))

    # Add error_message text column
    op.add_column('comments', sa.Column('error_message', sa.Text(), nullable=True))

    # Make comment_message nullable to allow saving records with errors
    op.alter_column('comments', 'comment_message', nullable=True)


def downgrade():
    # Remove error tracking columns
    op.drop_column('comments', 'error_message')
    op.drop_column('comments', 'has_error')

    # Make comment_message non-nullable again
    op.alter_column('comments', 'comment_message', nullable=False)

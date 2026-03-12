"""add active_query_id to chats

Revision ID: b5ea126ad5e1
Revises: 20260226010000
Create Date: 2026-03-12 13:11:16.944256

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = 'b5ea126ad5e1'
down_revision = '20260226010000'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('chats', sa.Column('active_query_id', sa.String(length=36), nullable=True))


def downgrade():
    op.drop_column('chats', 'active_query_id')

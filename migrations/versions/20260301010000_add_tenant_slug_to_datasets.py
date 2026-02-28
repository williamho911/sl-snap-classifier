"""add tenant_slug to datasets

Revision ID: 20260301010000
Revises: 20260226010000
Create Date: 2026-03-01 01:00:00.000000

"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = '20260301010000'
down_revision = '20260226010000'
branch_labels = None
depends_on = None


def upgrade():
    # Add tenant_slug column with server default so existing rows get 'default'
    op.add_column(
        'datasets',
        sa.Column('tenant_slug', sa.String(255), nullable=False, server_default='default'),
    )
    op.create_index('ix_datasets_tenant_slug', 'datasets', ['tenant_slug'])

    # Backfill: existing data belongs to the 'cmrs' tenant
    op.execute("UPDATE datasets SET tenant_slug = 'cmrs'")


def downgrade():
    op.drop_index('ix_datasets_tenant_slug', table_name='datasets')
    op.drop_column('datasets', 'tenant_slug')

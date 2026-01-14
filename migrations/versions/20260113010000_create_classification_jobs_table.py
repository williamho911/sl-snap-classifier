"""create classification_jobs table

Revision ID: 20260113010000
Revises: 20260109010000
Create Date: 2026-01-13 01:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '20260113010000'
down_revision = 'c1f2e3d4a5b6'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'classification_jobs',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('celery_task_id', sa.String(255), nullable=False),
        sa.Column('status', sa.String(50), nullable=False, server_default='PENDING'),

        # Job configuration
        sa.Column('s3_file_key', sa.String(500), nullable=False),
        sa.Column('dataset_name', sa.String(255), nullable=True),
        sa.Column('batch_size', sa.Integer(), nullable=True, server_default='100'),
        sa.Column('save_to_database', sa.String(10), nullable=True, server_default='true'),

        # Progress tracking
        sa.Column('total_rows', sa.BigInteger(), nullable=True, server_default='0'),
        sa.Column('processed_rows', sa.BigInteger(), nullable=True, server_default='0'),
        sa.Column('total_batches', sa.Integer(), nullable=True, server_default='0'),
        sa.Column('current_batch', sa.Integer(), nullable=True, server_default='0'),
        sa.Column('progress_percentage', sa.Integer(), nullable=True, server_default='0'),

        # Results summary
        sa.Column('total_saved_comments', sa.BigInteger(), nullable=True, server_default='0'),
        sa.Column('valid_records', sa.BigInteger(), nullable=True, server_default='0'),
        sa.Column('invalid_records', sa.BigInteger(), nullable=True, server_default='0'),
        sa.Column('brand_name', sa.String(255), nullable=True),
        sa.Column('country', sa.String(50), nullable=True),

        # Timing
        sa.Column('started_at', sa.DateTime(), nullable=True),
        sa.Column('completed_at', sa.DateTime(), nullable=True),
        sa.Column('processing_time_seconds', sa.Integer(), nullable=True),

        # Error handling
        sa.Column('error_message', sa.Text(), nullable=True),

        # Full results JSON
        sa.Column('results', postgresql.JSON(astext_type=sa.Text()), nullable=True),
        sa.Column('validation_summary', postgresql.JSON(astext_type=sa.Text()), nullable=True),

        # Timestamps
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.text('now()')),
        sa.Column('updated_at', sa.DateTime(), nullable=False, server_default=sa.text('now()')),

        sa.PrimaryKeyConstraint('id')
    )

    # Create index on celery_task_id for fast lookups
    op.create_index('ix_classification_jobs_celery_task_id', 'classification_jobs', ['celery_task_id'], unique=True)

    # Create index on status for filtering
    op.create_index('ix_classification_jobs_status', 'classification_jobs', ['status'])

    # Create index on created_at for ordering
    op.create_index('ix_classification_jobs_created_at', 'classification_jobs', ['created_at'])

    # Create function for updated_at trigger
    op.execute("""
        CREATE OR REPLACE FUNCTION update_classification_jobs_updated_at()
        RETURNS TRIGGER AS $$
        BEGIN
            NEW.updated_at = NOW();
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
    """)

    # Create trigger for updated_at
    op.execute("""
        CREATE TRIGGER trigger_update_classification_jobs_updated_at
        BEFORE UPDATE ON classification_jobs
        FOR EACH ROW
        EXECUTE FUNCTION update_classification_jobs_updated_at()
    """)


def downgrade():
    op.execute("DROP TRIGGER IF EXISTS trigger_update_classification_jobs_updated_at ON classification_jobs")
    op.execute("DROP FUNCTION IF EXISTS update_classification_jobs_updated_at()")
    op.drop_index('ix_classification_jobs_created_at', table_name='classification_jobs')
    op.drop_index('ix_classification_jobs_status', table_name='classification_jobs')
    op.drop_index('ix_classification_jobs_celery_task_id', table_name='classification_jobs')
    op.drop_table('classification_jobs')

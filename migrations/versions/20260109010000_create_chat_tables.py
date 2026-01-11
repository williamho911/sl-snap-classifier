"""create chat tables for AMA conversation history

Revision ID: c1f2e3d4a5b6
Revises: 20251224040000
Create Date: 2026-01-09 01:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = 'c1f2e3d4a5b6'
down_revision = 'h7k8l9m0n1o2'
branch_labels = None
depends_on = None


def upgrade():
    # Create chats table
    op.create_table('chats',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('title', sa.String(length=500), nullable=False),
        sa.Column('model', sa.String(length=100), nullable=True),
        sa.Column('filters', postgresql.JSON(astext_type=sa.Text()), nullable=True),
        sa.Column('is_archived', sa.Boolean(), nullable=False, server_default='false'),
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.text('now()')),
        sa.Column('updated_at', sa.DateTime(), nullable=False, server_default=sa.text('now()')),
        sa.PrimaryKeyConstraint('id')
    )

    # Create indexes for chats table
    op.create_index('idx_chats_user_id', 'chats', ['user_id'])
    op.create_index('idx_chats_created_at', 'chats', ['created_at'])
    op.create_index('idx_chats_is_archived', 'chats', ['is_archived'])
    # Composite index for common query pattern: user's active chats sorted by date
    op.create_index('idx_chats_user_active_recent', 'chats', ['user_id', 'is_archived', 'created_at'])

    # Create chat_messages table
    op.create_table('chat_messages',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('chat_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('role', sa.String(length=20), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('thinking', sa.Text(), nullable=True),
        sa.Column('message_metadata', postgresql.JSON(astext_type=sa.Text()), nullable=True),
        sa.Column('sequence', sa.Integer(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.text('now()')),
        sa.ForeignKeyConstraint(['chat_id'], ['chats.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id')
    )

    # Create indexes for chat_messages table
    op.create_index('idx_chat_messages_chat_id', 'chat_messages', ['chat_id'])
    op.create_index('idx_chat_messages_sequence', 'chat_messages', ['chat_id', 'sequence'])
    op.create_index('idx_chat_messages_created_at', 'chat_messages', ['created_at'])

    # Create trigger function for auto-updating updated_at on chats
    op.execute("""
        CREATE OR REPLACE FUNCTION update_chats_updated_at()
        RETURNS TRIGGER AS $$
        BEGIN
            NEW.updated_at = now();
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
    """)

    # Create trigger to auto-update updated_at
    op.execute("""
        CREATE TRIGGER chats_updated_at_trigger
        BEFORE UPDATE ON chats
        FOR EACH ROW
        EXECUTE FUNCTION update_chats_updated_at();
    """)


def downgrade():
    # Drop trigger and function
    op.execute("DROP TRIGGER IF EXISTS chats_updated_at_trigger ON chats;")
    op.execute("DROP FUNCTION IF EXISTS update_chats_updated_at();")

    # Drop indexes for chat_messages
    op.drop_index('idx_chat_messages_created_at', table_name='chat_messages')
    op.drop_index('idx_chat_messages_sequence', table_name='chat_messages')
    op.drop_index('idx_chat_messages_chat_id', table_name='chat_messages')

    # Drop chat_messages table
    op.drop_table('chat_messages')

    # Drop indexes for chats
    op.drop_index('idx_chats_user_active_recent', table_name='chats')
    op.drop_index('idx_chats_is_archived', table_name='chats')
    op.drop_index('idx_chats_created_at', table_name='chats')
    op.drop_index('idx_chats_user_id', table_name='chats')

    # Drop chats table
    op.drop_table('chats')

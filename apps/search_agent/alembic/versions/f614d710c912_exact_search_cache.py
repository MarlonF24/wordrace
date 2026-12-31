"""Move embeddings into search and add proved results without copying vectors."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "f614d710c912"
down_revision = "ceed1a3937b0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create the cache schema and table; existing application histories stay intact."""
    op.execute("SET LOCAL lock_timeout = '5s'")
    op.execute('CREATE SCHEMA IF NOT EXISTS search')
    # Moving the table preserves its rows, foreign key and HNSW index without copying vectors.
    op.execute('ALTER TABLE ml.embeddings SET SCHEMA search')
    op.create_table('exact_results',
        sa.Column('key', sa.Text(), primary_key=True),
        sa.Column('result', postgresql.JSONB(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        schema='search')


def downgrade() -> None:
    """Discard reusable cache rows, retaining the schema and all source/player data."""
    op.drop_table('exact_results', schema='search')
    op.execute('ALTER TABLE search.embeddings SET SCHEMA ml')

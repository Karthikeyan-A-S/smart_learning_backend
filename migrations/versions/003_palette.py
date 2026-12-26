"""Remember the workspace palette for each account."""
from alembic import op

revision = "003_palette"
down_revision = "002_models"


def upgrade():
    op.execute("ALTER TABLE accounts ADD COLUMN palette text NOT NULL DEFAULT 'violet'")


def downgrade():
    op.execute("ALTER TABLE accounts DROP COLUMN palette")

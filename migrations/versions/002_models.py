"""Model selection shared by the API and extraction worker."""
from alembic import op

revision = "002_models"
down_revision = "001_classrooms"


def upgrade():
    op.execute("CREATE TABLE model_settings(provider text PRIMARY KEY, model text NOT NULL)")


def downgrade():
    op.execute("DROP TABLE model_settings")

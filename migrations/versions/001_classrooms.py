"""Course membership, ownership and published snapshots."""
from alembic import op

revision = '001_classrooms'
down_revision = None


def upgrade():
    op.execute("""
    CREATE TABLE accounts (
      id serial PRIMARY KEY, name text NOT NULL, email text UNIQUE NOT NULL,
      registration text UNIQUE, password text NOT NULL,
      role text NOT NULL CHECK(role IN ('admin','teacher','student')), active boolean DEFAULT true NOT NULL
    );
    CREATE TABLE sessions (
      token text PRIMARY KEY, account int REFERENCES accounts ON DELETE CASCADE NOT NULL,
      expires timestamptz DEFAULT now()+interval '7 days'
    );
    CREATE TABLE classrooms (id serial PRIMARY KEY, name text NOT NULL, owner int REFERENCES accounts NOT NULL);
    CREATE TABLE members (room int REFERENCES classrooms ON DELETE CASCADE,
      student int REFERENCES accounts ON DELETE CASCADE, PRIMARY KEY(room,student));
    CREATE TABLE courses (id serial PRIMARY KEY, name text NOT NULL, owner int REFERENCES accounts NOT NULL);
    CREATE TABLE documents (
      job text PRIMARY KEY, owner int REFERENCES accounts, name text NOT NULL,
      kind text NOT NULL CHECK(kind IN ('pdf','image')), source jsonb
    );
    CREATE TABLE experiments (
      id serial PRIMARY KEY, course int REFERENCES courses ON DELETE CASCADE NOT NULL,
      title text NOT NULL, position int NOT NULL, job text REFERENCES documents,
      source jsonb NOT NULL, draft jsonb NOT NULL, version int DEFAULT 1 NOT NULL,
      published jsonb, published_version int, share_pdf boolean DEFAULT false NOT NULL,
      UNIQUE(course,id)
    );
    CREATE TABLE lesson_history (
      experiment int REFERENCES experiments ON DELETE CASCADE, version int, snapshot jsonb NOT NULL,
      created timestamptz DEFAULT now(), PRIMARY KEY(experiment,version)
    );
    CREATE TABLE grants (
      id serial PRIMARY KEY, course int REFERENCES courses ON DELETE CASCADE NOT NULL,
      experiment int, room int REFERENCES classrooms ON DELETE CASCADE, student int REFERENCES accounts ON DELETE CASCADE,
      FOREIGN KEY(course,experiment) REFERENCES experiments(course,id) ON DELETE CASCADE,
      CHECK(num_nonnulls(room,student)=1), UNIQUE NULLS NOT DISTINCT(course,experiment,room,student)
    );
    CREATE TABLE netlists (
      owner int NOT NULL, id text NOT NULL, revision int NOT NULL, netlist jsonb NOT NULL,
      samples int NOT NULL, saved_at timestamptz DEFAULT now(), PRIMARY KEY(owner,id,revision)
    );
    CREATE TABLE audit (id bigserial PRIMARY KEY, actor int REFERENCES accounts, action text, detail text, created timestamptz DEFAULT now());
    CREATE TABLE imports (name text PRIMARY KEY);
    """)


def downgrade():
    raise RuntimeError("Restore the pre-upgrade backup to roll back the classroom schema.")

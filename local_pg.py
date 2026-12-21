"""Optional Windows-only, loopback PostgreSQL for development."""
import os
import secrets
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data"
BIN = ROOT / "pg-tools/node_modules/@embedded-postgres/windows-x64/native/bin"
DB = ROOT / "classroom-pg"
PASSWORD = ROOT / "local-pg-password"
PORT = 55437


def local_url():
    if not (BIN / "pg_ctl.exe").exists():
        raise RuntimeError("Set CLASSROOM_DATABASE_URL or install the Windows runtime described in README.md")
    if not PASSWORD.exists():
        with PASSWORD.open("x") as f:
            f.write(secrets.token_urlsafe(36))
    if not (DB / "PG_VERSION").exists():
        subprocess.run([BIN/"initdb.exe", "-D", DB, "-U", "lab", "-A", "scram-sha-256",
                        "--pwfile", PASSWORD, "--encoding=UTF8", "--locale=C"], check=True)
    ctl = [BIN/"pg_ctl.exe", "-D", DB]
    if subprocess.run(ctl+["status"], capture_output=True).returncode:
        subprocess.run(ctl+["-l", ROOT/"local-pg.log", "-o", f"-p {PORT} -h 127.0.0.1", "-w", "start"], check=True)
    return f"postgresql+psycopg://lab:{PASSWORD.read_text().strip()}@127.0.0.1:{PORT}/postgres"


if __name__ == "__main__":
    from sqlalchemy import create_engine, text
    with create_engine(local_url()).connect() as db:
        print(db.scalar(text("SELECT version()")))

"""Backend configuration. Defaults run anywhere (SQLite + in-process vector
store); production swaps to Postgres + Qdrant via environment variables.

Values may also be supplied via a `.env` file in the project root
(see .env.example). Real environment variables always win over .env.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # echo-project/


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader (no extra dependency). Does not override real env."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")

DATA_DIR = Path(os.getenv("ECHO_DATA_DIR", BASE_DIR / "data"))
EVIDENCE_DIR = DATA_DIR / "evidence"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
RECORDINGS_DIR = DATA_DIR / "recordings"

DATABASE_URL = os.getenv("ECHO_DATABASE_URL", f"sqlite:///{DATA_DIR}/echo.db")
# e.g. postgresql+psycopg://echo:echo@localhost:5432/echo

VECTOR_BACKEND = os.getenv("ECHO_VECTOR_BACKEND", "local")   # local | qdrant
QDRANT_URL = os.getenv("ECHO_QDRANT_URL", "http://localhost:6333")

API_KEY = os.getenv("ECHO_API_KEY", "dev-key")
MAX_UPLOAD_MB = float(os.getenv("ECHO_MAX_UPLOAD_MB", "250"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
DEFAULT_IMPORT_PROCESS_FPS = float(os.getenv("ECHO_IMPORT_PROCESS_FPS", "2.0"))

for d in (DATA_DIR, EVIDENCE_DIR, SNAPSHOT_DIR, RECORDINGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

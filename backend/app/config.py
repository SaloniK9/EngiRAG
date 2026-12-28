import math
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from .env without overwriting existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = Path(os.getenv("RAG_DATA_DIR", PROJECT_ROOT / "backend" / "data"))
DATABASE_PATH = DATA_DIR / "rag.sqlite3"
UPLOADS_DIR = DATA_DIR / "uploads"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "nomic-embed-text")
GENERATION_PROVIDER = os.getenv("RAG_GENERATION_PROVIDER", "ollama").strip().casefold()
OPENAI_API_KEY = os.getenv("EngiRag") or os.getenv("OPENAI_API_KEY") or ""
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
GENERATION_MODEL = os.getenv(
    "RAG_GENERATION_MODEL",
    OPENAI_MODEL if GENERATION_PROVIDER == "openai" else "qwen2.5:7b",
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-helium")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 600


def get_ollama_timeout_seconds() -> float:
    value = os.getenv(
        "RAG_OLLAMA_TIMEOUT_SECONDS",
        str(DEFAULT_OLLAMA_TIMEOUT_SECONDS),
    )
    try:
        timeout = float(value)
    except ValueError as error:
        raise ValueError(
            "RAG_OLLAMA_TIMEOUT_SECONDS must be a positive finite number."
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            "RAG_OLLAMA_TIMEOUT_SECONDS must be a positive finite number."
        )
    return timeout

import math
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", PROJECT_ROOT / "backend" / "data"))
DATABASE_PATH = DATA_DIR / "rag.sqlite3"
UPLOADS_DIR = DATA_DIR / "uploads"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "nomic-embed-text")
GENERATION_MODEL = os.getenv("RAG_GENERATION_MODEL", "qwen2.5:7b")
GENERATION_PROVIDER = os.getenv("RAG_GENERATION_PROVIDER", "ollama").strip().casefold()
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

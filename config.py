import math
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    data_folder: Path
    db_folder: Path
    ollama_base_url: str
    embedding_model: str
    llm_model: str
    reranker_model: str
    chunk_size: int
    chunk_overlap: int
    final_k: int
    fetch_k: int
    max_history_turns: int
    llm_temperature: float
    source_excerpt_length: int


def load_settings(env_file=None) -> Settings:
    if env_file is None:
        env_file = ROOT / ".env"
    values = {**dotenv_values(env_file, interpolate=False), **os.environ}

    def read(key, default, convert=str):
        raw = (values.get(key, default) or "").strip()
        if not raw:
            raise ValueError(f"{key} cannot be empty")
        try:
            return convert(raw)
        except ValueError:
            raise ValueError(f"Invalid {key}") from None

    def path(value):
        return (ROOT / Path(value).expanduser()).resolve()

    s = Settings(
        data_folder=read("DATA_FOLDER", "data", path),
        db_folder=read("DB_FOLDER", "db", path),
        ollama_base_url=read("OLLAMA_BASE_URL", "http://localhost:11434"),
        embedding_model=read("EMBEDDING_MODEL", "nomic-embed-text"),
        llm_model=read("LLM_MODEL", "mistral"),
        reranker_model=read("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        chunk_size=read("CHUNK_SIZE", "500", int),
        chunk_overlap=read("CHUNK_OVERLAP", "100", int),
        final_k=read("FINAL_K", "3", int),
        fetch_k=read("FETCH_K", "10", int),
        max_history_turns=read("MAX_HISTORY_TURNS", "4", int),
        llm_temperature=read("LLM_TEMPERATURE", "0", float),
        source_excerpt_length=read("SOURCE_EXCERPT_LENGTH", "300", int),
    )
    url = urlsplit(s.ollama_base_url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.port == 0
        or url.username is not None
        or url.query
        or url.fragment
        or any(c.isspace() for c in s.ollama_base_url)
    ):
        raise ValueError("Invalid OLLAMA_BASE_URL")
    if not 0 <= s.chunk_overlap < s.chunk_size:
        raise ValueError("Require 0 <= CHUNK_OVERLAP < CHUNK_SIZE")
    if not 0 < s.final_k <= s.fetch_k:
        raise ValueError("Require 0 < FINAL_K <= FETCH_K")
    if min(s.max_history_turns, s.source_excerpt_length) <= 0:
        raise ValueError("MAX_HISTORY_TURNS and SOURCE_EXCERPT_LENGTH must be positive")
    if not math.isfinite(s.llm_temperature) or s.llm_temperature < 0:
        raise ValueError("LLM_TEMPERATURE must be finite and nonnegative")
    return s

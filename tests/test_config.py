import pytest

from config import Settings, load_settings

pytestmark = pytest.mark.unit


def test_defaults(cfg, tmp_path):
    assert cfg == Settings(
        tmp_path / "data",
        tmp_path / "db",
        "http://localhost:11434",
        "nomic-embed-text",
        "mistral",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        500,
        100,
        3,
        10,
        4,
        0,
        300,
    )


def test_precedence(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("DATA_FOLDER=pages\nFINAL_K=2\nLLM_TEMPERATURE=0.25")
    monkeypatch.setenv("FINAL_K", "5")
    monkeypatch.setenv("DB_FOLDER", str(tmp_path / "index"))
    cfg = load_settings()
    assert cfg.data_folder == tmp_path / "pages"
    assert cfg.db_folder == tmp_path / "index"
    assert cfg.final_k == 5 and cfg.llm_temperature == 0.25


@pytest.mark.parametrize(
    "name,value",
    [
        ("CHUNK_SIZE", "0"),
        ("CHUNK_SIZE", "large"),
        ("CHUNK_OVERLAP", "-1"),
        ("CHUNK_OVERLAP", "500"),
        ("FINAL_K", "0"),
        ("FETCH_K", "2"),
        ("MAX_HISTORY_TURNS", "0"),
        ("SOURCE_EXCERPT_LENGTH", "-1"),
        ("LLM_TEMPERATURE", "nan"),
        ("LLM_TEMPERATURE", "-1"),
        ("LLM_TEMPERATURE", "hot"),
        ("OLLAMA_BASE_URL", "ftp://host"),
        ("OLLAMA_BASE_URL", "http://"),
        ("LLM_MODEL", " "),
        ("DB_FOLDER", ""),
    ],
)
def test_invalid(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        load_settings()


def test_missing_value(tmp_path):
    (tmp_path / ".env").write_text("EMBEDDING_MODEL")
    with pytest.raises(ValueError, match="EMBEDDING_MODEL"):
        load_settings()

import os
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

# Unit tests use the deterministic hashing embedder and heuristic contradiction
# detection so they run fast and offline. Tests marked `real_model` use the real
# sentence-transformers model.
os.environ.setdefault("TRUSTBENCH_EMBEDDING_BACKEND", "hashing")
os.environ.setdefault("TRUSTBENCH_NLI_ENABLED", "false")

SAMPLE_DOCS = BACKEND.parent / "data" / "sample_docs"


@pytest.fixture
def tmp_settings(tmp_path, monkeypatch):
    from app.core import config

    monkeypatch.setenv("TRUSTBENCH_DATA_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("TRUSTBENCH_MODELS_DIR", str(tmp_path / "models"))
    config.get_settings.cache_clear()
    s = config.get_settings()
    yield s
    config.get_settings.cache_clear()


@pytest.fixture
def db(tmp_path):
    from app.db.database import Database

    d = Database(tmp_path / "test.db")
    yield d
    d.close()


@pytest.fixture
def embedder():
    from app.rag.embeddings import HashingEmbedder

    return HashingEmbedder()


@pytest.fixture
def kb(db, embedder):
    from app.rag.knowledge_base import KnowledgeBase

    return KnowledgeBase(db, embedder)


@pytest.fixture(scope="session")
def real_embedder():
    from app.rag.embeddings import build_embedder

    return build_embedder("sentence-transformers", "sentence-transformers/all-MiniLM-L6-v2")


@pytest.fixture(scope="session")
def real_kb(tmp_path_factory, real_embedder):
    from app.db.database import Database
    from app.rag.knowledge_base import KnowledgeBase

    db = Database(tmp_path_factory.mktemp("kb") / "kb.db")
    kb = KnowledgeBase(db, real_embedder)
    for p in sorted(SAMPLE_DOCS.glob("*.txt")):
        kb.add_document(p.name, p.read_bytes(), 600, 100)
    return kb

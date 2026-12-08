"""Application configuration loaded from environment variables / .env.

Static settings (paths, model names) live here. Tunable pipeline settings
(top_k, chunk size, generation mode...) are stored in SQLite so they can be
changed from the Settings page at runtime; see app/db/settings_repo.py.
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="TRUSTBENCH_", extra="ignore")

    data_dir: Path = PROJECT_ROOT / "data" / "runtime"
    models_dir: Path = PROJECT_ROOT / "models"
    sample_docs_dir: Path = PROJECT_ROOT / "data" / "sample_docs"

    # "sentence-transformers" (default) or "hashing" (tiny deterministic
    # embedder used only to make unit tests fast/offline).
    embedding_backend: str = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Optional NLI cross-encoder used for contradiction detection.
    # If disabled or it fails to load, a transparent heuristic is used instead.
    nli_enabled: bool = True
    nli_model: str = "cross-encoder/nli-deberta-v3-xsmall"

    ollama_base_url: str = "http://localhost:11434"

    max_upload_mb: int = 20
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "trustbench.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def classifier_path(self) -> Path:
        return self.models_dir / "reliability_classifier.joblib"


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    s.models_dir.mkdir(parents=True, exist_ok=True)
    return s

"""Runtime-tunable pipeline settings persisted in SQLite."""
import json

from app.db.database import Database

DEFAULTS: dict = {
    "top_k": 4,
    "chunk_size": 600,
    "chunk_overlap": 100,
    "generation_mode": "extractive",      # extractive | ollama
    "ollama_model": "llama3.2:3b",
    "min_retrieval_score": 0.25,          # below this cosine score, evidence is "insufficient"
    "min_keyword_coverage": 0.5,          # abstain if fewer key question terms appear in the context
    "max_answer_sentences": 3,
    "injection_filter": True,             # drop flagged chunks from the answer context
}


class SettingsRepo:
    def __init__(self, db: Database):
        self.db = db

    def get_all(self) -> dict:
        stored = {r["key"]: json.loads(r["value"]) for r in self.db.query("SELECT key, value FROM settings")}
        return {**DEFAULTS, **stored}

    def update(self, values: dict) -> dict:
        unknown = set(values) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown settings: {sorted(unknown)}")
        with self.db.tx() as c:
            for k, v in values.items():
                c.execute(
                    "INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (k, json.dumps(v)),
                )
        return self.get_all()

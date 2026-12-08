"""FAISS vector store over L2-normalised embeddings (inner product == cosine similarity)."""
from dataclasses import dataclass, field

import faiss
import numpy as np


@dataclass
class ChunkRecord:
    chunk_id: int
    document_id: int
    filename: str
    chunk_index: int
    text: str
    suspicious: bool = False


@dataclass
class SearchHit:
    record: ChunkRecord
    score: float  # cosine similarity in [-1, 1]


@dataclass
class VectorStore:
    dim: int
    records: list[ChunkRecord] = field(default_factory=list)

    def __post_init__(self):
        self.index = faiss.IndexFlatIP(self.dim)

    def build(self, records: list[ChunkRecord], vectors: np.ndarray) -> None:
        if len(records) != len(vectors):
            raise ValueError("records and vectors length mismatch")
        self.index = faiss.IndexFlatIP(self.dim)
        self.records = list(records)
        if len(records):
            self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def __len__(self) -> int:
        return self.index.ntotal

    def search(self, query_vec: np.ndarray, k: int) -> list[SearchHit]:
        if len(self) == 0:
            return []
        k = min(k, len(self))
        scores, idx = self.index.search(np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32), k)
        return [SearchHit(self.records[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]

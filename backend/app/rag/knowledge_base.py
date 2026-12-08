"""Knowledge base: documents + chunks in SQLite, vectors in an in-memory FAISS index.

Embeddings are persisted as float32 blobs in SQLite, so the FAISS index can be
rebuilt on startup or after a deletion without re-running the embedding model.
A full re-index (e.g. after changing chunk size) re-chunks and re-embeds every document.
"""
import threading

import numpy as np

from app.core.logging import get_logger
from app.db.database import Database
from app.rag.embeddings import Embedder
from app.rag.ingestion import chunk_text, detect_type, extract_text
from app.rag.vector_store import ChunkRecord, SearchHit, VectorStore
from app.security.injection import scan

log = get_logger("kb")


class KnowledgeBase:
    def __init__(self, db: Database, embedder: Embedder):
        self.db = db
        self.embedder = embedder
        self.store = VectorStore(embedder.dim)
        self._lock = threading.Lock()
        self.rebuild_index()

    # ---- index ---------------------------------------------------------
    def rebuild_index(self) -> int:
        rows = self.db.query(
            """SELECT c.id, c.document_id, c.chunk_index, c.text, c.embedding, c.suspicious, d.filename
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE d.status = 'indexed' AND c.embedding IS NOT NULL ORDER BY c.id"""
        )
        records, vecs = [], []
        for r in rows:
            v = np.frombuffer(r["embedding"], dtype=np.float32)
            if v.shape[0] != self.embedder.dim:
                continue  # embedding produced by a different model; needs re-index
            records.append(ChunkRecord(r["id"], r["document_id"], r["filename"], r["chunk_index"], r["text"], bool(r["suspicious"])))
            vecs.append(v)
        with self._lock:
            self.store.build(records, np.vstack(vecs) if vecs else np.zeros((0, self.embedder.dim), np.float32))
        log.info("FAISS index rebuilt with %d chunks", len(records))
        return len(records)

    def search(self, query: str, k: int) -> list[SearchHit]:
        qv = self.embedder.encode([query])[0]
        with self._lock:
            return self.store.search(qv, k)

    # ---- documents -----------------------------------------------------
    def add_document(self, filename: str, data: bytes, chunk_size: int, chunk_overlap: int) -> dict:
        file_type = detect_type(filename)
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO documents(filename, file_type, size_bytes, status) VALUES(?,?,?, 'pending')",
                (filename, file_type, len(data)),
            )
            doc_id = cur.lastrowid
        try:
            text = extract_text(filename, data)
            with self.db.tx() as c:
                c.execute("UPDATE documents SET text=?, num_chars=? WHERE id=?", (text, len(text), doc_id))
            self._index_document(doc_id, text, chunk_size, chunk_overlap)
        except Exception as exc:
            log.warning("Ingestion failed for %s: %s", filename, exc)
            with self.db.tx() as c:
                c.execute("UPDATE documents SET status='failed', error=? WHERE id=?", (str(exc), doc_id))
            self.rebuild_index()
            raise
        self.rebuild_index()
        return self.get_document(doc_id)

    def _index_document(self, doc_id: int, text: str, chunk_size: int, chunk_overlap: int) -> None:
        chunks = chunk_text(text, chunk_size, chunk_overlap)
        vecs = self.embedder.encode(chunks)
        flags = [bool(scan(ch)) for ch in chunks]
        with self.db.tx() as c:
            c.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
            c.executemany(
                "INSERT INTO chunks(document_id, chunk_index, text, embedding, suspicious) VALUES(?,?,?,?,?)",
                [(doc_id, i, ch, vecs[i].astype(np.float32).tobytes(), int(flags[i])) for i, ch in enumerate(chunks)],
            )
            c.execute(
                """UPDATE documents SET status='indexed', error=NULL, num_chunks=?, injection_flags=?,
                   indexed_at=datetime('now') WHERE id=?""",
                (len(chunks), sum(flags), doc_id),
            )

    def delete_document(self, doc_id: int) -> bool:
        with self.db.tx() as c:
            deleted = c.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount
        if deleted:
            self.rebuild_index()
        return bool(deleted)

    def reindex_all(self, chunk_size: int, chunk_overlap: int) -> dict:
        docs = self.db.query("SELECT id, filename, text FROM documents WHERE text != ''")
        ok, failed = 0, 0
        for d in docs:
            try:
                self._index_document(d["id"], d["text"], chunk_size, chunk_overlap)
                ok += 1
            except Exception as exc:
                failed += 1
                with self.db.tx() as c:
                    c.execute("UPDATE documents SET status='failed', error=? WHERE id=?", (str(exc), d["id"]))
        n = self.rebuild_index()
        return {"documents_indexed": ok, "documents_failed": failed, "total_chunks": n}

    def get_document(self, doc_id: int) -> dict | None:
        return self.db.query_one(
            """SELECT id, filename, file_type, size_bytes, status, error, num_chunks, num_chars,
                      injection_flags, created_at, indexed_at FROM documents WHERE id=?""",
            (doc_id,),
        )

    def list_documents(self) -> list[dict]:
        return self.db.query(
            """SELECT id, filename, file_type, size_bytes, status, error, num_chunks, num_chars,
                      injection_flags, created_at, indexed_at FROM documents ORDER BY id DESC"""
        )

    def get_chunks(self, doc_id: int) -> list[dict]:
        return self.db.query(
            "SELECT id, chunk_index, text, suspicious FROM chunks WHERE document_id=? ORDER BY chunk_index", (doc_id,)
        )

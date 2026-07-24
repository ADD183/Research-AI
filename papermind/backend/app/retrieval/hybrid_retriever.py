from __future__ import annotations

from collections import defaultdict

from rank_bm25 import BM25Okapi

from app.embeddings.embedder import Embedder
from app.schemas.paper import RetrievalHit
from app.vectorstore.faiss_store import FaissStore


class DenseRetriever:
    def __init__(self, embedder: Embedder, store: FaissStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        query_vector = self.embedder.embed_texts([query], show_progress=False)
        return self.store.search(query_vector, top_k=top_k)


class HybridRetriever:
    def __init__(self, embedder: Embedder, store: FaissStore, rrf_k: int = 60):
        self.embedder = embedder
        self.store = store
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 20, paper_id: int | None = None) -> list[RetrievalHit]:
        dense_hits = self._dense(query, top_k=top_k * 2, paper_id=paper_id)
        sparse_hits = self._sparse(query, top_k=top_k * 2, paper_id=paper_id)
        return self._rrf_merge(dense_hits, sparse_hits, top_k=top_k)

    def _dense(self, query: str, top_k: int, paper_id: int | None) -> list[RetrievalHit]:
        query_vector = self.embedder.embed_texts([query], show_progress=False)
        hits = self.store.search(query_vector, top_k=max(top_k, 1))
        if paper_id is None:
            return hits
        filtered: list[RetrievalHit] = []
        for hit in hits:
            db_paper_id = hit.metadata.get("db_paper_id")
            if isinstance(db_paper_id, int) and db_paper_id == paper_id:
                filtered.append(hit)
        return filtered

    def _sparse(self, query: str, top_k: int, paper_id: int | None) -> list[RetrievalHit]:
        documents: list[tuple[str, dict[str, object]]] = []
        for vector_id in self.store.vector_ids:
            meta = self.store.metadata.get(vector_id, {})
            if paper_id is not None:
                db_paper_id = meta.get("db_paper_id")
                if not (isinstance(db_paper_id, int) and db_paper_id == paper_id):
                    continue
            text = str(meta.get("text", ""))
            if text.strip():
                documents.append((vector_id, meta))

        if not documents:
            return []

        corpus_tokens = [str(meta.get("text", "")).lower().split() for _, meta in documents]
        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(query.lower().split())

        ranked_idx = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_k]
        hits: list[RetrievalHit] = []
        for i in ranked_idx:
            vector_id, meta = documents[i]
            hits.append(
                RetrievalHit(
                    vector_id=vector_id,
                    score=float(scores[i]),
                    text=str(meta.get("text", "")),
                    metadata=meta,
                )
            )
        return hits

    def _rrf_merge(self, dense_hits: list[RetrievalHit], sparse_hits: list[RetrievalHit], top_k: int) -> list[RetrievalHit]:
        scores: dict[str, float] = defaultdict(float)
        by_id: dict[str, RetrievalHit] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            scores[hit.vector_id] += 1.0 / (self.rrf_k + rank)
            by_id[hit.vector_id] = hit

        for rank, hit in enumerate(sparse_hits, start=1):
            scores[hit.vector_id] += 1.0 / (self.rrf_k + rank)
            if hit.vector_id not in by_id:
                by_id[hit.vector_id] = hit

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        merged: list[RetrievalHit] = []
        for vector_id, score in ranked:
            hit = by_id[vector_id]
            merged.append(
                RetrievalHit(
                    vector_id=hit.vector_id,
                    score=float(score),
                    text=hit.text,
                    metadata=hit.metadata,
                )
            )
        return merged

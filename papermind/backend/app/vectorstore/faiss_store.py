from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from app.schemas.paper import RetrievalHit
from app.vectorstore.base import BaseVectorStore


class FaissStore(BaseVectorStore):
    def __init__(self, index_dir: str, index_name: str = "papers"):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / f"{index_name}.faiss"
        self.meta_path = self.index_dir / f"{index_name}.meta.json"

        self.index: faiss.IndexFlatIP | None = None
        self.vector_ids: list[str] = []
        self.metadata: dict[str, dict[str, object]] = {}

    def upsert(self, vectors: np.ndarray, vector_ids: list[str], metadata: list[dict[str, object]]) -> None:
        if vectors.ndim != 2:
            raise ValueError("vectors must be 2D")
        if len(vector_ids) != vectors.shape[0] or len(metadata) != vectors.shape[0]:
            raise ValueError("vector IDs and metadata length mismatch")

        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])

        self.index.add(vectors)
        self.vector_ids.extend(vector_ids)
        for vid, meta in zip(vector_ids, metadata):
            self.metadata[vid] = meta

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[RetrievalHit]:
        if self.index is None or self.index.ntotal == 0:
            return []

        query = query_vector.astype("float32")
        if query.ndim == 1:
            query = query.reshape(1, -1)

        scores, idxs = self.index.search(query, top_k)
        hits: list[RetrievalHit] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self.vector_ids):
                continue
            vid = self.vector_ids[idx]
            meta = self.metadata.get(vid, {})
            hits.append(
                RetrievalHit(
                    vector_id=vid,
                    score=float(score),
                    text=str(meta.get("text", "")),
                    metadata=meta,
                )
            )
        return hits

    def save(self) -> None:
        if self.index is None:
            return
        faiss.write_index(self.index, str(self.index_path))
        payload = {"vector_ids": self.vector_ids, "metadata": self.metadata}
        self.meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.index_path.exists() or not self.meta_path.exists():
            return
        self.index = faiss.read_index(str(self.index_path))
        payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.vector_ids = list(payload.get("vector_ids", []))
        self.metadata = dict(payload.get("metadata", {}))

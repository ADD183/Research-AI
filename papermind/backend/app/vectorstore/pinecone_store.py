from __future__ import annotations

import numpy as np

from app.schemas.paper import RetrievalHit
from app.vectorstore.base import BaseVectorStore


class PineconeStore(BaseVectorStore):
    def __init__(self, *_: object, **__: object) -> None:
        raise NotImplementedError("Pinecone backend is scaffolded for future use. Set VECTOR_DB=faiss for now.")

    def upsert(self, vectors: np.ndarray, vector_ids: list[str], metadata: list[dict[str, object]]) -> None:
        raise NotImplementedError

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[RetrievalHit]:
        raise NotImplementedError

    def save(self) -> None:
        raise NotImplementedError

    def load(self) -> None:
        raise NotImplementedError

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.schemas.paper import RetrievalHit


class BaseVectorStore(ABC):
    @abstractmethod
    def upsert(self, vectors: np.ndarray, vector_ids: list[str], metadata: list[dict[str, object]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[RetrievalHit]:
        raise NotImplementedError

    @abstractmethod
    def save(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError

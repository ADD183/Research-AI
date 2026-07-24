from __future__ import annotations

import logging

from sentence_transformers import CrossEncoder

from app.schemas.paper import RetrievalHit

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = None
        try:
            self.model = CrossEncoder(model_name)
        except Exception as exc:
            logger.warning("Reranker unavailable (%s). Using score-only fallback.", exc)

    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int = 5) -> list[RetrievalHit]:
        if not hits:
            return []

        if self.model is None:
            return sorted(hits, key=lambda h: h.score, reverse=True)[:top_k]

        pairs = [[query, hit.text] for hit in hits]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(hits, scores), key=lambda x: float(x[1]), reverse=True)
        output: list[RetrievalHit] = []
        for hit, score in ranked[:top_k]:
            output.append(
                RetrievalHit(
                    vector_id=hit.vector_id,
                    score=float(score),
                    text=hit.text,
                    metadata=hit.metadata,
                )
            )
        return output

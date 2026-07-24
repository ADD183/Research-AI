from __future__ import annotations

import re

from app.schemas.paper import RetrievalHit

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def map_citations(answer: str, evidence: list[RetrievalHit], max_items: int = 5) -> list[dict[str, object]]:
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(answer) if s.strip()]
    if not sentences or not evidence:
        return []

    citations: list[dict[str, object]] = []
    for sentence in sentences:
        best_score = 0.0
        best_hit: RetrievalHit | None = None
        sentence_terms = set(sentence.lower().split())
        for hit in evidence:
            chunk_terms = set(hit.text.lower().split())
            if not sentence_terms or not chunk_terms:
                continue
            overlap = len(sentence_terms.intersection(chunk_terms))
            score = overlap / max(len(sentence_terms), 1)
            if score > best_score:
                best_score = score
                best_hit = hit

        if best_hit is not None and best_score >= 0.15:
            paper_id = str(best_hit.metadata.get("paper_id", "unknown"))
            section = str(best_hit.metadata.get("section", "unknown"))
            chunk_index = int(best_hit.metadata.get("chunk_index", 0))
            citations.append(
                {
                    "paper_id": paper_id,
                    "section": section,
                    "chunk_index": chunk_index,
                    "excerpt": best_hit.text[:380],
                }
            )

    return citations[:max_items]

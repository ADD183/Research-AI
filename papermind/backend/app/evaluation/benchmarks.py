from __future__ import annotations

import time


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for rid in top if rid in relevant_ids)
    return hits / float(k)


def average_latency(records: list[dict[str, float]]) -> dict[str, float]:
    if not records:
        return {"retrieval_ms": 0.0, "rerank_ms": 0.0, "generation_ms": 0.0}
    retrieval = sum(r.get("retrieval_ms", 0.0) for r in records) / len(records)
    rerank = sum(r.get("rerank_ms", 0.0) for r in records) / len(records)
    generation = sum(r.get("generation_ms", 0.0) for r in records) / len(records)
    return {
        "retrieval_ms": float(retrieval),
        "rerank_ms": float(rerank),
        "generation_ms": float(generation),
    }


class StageTimer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start) * 1000

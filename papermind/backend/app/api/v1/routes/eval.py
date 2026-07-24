from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends

from app.api.v1.deps import get_current_user_id
from app.core.config import get_settings
from app.db.crud import create_evaluation_run, list_evaluation_runs
from app.db.session import get_db_session
from app.evaluation.benchmarks import average_latency
from app.evaluation.ragas_eval import run_ragas_eval
from app.evaluation.rouge_eval import run_rouge_eval
from app.schemas.api import EvalResultsResponse, EvalResultItem, EvalRunRequest, EvalRunResponse

router = APIRouter(prefix="/eval", tags=["evaluation"])


def _load_eval_samples(eval_dir: str) -> list[dict[str, object]]:
    file_path = Path(eval_dir) / "samples.jsonl"
    if not file_path.exists():
        return []
    rows: list[dict[str, object]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


@router.post("/run", response_model=EvalRunResponse)
def run_eval(payload: EvalRunRequest, user_id: int = Depends(get_current_user_id)) -> EvalRunResponse:
    _ = user_id
    settings = get_settings()
    samples = _load_eval_samples(settings.eval_data_dir)
    if not samples:
        samples = [
            {
                "question": "What is retrieval augmented generation?",
                "answer": "Retrieval augmented generation combines retrieval and generation [paper-1, introduction].",
                "contexts": [
                    "Retrieval augmented generation combines retrieving relevant documents and conditioning generation."
                ],
                "ground_truth": "A method that retrieves documents before generation.",
                "retrieval_ms": 120.0,
                "rerank_ms": 40.0,
                "generation_ms": 560.0,
            }
        ]

    ragas = run_ragas_eval(samples)
    rouge = run_rouge_eval(
        predictions=[str(s.get("answer", "")) for s in samples],
        references=[str(s.get("ground_truth", "")) for s in samples],
    )
    latency = average_latency(samples)

    metrics = {
        **ragas,
        **rouge,
        "precision_at_k": float(sum(float(s.get("precision_at_k", 0.0)) for s in samples) / len(samples)),
        **latency,
    }

    with get_db_session() as db:
        create_evaluation_run(db, label=payload.label, payload=metrics)

    return EvalRunResponse(label=payload.label, metrics=metrics)


@router.get("/results", response_model=EvalResultsResponse)
def get_eval_results(user_id: int = Depends(get_current_user_id)) -> EvalResultsResponse:
    _ = user_id
    with get_db_session() as db:
        rows = list_evaluation_runs(db, limit=100)
    runs: list[EvalResultItem] = []
    for row in rows:
        runs.append(
            EvalResultItem(
                id=row.id,
                label=row.label,
                created_at=row.created_at,
                metrics={
                    "faithfulness": row.ragas_faithfulness,
                    "answer_relevancy": row.ragas_answer_relevancy,
                    "context_precision": row.ragas_context_precision,
                    "context_recall": row.ragas_context_recall,
                    "rouge1": row.rouge1,
                    "rouge2": row.rouge2,
                    "rougeL": row.rougeL,
                    "precision_at_k": row.retrieval_precision_at_k,
                    "retrieval_ms": row.retrieval_ms,
                    "rerank_ms": row.rerank_ms,
                    "generation_ms": row.generation_ms,
                },
            )
        )
    return EvalResultsResponse(runs=runs)

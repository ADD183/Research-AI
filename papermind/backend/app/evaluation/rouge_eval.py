from __future__ import annotations

from statistics import mean


def run_rouge_eval(predictions: list[str], references: list[str]) -> dict[str, float]:
    if not predictions or not references or len(predictions) != len(references):
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        r1: list[float] = []
        r2: list[float] = []
        rl: list[float] = []
        for pred, ref in zip(predictions, references):
            score = scorer.score(ref, pred)
            r1.append(float(score["rouge1"].fmeasure))
            r2.append(float(score["rouge2"].fmeasure))
            rl.append(float(score["rougeL"].fmeasure))
        return {"rouge1": float(mean(r1)), "rouge2": float(mean(r2)), "rougeL": float(mean(rl))}
    except Exception:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

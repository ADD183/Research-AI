from __future__ import annotations

from statistics import mean


def _tokenize(text: str) -> set[str]:
    return {t.strip().lower() for t in text.split() if t.strip()}


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _fallback_eval(samples: list[dict[str, object]]) -> dict[str, float]:
    faithfulness_scores: list[float] = []
    relevancy_scores: list[float] = []
    precision_scores: list[float] = []
    recall_scores: list[float] = []

    for row in samples:
        answer = str(row.get("answer", ""))
        contexts = row.get("contexts", [])
        question = str(row.get("question", ""))
        context_text = "\n".join(str(c) for c in contexts)

        answer_tokens = _tokenize(answer)
        context_tokens = _tokenize(context_text)
        question_tokens = _tokenize(question)

        overlap_ac = len(answer_tokens.intersection(context_tokens))
        overlap_aq = len(answer_tokens.intersection(question_tokens))

        precision = overlap_ac / max(len(answer_tokens), 1)
        recall = overlap_ac / max(len(context_tokens), 1)
        faithfulness = precision
        relevancy = overlap_aq / max(len(question_tokens), 1)

        precision_scores.append(precision)
        recall_scores.append(recall)
        faithfulness_scores.append(faithfulness)
        relevancy_scores.append(relevancy)

    return {
        "faithfulness": float(mean(faithfulness_scores)) if faithfulness_scores else 0.0,
        "answer_relevancy": float(mean(relevancy_scores)) if relevancy_scores else 0.0,
        "context_precision": float(mean(precision_scores)) if precision_scores else 0.0,
        "context_recall": float(mean(recall_scores)) if recall_scores else 0.0,
        "context_f1": _f1(
            float(mean(precision_scores)) if precision_scores else 0.0,
            float(mean(recall_scores)) if recall_scores else 0.0,
        ),
    }


def run_ragas_eval(samples: list[dict[str, object]]) -> dict[str, float]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

        dataset = Dataset.from_list(samples)
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        return {
            "faithfulness": float(result.get("faithfulness", 0.0)),
            "answer_relevancy": float(result.get("answer_relevancy", 0.0)),
            "context_precision": float(result.get("context_precision", 0.0)),
            "context_recall": float(result.get("context_recall", 0.0)),
        }
    except Exception:
        return _fallback_eval(samples)

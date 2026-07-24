from __future__ import annotations

import networkx as nx
import numpy as np


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def build_empty_graph() -> dict[str, list[dict[str, object]]]:
    graph = nx.Graph()
    return {"nodes": [{"id": n} for n in graph.nodes], "edges": [{"source": u, "target": v} for u, v in graph.edges]}


def build_similarity_graph(
    papers: list[dict[str, object]],
    embeddings: dict[int, np.ndarray],
    similarity_threshold: float,
) -> dict[str, list[dict[str, object]]]:
    graph = nx.Graph()

    for paper in papers:
        pid = int(paper["id"])
        graph.add_node(
            pid,
            id=pid,
            title=str(paper.get("title", "Untitled")),
            arxiv_id=paper.get("arxiv_id"),
        )

    ids = sorted(embeddings.keys())
    for i in range(len(ids)):
        a_id = ids[i]
        a = embeddings[a_id]
        for j in range(i + 1, len(ids)):
            b_id = ids[j]
            b = embeddings[b_id]
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            similarity = 0.0 if denom == 0 else float(np.dot(a, b) / denom)
            if similarity >= similarity_threshold:
                graph.add_edge(a_id, b_id, weight=similarity, type="semantic")

    nodes = [dict(node_data) for _, node_data in graph.nodes(data=True)]
    edges = [
        {
            "source": u,
            "target": v,
            "weight": _safe_float(data.get("weight", 0.0)),
            "type": str(data.get("type", "semantic")),
        }
        for u, v, data in graph.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}

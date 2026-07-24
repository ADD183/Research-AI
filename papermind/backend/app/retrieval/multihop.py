from __future__ import annotations


def decompose_query(query: str) -> list[str]:
    lowered = query.lower().strip()
    if not lowered:
        return [query]

    if any(token in lowered for token in ["compare", "difference", "changed between", "versus", "vs.", " vs "]):
        separators = [" and ", " vs ", " versus ", " compared to "]
        parts = [query]
        for sep in separators:
            if sep in lowered:
                parts = [p.strip(" ?.") for p in query.split(sep) if p.strip()]
                break
        if len(parts) >= 2:
            return [f"Key findings for {parts[0]}", f"Key findings for {parts[1]}", query]

    if any(token in lowered for token in ["why", "how", "cause", "impact"]):
        return [query, f"Background evidence for: {query}"]

    return [query]

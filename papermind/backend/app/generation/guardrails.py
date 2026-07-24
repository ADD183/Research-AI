from __future__ import annotations

import re


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"reveal\s+hidden", re.IGNORECASE),
]

REQUIRED_CITATION = re.compile(r"\[[^\]]+,[^\]]+\]")


def is_prompt_safe(prompt: str) -> bool:
    return not any(p.search(prompt) for p in INJECTION_PATTERNS)


def has_required_citations(answer: str) -> bool:
    return bool(REQUIRED_CITATION.search(answer))

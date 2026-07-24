from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha1

from app.schemas.paper import ChunkRecord, ParsedDocument


@dataclass
class ChunkingConfig:
    target_tokens: int = 500
    overlap_ratio: float = 0.15


class Chunker:
    def __init__(self, config: ChunkingConfig):
        self.config = config

    def chunk(self, document: ParsedDocument) -> list[ChunkRecord]:
        lines = [p for p in document.pages if p.text]
        if not lines:
            return []

        chunks: list[ChunkRecord] = []
        token_budget = max(self.config.target_tokens, 100)
        overlap_tokens = max(int(token_budget * self.config.overlap_ratio), 1)

        cursor = 0
        chunk_index = 0
        while cursor < len(lines):
            current: list[str] = []
            current_tokens = 0
            start_cursor = cursor
            section = lines[cursor].section
            page_number = lines[cursor].page_number

            while cursor < len(lines) and current_tokens < token_budget:
                line_tokens = self._token_count(lines[cursor].text)
                current.append(lines[cursor].text)
                current_tokens += line_tokens
                cursor += 1

            text = "\n".join(current).strip()
            if text:
                vector_id = self._vector_id(document.paper_id, chunk_index, text)
                chunks.append(
                    ChunkRecord(
                        vector_id=vector_id,
                        paper_id=document.paper_id,
                        chunk_index=chunk_index,
                        section=section,
                        page_number=page_number,
                        token_count=current_tokens,
                        text=text,
                    )
                )
                chunk_index += 1

            step_back = self._estimate_step_back(lines[start_cursor:cursor], overlap_tokens)
            cursor = max(cursor - step_back, start_cursor + 1)

        return chunks

    @staticmethod
    def _token_count(text: str) -> int:
        return len(text.split())

    def _estimate_step_back(self, lines: list, overlap_tokens: int) -> int:
        acc = 0
        step = 0
        for item in reversed(lines):
            acc += self._token_count(item.text)
            step += 1
            if acc >= overlap_tokens:
                return step
        return max(math.floor(len(lines) * 0.15), 1)

    @staticmethod
    def _vector_id(paper_id: str, chunk_index: int, text: str) -> str:
        digest = sha1(text.encode("utf-8")).hexdigest()[:10]
        return f"{paper_id}:{chunk_index}:{digest}"

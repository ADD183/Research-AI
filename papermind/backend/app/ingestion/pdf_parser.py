from __future__ import annotations

import re
from pathlib import Path

import fitz

from app.schemas.paper import ParsedDocument, ParsedPage

SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"\babstract\b", re.IGNORECASE)),
    ("introduction", re.compile(r"\bintroduction\b", re.IGNORECASE)),
    ("methods", re.compile(r"\b(method|approach|methodology)\b", re.IGNORECASE)),
    ("results", re.compile(r"\b(result|experiment|evaluation)\b", re.IGNORECASE)),
    ("conclusion", re.compile(r"\bconclusion\b", re.IGNORECASE)),
    ("references", re.compile(r"\breferences\b", re.IGNORECASE)),
]

CAPTION_PATTERN = re.compile(r"^(figure|fig\.|table)\s+\d+", re.IGNORECASE)


class PDFParser:
    def parse(self, paper_id: str, pdf_path: str) -> ParsedDocument:
        src = Path(pdf_path)
        with fitz.open(src) as doc:
            pages: list[ParsedPage] = []
            active_section = "unknown"
            for idx in range(doc.page_count):
                page = doc.load_page(idx)
                text = page.get_text("text").strip()
                if not text:
                    continue

                guessed = self._guess_section(text)
                if guessed != "unknown":
                    active_section = guessed

                for para in self._normalize_paragraphs(text):
                    section = "caption" if CAPTION_PATTERN.match(para) else active_section
                    pages.append(ParsedPage(page_number=idx + 1, section=section, text=para))

        return ParsedDocument(paper_id=paper_id, source_path=str(src), pages=pages)

    @staticmethod
    def _normalize_paragraphs(text: str) -> list[str]:
        blocks = [line.strip() for line in text.splitlines() if line.strip()]
        return blocks

    @staticmethod
    def _guess_section(text: str) -> str:
        header_candidate = "\n".join(text.splitlines()[:5])
        for name, pattern in SECTION_PATTERNS:
            if pattern.search(header_candidate):
                return name
        return "unknown"

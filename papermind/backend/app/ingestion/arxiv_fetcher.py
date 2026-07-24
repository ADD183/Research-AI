from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import arxiv

from app.schemas.paper import PaperRecord

logger = logging.getLogger(__name__)


@dataclass
class ArxivIngestionResult:
    records: list[PaperRecord]
    fetched: int
    skipped: int
    failed: int


class ArxivFetcher:
    def __init__(self, raw_dir: str, max_retries: int = 3, request_delay_seconds: float = 0.5):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.request_delay_seconds = request_delay_seconds

    def search(self, query: str, max_results: int = 20, sort_by: arxiv.SortCriterion = arxiv.SortCriterion.SubmittedDate) -> list[arxiv.Result]:
        client = arxiv.Client(page_size=min(max_results, 100), delay_seconds=self.request_delay_seconds, num_retries=self.max_retries)
        search = arxiv.Search(query=query, max_results=max_results, sort_by=sort_by)
        return list(client.results(search))

    def by_ids(self, arxiv_ids: list[str]) -> list[arxiv.Result]:
        joined = " OR ".join(f"id:{pid}" for pid in arxiv_ids)
        return self.search(joined, max_results=len(arxiv_ids), sort_by=arxiv.SortCriterion.Relevance)

    def ingest(self, results: list[arxiv.Result]) -> ArxivIngestionResult:
        records: list[PaperRecord] = []
        fetched = 0
        skipped = 0
        failed = 0

        for result in results:
            arxiv_id = result.get_short_id()
            pdf_path = self.raw_dir / f"{arxiv_id}.pdf"

            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                skipped += 1
            else:
                ok = self._download_pdf(result, pdf_path)
                if ok:
                    fetched += 1
                else:
                    failed += 1
                    continue

            record = PaperRecord(
                arxiv_id=arxiv_id,
                title=result.title.strip(),
                authors=[author.name for author in result.authors],
                abstract=(result.summary or "").strip(),
                categories=list(result.categories or []),
                published_at=self._to_datetime(result.published),
                source_url=result.entry_id,
                pdf_path=str(pdf_path),
            )
            records.append(record)

        return ArxivIngestionResult(records=records, fetched=fetched, skipped=skipped, failed=failed)

    def _download_pdf(self, result: arxiv.Result, out_path: Path) -> bool:
        for attempt in range(1, self.max_retries + 1):
            try:
                result.download_pdf(dirpath=str(out_path.parent), filename=out_path.name)
                if out_path.exists() and out_path.stat().st_size > 0:
                    checksum = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
                    logger.info("Downloaded %s (%s)", out_path.name, checksum)
                    return True
            except Exception as exc:  # pragma: no cover - network errors vary
                logger.warning("Failed to download %s attempt=%d error=%s", result.get_short_id(), attempt, exc)
                time.sleep(min(2**attempt, 10))
        return False

    @staticmethod
    def _to_datetime(value: object) -> datetime | None:
        if isinstance(value, datetime):
            return value
        return None

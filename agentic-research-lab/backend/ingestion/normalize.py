"""Utilities to normalize heterogeneous ingestion payloads."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List


@dataclass
class NormalizedDocument:
    title: str
    url: str
    source: str
    modality: str
    content: str
    meta: Dict[str, Any]

    def as_record(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_records(records: Iterable[Dict[str, Any]]) -> List[NormalizedDocument]:
    docs: List[NormalizedDocument] = []
    for record in records:
        docs.append(
            NormalizedDocument(
                title=record.get("title", "Untitled"),
                url=record.get("url", ""),
                source=record.get("source", "unknown"),
                modality=record.get("modality", "text"),
                content=record.get("content", ""),
                meta=record.get("meta", {}),
            )
        )
    return docs


def chunk_text(content: str, *, chunk_size: int = 500) -> List[str]:
    words = content.split()
    if not words:
        return []
    chunks: List[str] = []
    for idx in range(0, len(words), chunk_size):
        chunk = " ".join(words[idx : idx + chunk_size])
        chunks.append(chunk)
    return chunks

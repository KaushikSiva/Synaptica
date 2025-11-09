"""OpenAlex client for scholarly metadata."""
from __future__ import annotations

from typing import Any, Dict, List

import httpx

OPENALEX_BASE = "https://api.openalex.org"


async def fetch_openalex(topic: str, *, per_page: int = 3) -> List[Dict[str, Any]]:
    params = {
        "search": topic,
        "per-page": per_page,
        "sort": "relevance_score:desc",
    }
    async with httpx.AsyncClient(timeout=20, base_url=OPENALEX_BASE) as client:
        resp = await client.get("/works", params=params)
        resp.raise_for_status()
    data = resp.json()
    works = data.get("results", [])
    normalized: List[Dict[str, Any]] = []
    for work in works:
        normalized.append(
            {
                "title": work.get("display_name", ""),
                "url": work.get("id", ""),
                "content": work.get("abstract", ""),
                "source": "openalex",
                "modality": "text",
                "meta": {
                    "publication_year": work.get("publication_year"),
                    "cited_by_count": work.get("cited_by_count"),
                },
            }
        )
    return normalized

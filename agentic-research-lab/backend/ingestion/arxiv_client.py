"""Minimal arXiv client using the public Atom API."""
from __future__ import annotations

import asyncio
import textwrap
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

import httpx

ARXIV_ENDPOINT = "https://export.arxiv.org/api/query"


def _parse_entry(entry: ET.Element) -> Dict[str, Any]:
    title = entry.findtext("{http://www.w3.org/2005/Atom}title", default="")
    summary = entry.findtext("{http://www.w3.org/2005/Atom}summary", default="")
    link = ""
    for link_el in entry.findall("{http://www.w3.org/2005/Atom}link"):
        if link_el.get("rel") == "alternate":
            link = link_el.get("href", "")
            break
    return {
        "title": title.strip(),
        "url": link,
        "content": textwrap.dedent(summary).strip(),
        "source": "arxiv",
        "modality": "text",
        "meta": {"channel": "arxiv"},
    }


async def fetch_arxiv(topic: str, *, max_results: int = 3) -> List[Dict[str, Any]]:
    params = {
        "search_query": f"all:{topic}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get(ARXIV_ENDPOINT, params=params)
        resp.raise_for_status()
    root = ET.fromstring(resp.text)
    entries = root.findall("{http://www.w3.org/2005/Atom}entry")
    return [_parse_entry(entry) for entry in entries]

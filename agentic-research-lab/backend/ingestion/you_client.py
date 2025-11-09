"""Real You.com client for search/express APIs."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence

import httpx
from pydantic import BaseModel, Field

from backend.config import get_settings

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    title: str = Field(default="")
    url: str = Field(default="")
    snippet: Optional[str] = None
    source: Optional[str] = None
    published: Optional[str] = None
    score: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DashboardSection(BaseModel):
    heading: str
    summary: Optional[str] = None
    items: List[SearchResult] = Field(default_factory=list)


class DashboardResponse(BaseModel):
    generated_at: datetime
    sections: List[DashboardSection]


class ExpressAnswer(BaseModel):
    answer: str
    citations: List[SearchResult] = Field(default_factory=list)


def _extract_search_items(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("hits", "items", "results", "web_results"):
        data = payload.get(key)
        if isinstance(data, list):
            return data
        if key == "results" and isinstance(data, dict):
            merged: List[Dict[str, Any]] = []
            for section_items in data.values():
                if isinstance(section_items, list):
                    merged.extend(section_items)
            if merged:
                return merged

    merged_sections: List[Dict[str, Any]] = []
    for key in ("news", "videos", "visual", "papers"):
        section = payload.get(key)
        if isinstance(section, list):
            merged_sections.extend(section)
    return merged_sections


def _pick(entry: Dict[str, Any], fields: Sequence[str]) -> Optional[str]:
    for field in fields:
        value = entry.get(field)
        if isinstance(value, str) and value:
            return value
        if field == "snippets" and isinstance(value, list):
            text = " ".join(str(item) for item in value if item)
            if text:
                return text
    return None


def _to_search_result(entry: Dict[str, Any]) -> SearchResult:
    if not isinstance(entry, dict):
        return SearchResult(title=str(entry))

    title = _pick(entry, ("title", "name", "heading")) or ""
    url = _pick(entry, ("url", "link", "permalink", "source_url", "origin")) or ""
    snippet = _pick(
        entry,
        ("snippet", "summary", "description", "content", "abstract", "snippets"),
    )
    source = entry.get("source") or entry.get("provider") or entry.get("domain")
    published = entry.get("published") or entry.get("date")
    score = entry.get("score") or entry.get("ranking")

    redact_keys = {
        "title",
        "name",
        "heading",
        "snippet",
        "summary",
        "description",
        "content",
        "abstract",
        "url",
        "link",
        "permalink",
        "source_url",
        "origin",
        "source",
        "provider",
        "domain",
        "site",
        "published",
        "date",
        "score",
        "ranking",
    }
    metadata = {key: value for key, value in entry.items() if key not in redact_keys}

    return SearchResult(
        title=title,
        url=url,
        snippet=snippet,
        source=source,
        published=published,
        score=score,
        metadata=metadata,
    )


async def _request_json(
    endpoint: str,
    *,
    method: str = "POST",
    params: Optional[Dict[str, Any]] = None,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    settings = get_settings()
    if not settings.youcom_api_key:
        raise RuntimeError("YOUCOM_API_KEY is missing.")

    headers = {
        "Authorization": f"Bearer {settings.youcom_api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=settings.youcom_timeout_seconds) as client:
        response = await client.request(
            method,
            endpoint,
            headers=headers,
            params=params if method.upper() == "GET" else None,
            json=payload if method.upper() != "GET" else None,
        )
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"You.com API error ({exc.response.status_code}): {exc.response.text}"
            ) from exc
        return response.json()


async def search(
    query: str,
    *,
    num_results: Optional[int] = None,
    section: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> List[SearchResult]:
    settings = get_settings()
    payload: Dict[str, Any] = {
        "q": query,
        "query": query,
        "num_results": num_results or settings.youcom_default_results,
    }
    if section:
        payload["section"] = section
    if filters:
        payload.update(filters)

    logger.info("You.com search: query='%s' section=%s", query, section)
    raw = await _request_json(settings.youcom_search_url, method="GET", params=payload)
    return [_to_search_result(item) for item in _extract_search_items(raw)]


async def express(query: str) -> ExpressAnswer:
    settings = get_settings()
    logger.info("You.com express answer for '%s'", query)
    raw = await _request_json(settings.youcom_express_url, payload={"query": query})
    answer = raw.get("answer") or raw.get("text") or ""
    citations_payload = raw.get("citations") or raw.get("references") or []
    citations = (
        [_to_search_result(item) for item in citations_payload]
        if isinstance(citations_payload, list)
        else []
    )
    return ExpressAnswer(answer=answer, citations=citations)


async def robotics_dashboard() -> DashboardResponse:
    topics = {
        "Essential Papers": {
            "query": "robotics research breakthroughs arXiv IEEE 2024",
            "summary": "Recent peer-reviewed and preprint work.",
        },
        "Robotics Videos": {
            "query": "robotics demos site:youtube.com 2024",
            "summary": "Keynotes and experiments from labs.",
        },
        "Industry News": {
            "query": "robotics industry funding partnerships 2024",
            "summary": "Announcements, funding, and deals.",
        },
        "Open-Source Releases": {
            "query": "robotics framework release GitHub ROS toolbox 2024",
            "summary": "New projects and releases for builders.",
        },
    }

    async def fetch_section(name: str, meta: Dict[str, Any]) -> DashboardSection:
        items = await search(meta["query"], num_results=6)
        return DashboardSection(heading=name, summary=meta.get("summary"), items=items)

    logger.info("Building robotics dashboard via You.com")
    sections = await asyncio.gather(
        *(fetch_section(name, meta) for name, meta in topics.items())
    )
    return DashboardResponse(generated_at=datetime.utcnow(), sections=list(sections))


async def fetch_you_com_snippets(topic: str) -> List[Dict[str, Any]]:
    """Adapter used by the ingestion pipeline to normalize You.com search results."""
    logger.info("Fetching You.com snippets for topic '%s'", topic)
    try:
        results = await search(topic, num_results=6)
    except RuntimeError as exc:
        logger.warning("You.com request failed: %s", exc)
        return []
    documents: List[Dict[str, Any]] = []
    for idx, result in enumerate(results):
        documents.append(
            {
                "title": result.title or f"You.com result #{idx + 1}",
                "url": result.url,
                "source": result.source or "you.com",
                "modality": "web",
                "content": result.snippet
                or result.metadata.get("content")
                or f"Search result snippet for {topic}",
                "meta": result.metadata,
            }
        )
    return documents

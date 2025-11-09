"""YouTube ingestion using the official Data API (if available)."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import httpx
try:
    from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
except ImportError:  # pragma: no cover
    YouTubeTranscriptApi = None
    TranscriptsDisabled = Exception  # type: ignore

YOUTUBE_SEARCH = "https://www.googleapis.com/youtube/v3/search"


async def _search_videos(topic: str, api_key: str, *, max_results: int = 5) -> List[Dict[str, Any]]:
    params = {
        "part": "snippet",
        "q": topic,
        "type": "video",
        "maxResults": max_results,
        "key": api_key,
    }
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get(YOUTUBE_SEARCH, params=params)
        resp.raise_for_status()
    return resp.json().get("items", [])


def _transcript_text(video_id: str) -> str:
    if YouTubeTranscriptApi is None:
        return ""
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
    except (TranscriptsDisabled, AttributeError):
        return ""
    return " ".join(item.get("text", "") for item in transcript)


async def fetch_youtube_transcripts(topic: str, api_key: str | None = None) -> List[Dict[str, Any]]:
    if not api_key:
        return []
    videos = await _search_videos(topic, api_key)
    results: List[Dict[str, Any]] = []
    for video in videos:
        vid = video["id"]["videoId"]
        snippet = video.get("snippet", {})
        content = await asyncio.to_thread(_transcript_text, vid)
        if not content:
            content = snippet.get("description", "")
        results.append(
            {
                "title": snippet.get("title"),
                "url": f"https://youtube.com/watch?v={vid}",
                "content": content,
                "source": "youtube",
                "modality": "video",
                "meta": {
                    "video_id": vid,
                    "channel": snippet.get("channelTitle"),
                    "thumbnail": snippet.get("thumbnails", {}).get("default", {}).get("url"),
                    "published_at": snippet.get("publishedAt"),
                },
            }
        )
    return results

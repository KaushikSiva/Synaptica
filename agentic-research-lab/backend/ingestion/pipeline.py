"""Ingestion pipeline that orchestrates multiple research sources."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Iterable, List
from uuid import uuid4

from backend.config import get_settings
from backend.ingestion.arxiv_client import fetch_arxiv
from backend.ingestion.normalize import chunk_text, normalize_records
from backend.ingestion.openalex_client import fetch_openalex
from backend.ingestion.you_client import fetch_you_com_snippets
from backend.ingestion.youtube_client import fetch_youtube_transcripts
from backend.rag.embed import embed_texts
from backend.services.storage import SupabaseStore

logger = logging.getLogger(__name__)


async def gather_sources(
    topic: str,
    *,
    youtube_api_key: str | None = None,
    events: List[str] | None = None,
) -> List[Dict]:
    logger.info("Starting source gather for topic '%s'", topic)
    if events is not None:
        events.append(f"Gathering sources for '{topic}'")
    you_snippets, arxiv, openalex, youtube = await asyncio.gather(
        fetch_you_com_snippets(topic),
        fetch_arxiv(topic),
        fetch_openalex(topic),
        fetch_youtube_transcripts(topic, youtube_api_key),
    )
    logger.info(
        "Gathered sources: you=%d arxiv=%d openalex=%d youtube=%d",
        len(you_snippets),
        len(arxiv),
        len(openalex),
        len(youtube),
    )
    if events is not None:
        events.append(
            "Source totals → You.com:"
            f" {len(you_snippets)}, arXiv: {len(arxiv)},"
            f" OpenAlex: {len(openalex)}, YouTube: {len(youtube)}"
        )
    return [*you_snippets, *arxiv, *openalex, *youtube]


async def run_ingestion(
    topic: str,
    *,
    store: SupabaseStore | None = None,
    youtube_api_key: str | None = None,
    run_id: str | None = None,
    event_broker=None,
) -> Dict[str, Any]:
    settings = get_settings()
    store = store or SupabaseStore(settings)
    events: List[str] = []

    raw_records = await gather_sources(
        topic,
        youtube_api_key=youtube_api_key or settings.youtube_api_key,
        events=events,
    )
    if event_broker:
        await event_broker.publish(
            run_id,
            {"type": "ingestion_stage", "stage": "gathered_sources", "events": events[-1:]},
        )
    docs = normalize_records(raw_records)
    logger.info("Normalized %d documents for topic '%s'", len(docs), topic)
    events.append(f"Normalized {len(docs)} documents")

    stored_ids: List[str] = []
    embeddings_rows: List[Dict] = []
    document_rows: List[Dict] = []
    doc_previews: List[Dict[str, Any]] = []
    video_previews: List[Dict[str, Any]] = []

    for doc in docs:
        doc_id = str(uuid4())
        stored_ids.append(doc_id)
        doc_entry = {
            "id": doc_id,
            "title": doc.title,
            "url": doc.url,
            "source": doc.source,
            "modality": doc.modality,
            "content": doc.content,
            "meta": doc.meta,
        }
        document_rows.append(doc_entry)
        preview = {
            "title": doc.title,
            "url": doc.url,
            "source": doc.source,
            "snippet": (doc.content[:220] + "...") if len(doc.content) > 220 else doc.content,
            "modality": doc.modality,
            "meta": doc.meta,
        }
        if doc.modality == "video":
            video_previews.append(preview)
        else:
            doc_previews.append(preview)

        chunks = chunk_text(doc.content)
        if not chunks:
            continue
        vectors = await embed_texts(chunks, model_name=settings.sentence_model)
        for idx, vector in enumerate(vectors):
            embeddings_rows.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": f"chunk_{idx}",
                    "chunk": chunks[idx],
                    "embedding": vector,
                }
            )

    logger.info(
        "Persisting %d documents and %d embeddings", len(document_rows), len(embeddings_rows)
    )
    events.append(
        f"Persisted {len(document_rows)} documents and {len(embeddings_rows)} embeddings"
    )
    await store.upsert_documents(document_rows)
    await store.insert_embeddings(embeddings_rows)
    logger.info(
        "Preview counts → docs=%d videos=%d",
        len(doc_previews),
        len(video_previews),
    )
    final_payload = {
        "document_ids": stored_ids,
        "events": events,
        "document_count": len(document_rows),
        "documents_preview": doc_previews[:8],
        "videos_preview": video_previews[:6],
    }
    if event_broker:
        await event_broker.publish(
            run_id,
            {
                "type": "ingestion_stage",
                "stage": "ingestion_complete",
                "documents_preview": final_payload["documents_preview"],
                "videos_preview": final_payload["videos_preview"],
                "document_count": final_payload["document_count"],
            },
        )
    return final_payload

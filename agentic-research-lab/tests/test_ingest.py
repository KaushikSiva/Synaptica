import asyncio
import pytest

from backend.ingestion import pipeline


class DummyStore:
    def __init__(self):
        self.docs = []
        self.embeds = []

    async def upsert_documents(self, docs):
        self.docs.extend(docs)

    async def insert_embeddings(self, rows):
        self.embeds.extend(rows)


@pytest.mark.asyncio
async def test_run_ingestion(monkeypatch):
    async def fake_fetch(topic, *args, **kwargs):
        return [
            {
                "title": "Doc",
                "url": "http://example.com",
                "source": "stub",
                "modality": "text",
                "content": "one two three four five",
                "meta": {},
            }
        ]

    async def fake_embed(texts, model_name):
        return [[float(idx) for idx, _ in enumerate(texts)] for _ in texts]

    monkeypatch.setattr(pipeline, "fetch_you_com_snippets", fake_fetch)
    monkeypatch.setattr(pipeline, "fetch_arxiv", fake_fetch)
    monkeypatch.setattr(pipeline, "fetch_openalex", fake_fetch)
    monkeypatch.setattr(pipeline, "fetch_youtube_transcripts", fake_fetch)
    monkeypatch.setattr(pipeline, "embed_texts", fake_embed)

    store = DummyStore()
    result = await pipeline.run_ingestion("robots", store=store)

    assert len(result["document_ids"]) == 4
    assert store.docs
    assert store.embeds

"""Simple pgvector cosine retriever using SQLAlchemy."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Sequence

from sqlalchemy import create_engine, text

from backend.config import get_settings


def _to_pgvector(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{val:.6f}" for val in values) + "]"


class VectorRetriever:
    def __init__(self, database_url: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.database_url
        self.engine = create_engine(self.database_url, pool_pre_ping=True)

    async def similarity_search(
        self, embedding: Sequence[float], *, limit: int = 5
    ) -> List[Dict[str, Any]]:
        vector_literal = _to_pgvector(embedding)

        def _query() -> List[Dict[str, Any]]:
            stmt = text(
                """
                SELECT d.id, d.title, d.url, d.source, e.chunk
                FROM embeddings e
                JOIN documents d ON d.id = e.doc_id
                ORDER BY e.embedding <#> :embedding::vector
                LIMIT :limit
                """
            )
            with self.engine.connect() as conn:
                rows = conn.execute(
                    stmt, {"embedding": vector_literal, "limit": limit}
                ).mappings()
                return [dict(row) for row in rows]

        return await asyncio.to_thread(_query)

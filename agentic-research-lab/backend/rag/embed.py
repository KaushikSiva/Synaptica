"""Embedding utilities backed by sentence-transformers."""
from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Iterable, List

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=2)
def _get_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


async def embed_texts(texts: Iterable[str], model_name: str) -> List[List[float]]:
    texts = list(texts)
    if not texts:
        return []
    model = _get_model(model_name)
    embeddings = await asyncio.to_thread(
        model.encode,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.tolist()

"""Report aggregation helpers."""
from __future__ import annotations

from typing import Dict, List

from backend.services.storage import SupabaseStore


async def fetch_report(session_id: str, store: SupabaseStore | None = None) -> List[Dict]:
    store = store or SupabaseStore()
    return await store.fetch_insights(session_id)

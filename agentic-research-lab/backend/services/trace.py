"""Formatting utilities for visualizing reasoning traces."""
from __future__ import annotations

from typing import Dict, List

from backend.services.storage import SupabaseStore


async def build_trace(session_id: str, store: SupabaseStore | None = None) -> Dict[str, List[Dict]]:
    store = store or SupabaseStore()
    messages = await store.fetch_agent_messages(session_id)
    nodes: List[Dict] = []
    links: List[Dict] = []
    prev_id: str | None = None
    for row in messages:
        node_id = row.get("id")
        nodes.append(
            {
                "id": node_id,
                "label": row.get("agent_role"),
                "message": row.get("message"),
            }
        )
        if prev_id:
            links.append({"source": prev_id, "target": node_id})
        prev_id = node_id
    return {"nodes": nodes, "links": links}

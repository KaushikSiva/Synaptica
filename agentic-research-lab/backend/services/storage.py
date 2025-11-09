"""Supabase persistence helpers for documents, embeddings, and agent traces."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from supabase import Client, create_client

from backend.config import Settings, get_settings


class SupabaseStore:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        api_key = (
            self.settings.supabase_service_role or self.settings.supabase_anon_key
        )
        self.client: Client = create_client(self.settings.supabase_url, api_key)

    async def _execute(self, func, *args, **kwargs):
        return await asyncio.to_thread(func, *args, **kwargs)

    async def upsert_documents(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not docs:
            return []
        result = await self._execute(
            self.client.table("documents").upsert(docs).execute
        )
        return result.data or []

    async def insert_embeddings(self, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        await self._execute(self.client.table("embeddings").upsert(rows).execute)

    async def log_agent_message(
        self, session_id: str, agent_role: str, message: Dict[str, Any]
    ) -> None:
        payload = {
            "session_id": session_id,
            "agent_role": agent_role,
            "message": message,
        }
        await self._execute(self.client.table("agent_messages").insert(payload).execute)

    async def save_insight(self, session_id: str, topic: str, payload: Dict[str, Any]) -> None:
        row = {
            "session_id": session_id,
            "topic": topic,
            "payload": payload,
        }
        await self._execute(self.client.table("insights").upsert(row).execute)

    async def fetch_insights(self, session_id: str) -> List[Dict[str, Any]]:
        result = await self._execute(
            self.client.table("insights")
            .select("id, topic, payload, created_at")
            .eq("session_id", session_id)
            .execute
        )
        return result.data or []

    async def fetch_agent_messages(self, session_id: str) -> List[Dict[str, Any]]:
        result = await self._execute(
            self.client.table("agent_messages")
            .select("id, agent_role, message, created_at")
            .eq("session_id", session_id)
            .order("created_at")
            .execute
        )
        return result.data or []

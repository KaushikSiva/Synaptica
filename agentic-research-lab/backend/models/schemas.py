from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    topic: str
    run_id: str | None = None


class AgentRunRequest(BaseModel):
    topic: str
    session_id: str | None = None
    run_id: str | None = None
    role_assignments: dict[str, Any] | None = None
    run_id: str | None = None


class ReportResponse(BaseModel):
    session_id: str
    insights: list[dict] = Field(default_factory=list)


class TraceResponse(BaseModel):
    session_id: str
    nodes: list[dict]
    links: list[dict]

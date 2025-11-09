"""Simple helpers for constructing A2A protocol messages."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

AgentRole = Literal["Researcher", "Reviewer", "Synthesizer", "Verifier", "controller"]
MessageType = Literal[
    "analysis",
    "critique",
    "synthesis",
    "verification",
    "control",
]


class A2AMessage(BaseModel):
    a2a_version: str = "0.1"
    session_id: str
    sender: AgentRole
    recipient: AgentRole
    type: MessageType
    topic: str
    body: dict[str, Any]
    citations: list[dict[str, Any]] = Field(default_factory=list)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def new_session_id() -> str:
    return str(uuid4())


def make_message(
    *,
    session_id: str,
    sender: AgentRole,
    recipient: AgentRole,
    msg_type: MessageType,
    topic: str,
    body: dict[str, Any],
    citations: list[dict[str, Any]] | None = None,
) -> A2AMessage:
    return A2AMessage(
        session_id=session_id,
        sender=sender,
        recipient=recipient,
        type=msg_type,
        topic=topic,
        body=body,
        citations=citations or [],
    )

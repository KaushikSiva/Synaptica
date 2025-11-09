from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.agents.graph import run_workflow
from backend.config import RoleConfig, get_role_config, get_settings
from backend.ingestion.pipeline import run_ingestion
from backend.models.schemas import AgentRunRequest, IngestRequest, ReportResponse, TraceResponse
from backend.rag.retriever import VectorRetriever
from backend.services.report import fetch_report
from backend.services.storage import SupabaseStore
from backend.services.trace import build_trace
from backend.events.broker import event_broker

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(asctime)s %(name)s: %(message)s",
)

app = FastAPI(title="Agentic Research Lab")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_store() -> SupabaseStore:
    return SupabaseStore()


def get_retriever() -> VectorRetriever:
    return VectorRetriever()


def build_role_overrides(assignments: dict[str, Any] | None) -> dict[str, RoleConfig]:
    overrides: dict[str, RoleConfig] = {}
    if not assignments:
        return overrides
    settings = get_settings()
    for agent_role, preset in assignments.items():
        if not preset:
            continue
        cfg: RoleConfig | None = None
        if isinstance(preset, dict):
            provider = preset.get("provider", "openai_compat")
            model = preset.get("model") or settings.provider_model(provider)
            base_url = preset.get("base_url") or settings.provider_base_url(provider)
            api_key = preset.get("api_key") or settings.provider_api_key(provider)
            cfg = RoleConfig(
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                extra_params=preset.get("extra_params", {}),
            )
        elif isinstance(preset, str):
            try:
                cfg = get_role_config(preset)
            except ValueError:
                cfg = None
        if cfg:
            overrides[agent_role.lower()] = cfg
    return overrides


@app.post("/ingest")
async def ingest_endpoint(
    payload: IngestRequest,
    store: SupabaseStore = Depends(get_store),
):
    run_id = payload.run_id or str(uuid4())
    await event_broker.publish(
        run_id,
        {"type": "ingestion_stage", "stage": "start", "topic": payload.topic},
    )
    result = await run_ingestion(
        payload.topic,
        store=store,
        run_id=run_id,
        event_broker=event_broker,
    )
    return {
        "topic": payload.topic,
        "document_ids": result["document_ids"],
        "count": result["document_count"],
        "events": result.get("events", []),
        "run_id": run_id,
        "documents_preview": result.get("documents_preview", []),
        "videos_preview": result.get("videos_preview", []),
    }


@app.post("/agents/run")
async def run_agents_endpoint(
    payload: AgentRunRequest,
    store: SupabaseStore = Depends(get_store),
    retriever: VectorRetriever = Depends(get_retriever),
):
    run_id = payload.run_id or payload.session_id or str(uuid4())
    role_overrides = build_role_overrides(payload.role_assignments)
    await event_broker.publish(
        run_id,
        {"type": "agent_stage", "role": "controller", "status": "start", "topic": payload.topic},
    )
    result = await run_workflow(
        payload.topic,
        session_id=payload.session_id,
        retriever=retriever,
        store=store,
        run_id=run_id,
        event_broker=event_broker,
        role_overrides=role_overrides,
    )
    return {
        "session_id": result["session_id"],
        "topic": payload.topic,
        "researcher": result.get("researcher"),
        "reviewer": result.get("reviewer"),
        "synthesizer": result.get("synthesizer"),
        "verifier": result.get("verifier"),
        "events": result.get("events", []),
        "run_id": run_id,
        "role_assignments": payload.role_assignments or {},
    }


@app.get("/report", response_model=ReportResponse)
async def report_endpoint(
    session_id: str = Query(..., description="Agent session identifier"),
    store: SupabaseStore = Depends(get_store),
):
    insights = await fetch_report(session_id, store)
    if not insights:
        raise HTTPException(status_code=404, detail="No insights for session")
    return ReportResponse(session_id=session_id, insights=insights)


@app.get("/trace", response_model=TraceResponse)
async def trace_endpoint(
    session_id: str = Query(..., description="Agent session identifier"),
    store: SupabaseStore = Depends(get_store),
):
    trace = await build_trace(session_id, store)
    if not trace["nodes"]:
        raise HTTPException(status_code=404, detail="Trace not found")
    return TraceResponse(session_id=session_id, nodes=trace["nodes"], links=trace["links"])


@app.websocket("/ws/runs/{run_id}")
async def runs_websocket(websocket: WebSocket, run_id: str):
    await websocket.accept()
    queue, backlog = await event_broker.subscribe(run_id)
    try:
        for event in backlog:
            await websocket.send_json(event)
        while True:
            payload = await queue.get()
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        await event_broker.unsubscribe(run_id, queue)

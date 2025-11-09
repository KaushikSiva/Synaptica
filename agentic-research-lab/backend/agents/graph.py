"""LangGraph wiring for the sequential multi-agent workflow."""
from __future__ import annotations

from typing import Dict, TypedDict

from langgraph.graph import END, StateGraph

from backend.a2a_protocol import A2AMessage, new_session_id
from backend.agents import roles
from backend.config import RoleConfig
from backend.rag.retriever import VectorRetriever
from backend.services.storage import SupabaseStore


class AgentState(TypedDict, total=False):
    topic: str
    session_id: str
    researcher: A2AMessage
    reviewer: A2AMessage
    synthesizer: A2AMessage
    verifier: A2AMessage


def build_graph(
    retriever: VectorRetriever,
    store: SupabaseStore,
    *,
    run_id: str | None = None,
    event_broker=None,
    role_overrides: Dict[str, RoleConfig] | None = None,
) -> StateGraph:
    graph = StateGraph(AgentState)

    async def researcher_node(state: AgentState) -> Dict:
        message = await roles.researcher(
            topic=state["topic"],
            session_id=state["session_id"],
            retriever=retriever,
            store=store,
            run_id=run_id,
            event_broker=event_broker,
            role_overrides=role_overrides,
        )
        return {"researcher": message}

    async def reviewer_node(state: AgentState) -> Dict:
        message = await roles.reviewer(
            topic=state["topic"],
            prior=state["researcher"],
            retriever=retriever,
            session_id=state["session_id"],
            store=store,
            run_id=run_id,
            event_broker=event_broker,
            role_overrides=role_overrides,
        )
        return {"reviewer": message}

    async def synthesizer_node(state: AgentState) -> Dict:
        message = await roles.synthesizer(
            topic=state["topic"],
            prior=state["reviewer"],
            session_id=state["session_id"],
            store=store,
            run_id=run_id,
            event_broker=event_broker,
            role_overrides=role_overrides,
        )
        return {"synthesizer": message}

    async def verifier_node(state: AgentState) -> Dict:
        message = await roles.verifier(
            topic=state["topic"],
            prior=state["synthesizer"],
            session_id=state["session_id"],
            store=store,
            run_id=run_id,
            event_broker=event_broker,
            role_overrides=role_overrides,
        )
        return {"verifier": message}

    graph.add_node("researcher", researcher_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("verifier", verifier_node)

    graph.set_entry_point("researcher")
    graph.add_edge("researcher", "reviewer")
    graph.add_edge("reviewer", "synthesizer")
    graph.add_edge("synthesizer", "verifier")
    graph.add_edge("verifier", END)

    return graph


async def run_workflow(
    topic: str,
    *,
    session_id: str | None = None,
    retriever: VectorRetriever | None = None,
    store: SupabaseStore | None = None,
    run_id: str | None = None,
    event_broker=None,
    role_overrides: Dict[str, RoleConfig] | None = None,
) -> AgentState:
    session_id = session_id or new_session_id()
    retriever = retriever or VectorRetriever()
    store = store or SupabaseStore()

    graph = build_graph(
        retriever,
        store,
        run_id=run_id,
        event_broker=event_broker,
        role_overrides=role_overrides,
    )
    app = graph.compile()
    initial_state: AgentState = {"topic": topic, "session_id": session_id}
    result = await app.ainvoke(initial_state)
    result["session_id"] = session_id
    result["topic"] = topic
    events = []
    for role in ["researcher", "reviewer", "synthesizer", "verifier"]:
        if role in result:
            events.append(f"{role.capitalize()} step completed")
    result["events"] = events
    if event_broker and run_id:
        await event_broker.publish(
            run_id,
            {
                "type": "agent_stage",
                "role": "controller",
                "status": "complete",
                "events": events,
            },
        )
    return result

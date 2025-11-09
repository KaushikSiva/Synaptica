"""Role-specific behaviors for Researcher, Reviewer, Synthesizer, Verifier."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from backend.a2a_protocol import A2AMessage, make_message
from backend.config import RoleConfig, get_settings
from backend.llm.router import chat
from backend.rag.embed import embed_texts
from backend.rag.retriever import VectorRetriever
from backend.services.storage import SupabaseStore

logger = logging.getLogger(__name__)


async def _publish_event(event_broker, run_id: str | None, event: Dict[str, Any]) -> None:
    if run_id and event_broker:
        await event_broker.publish(run_id, event)


async def _retrieve_context(topic: str, retriever: VectorRetriever) -> List[Dict[str, Any]]:
    settings = get_settings()
    embeddings = await embed_texts([topic], model_name=settings.sentence_model)
    if not embeddings:
        return []
    try:
        hits = await retriever.similarity_search(embeddings[0], limit=5)
    except Exception:
        return []
    return hits


def _parse_critiques_payload(raw_content: str) -> List[Dict[str, Any]]:
    raw_content = (raw_content or "").strip()
    if not raw_content:
        return []

    def _load(text: str) -> List[Dict[str, Any]]:
        data = json.loads(text)
        if isinstance(data, dict):
            critiques = data.get("critiques")
            if isinstance(critiques, list):
                return critiques
        return []

    try:
        critiques = _load(raw_content)
        if critiques:
            return critiques
    except json.JSONDecodeError:
        pass

    start = raw_content.find("{")
    end = raw_content.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = raw_content[start : end + 1]
        try:
            critiques = _load(snippet)
            if critiques:
                return critiques
        except json.JSONDecodeError:
            return []
    return []


def _get_attr(obj: Any, field: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(field)
    return getattr(obj, field, None)


async def researcher(
    *,
    topic: str,
    session_id: str,
    retriever: VectorRetriever,
    store: SupabaseStore,
    run_id: str | None = None,
    event_broker=None,
    role_overrides: Dict[str, RoleConfig] | None = None,
) -> A2AMessage:
    logger.info("Researcher starting for session %s", session_id)
    await _publish_event(
        event_broker,
        run_id,
        {"type": "agent_stage", "role": "researcher", "status": "start"},
    )
    context = await _retrieve_context(topic, retriever)
    context_text = "\n".join(f"- {hit['title']}: {hit['chunk']}" for hit in context)
    messages = [
        {
            "role": "system",
            "content": "You are a meticulous AI researcher assembling evidence and hypotheses.",
        },
        {
            "role": "user",
            "content": f"Topic: {topic}\nContext:\n{context_text}\nGenerate a structured analysis with citations.",
        },
    ]
    override = role_overrides.get("researcher") if role_overrides else None
    llm_response = await chat("researcher", messages, override)
    body = {"analysis": llm_response.get("content", ""), "context": context}
    message = make_message(
        session_id=session_id,
        sender="Researcher",
        recipient="Reviewer",
        msg_type="analysis",
        topic=topic,
        body=body,
        citations=[{"source": hit.get("url"), "title": hit.get("title")} for hit in context],
    )
    await store.log_agent_message(session_id, "researcher", message.model_dump())
    logger.info("Researcher completed for session %s", session_id)
    await _publish_event(
        event_broker,
        run_id,
        {
            "type": "agent_stage",
            "role": "researcher",
            "status": "complete",
            "payload": message.dict(),
        },
    )
    return message


async def reviewer(
    *,
    topic: str,
    prior: A2AMessage,
    session_id: str,
    retriever: VectorRetriever,
    store: SupabaseStore,
    run_id: str | None = None,
    event_broker=None,
    role_overrides: Dict[str, RoleConfig] | None = None,
) -> A2AMessage:
    logger.info("Reviewer starting for session %s", session_id)
    await _publish_event(
        event_broker,
        run_id,
        {"type": "agent_stage", "role": "reviewer", "status": "start"},
    )
    context = await _retrieve_context(topic, retriever)
    reference_lines: List[str] = []
    source_catalog: Dict[int, Dict[str, Any]] = {}

    def add_reference(
        idx: int,
        title: str | None,
        url: str | None,
        source: str | None,
        snippet: str | None,
    ) -> None:
        sanitized_url = url if url and url.startswith("http") else None
        snippet_text = (snippet or "")[:220]
        reference_lines.append(
            f"[{idx}] {title or 'Reference'} — {sanitized_url or 'N/A'}\n{snippet_text}"
        )
        source_catalog[idx] = {
            "title": title or "Reference",
            "url": sanitized_url,
            "source": source or "reference",
            "snippet": snippet,
        }

    current_idx = 0
    for doc in context:
        current_idx += 1
        add_reference(
            current_idx,
            doc.get("title"),
            doc.get("url"),
            doc.get("source") or "review",
            doc.get("chunk"),
        )

    for citation in prior.citations or []:
        current_idx += 1
        add_reference(
            current_idx,
            _get_attr(citation, "title"),
            _get_attr(citation, "url") or _get_attr(citation, "source"),
            _get_attr(citation, "source") or "researcher",
            _get_attr(citation, "snippet"),
        )
    reference_block = "\n".join(reference_lines) or "(No additional sources retrieved)"
    messages = [
        {
            "role": "system",
            "content": (
                "You are a critical AI reviewer. Respond ONLY with valid JSON of the form "
                "{\"critiques\": [{\"text\": str, \"sources\": [int]}]}. "
                "Each critique should cite numbered sources using their indices."
                " Use an empty list for \"sources\" when no evidence exists."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Topic: {topic}\n"
                "Original analysis to critique:\n"
                f"{prior.body['analysis']}\n\n"
                "Reference snippets you can cite:\n"
                f"{reference_block}"
            ),
        },
    ]
    override = role_overrides.get("reviewer") if role_overrides else None
    llm_response = await chat("reviewer", messages, override)
    raw_content = llm_response.get("content", "")
    structured_critiques = _parse_critiques_payload(raw_content)

    formatted_lines = []
    unique_citations: Dict[str, Dict[str, Any]] = {}

    for entry in structured_critiques:
        text = entry.get("text", "").strip()
        indices_raw = entry.get("sources") or entry.get("source_indices") or []
        indices: List[int] = []
        for idx in indices_raw:
            try:
                indices.append(int(idx))
            except (TypeError, ValueError):
                continue
        resolved_sources = []
        links: List[str] = []
        for idx in indices:
            doc = source_catalog.get(idx)
            if not doc:
                continue
            resolved_sources.append(doc)
            url = doc.get("url")
            if url:
                links.append(url)
            key = url or doc.get("title") or str(idx)
            unique_citations[key] = doc
        entry["resolved_sources"] = resolved_sources
        entry["source_indices"] = indices
        entry["source_links"] = links
        entry["sources"] = links
        if links:
            formatted_lines.append(f"- {text} (Source: {', '.join(links)})")
        else:
            formatted_lines.append(f"- {text} (Source: —)")

    if not formatted_lines:
        formatted_lines.append(raw_content)

    body = {
        "critique": "\n".join(formatted_lines),
        "referenced_analysis": prior.body,
        "structured_critiques": structured_critiques,
    }
    message = make_message(
        session_id=session_id,
        sender="Reviewer",
        recipient="Synthesizer",
        msg_type="critique",
        topic=topic,
        body=body,
        citations=list(unique_citations.values()) or prior.citations,
    )
    await store.log_agent_message(session_id, "reviewer", message.model_dump())
    logger.info("Reviewer completed for session %s", session_id)
    await _publish_event(
        event_broker,
        run_id,
        {
            "type": "agent_stage",
            "role": "reviewer",
            "status": "complete",
            "payload": message.dict(),
        },
    )
    return message


async def synthesizer(
    *,
    topic: str,
    prior: A2AMessage,
    session_id: str,
    store: SupabaseStore,
    run_id: str | None = None,
    event_broker=None,
    role_overrides: Dict[str, RoleConfig] | None = None,
) -> A2AMessage:
    logger.info("Synthesizer starting for session %s", session_id)
    await _publish_event(
        event_broker,
        run_id,
        {"type": "agent_stage", "role": "synthesizer", "status": "start"},
    )
    messages = [
        {
            "role": "system",
            "content": "You merge analysis and critique into actionable insights.",
        },
        {
            "role": "user",
            "content": f"Synthesize a consensus for {topic} based on: {prior.body}",
        },
    ]
    override = role_overrides.get("synthesizer") if role_overrides else None
    llm_response = await chat("synthesizer", messages, override)
    body = {"synthesis": llm_response.get("content", ""), "inputs": prior.body}
    message = make_message(
        session_id=session_id,
        sender="Synthesizer",
        recipient="Verifier",
        msg_type="synthesis",
        topic=topic,
        body=body,
        citations=prior.citations,
    )
    await store.log_agent_message(session_id, "synthesizer", message.model_dump())
    logger.info("Synthesizer completed for session %s", session_id)
    await _publish_event(
        event_broker,
        run_id,
        {
            "type": "agent_stage",
            "role": "synthesizer",
            "status": "complete",
            "payload": message.dict(),
        },
    )
    return message


async def verifier(
    *,
    topic: str,
    prior: A2AMessage,
    session_id: str,
    store: SupabaseStore,
    run_id: str | None = None,
    event_broker=None,
    role_overrides: Dict[str, RoleConfig] | None = None,
) -> A2AMessage:
    logger.info("Verifier starting for session %s", session_id)
    await _publish_event(
        event_broker,
        run_id,
        {"type": "agent_stage", "role": "verifier", "status": "start"},
    )
    synthesis_text = prior.body.get("synthesis", "")
    if len(synthesis_text) > 1200:
        synthesis_text = synthesis_text[:1200] + "..."

    messages = [
        {
            "role": "system",
            "content": "You validate the final insights briefly. Respond in under 120 words, highlighting factual gaps, risks, and one recommended next step.",
        },
        {
            "role": "user",
            "content": f"Topic: {topic}\nSynthesis (trimmed): {synthesis_text}\nProvide a concise verification summary with risks and a next action.",
        },
    ]
    override = role_overrides.get("verifier") if role_overrides else None
    llm_response = await chat("verifier", messages, override)
    body = {"verification": llm_response.get("content", ""), "inputs": prior.body}
    message = make_message(
        session_id=session_id,
        sender="Verifier",
        recipient="controller",
        msg_type="verification",
        topic=topic,
        body=body,
        citations=prior.citations,
    )
    await store.log_agent_message(session_id, "verifier", message.model_dump())
    await store.save_insight(
        session_id,
        topic,
        {
            "topic": topic,
            "synthesis": prior.body.get("synthesis"),
            "verification": body["verification"],
            "citations": prior.citations,
        },
    )
    logger.info("Verifier completed for session %s", session_id)
    await _publish_event(
        event_broker,
        run_id,
        {
            "type": "agent_stage",
            "role": "verifier",
            "status": "complete",
            "payload": message.dict(),
        },
    )
    return message

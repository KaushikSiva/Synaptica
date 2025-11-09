import pytest

from backend.agents import graph, roles


class DummyStore:
    def __init__(self):
        self.messages = []
        self.insights = []

    async def log_agent_message(self, session_id, agent_role, message):
        self.messages.append((agent_role, message))

    async def save_insight(self, session_id, topic, payload):
        self.insights.append(payload)


class DummyRetriever:
    async def similarity_search(self, embedding, limit=5):
        return []


@pytest.mark.asyncio
async def test_agent_graph_runs(monkeypatch):
    async def fake_chat(role, messages):
        return {"content": f"{role} response"}

    async def fake_retrieve(topic, retriever):
        return [{"title": "stub", "chunk": "context", "url": "u"}]

    monkeypatch.setattr(roles, "chat", fake_chat)
    monkeypatch.setattr(roles, "_retrieve_context", fake_retrieve)

    store = DummyStore()
    retriever = DummyRetriever()

    result = await graph.run_workflow(
        "robotics", session_id="session-1", retriever=retriever, store=store
    )

    assert "verifier" in result
    assert store.insights

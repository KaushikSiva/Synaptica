import pytest

from backend.config import get_settings
from backend.llm import router


@pytest.mark.asyncio
async def test_router_dispatch(monkeypatch):
    async def fake_openai(config, messages):
        return {"provider": config.provider, "content": "openai"}

    async def fake_gemini(config, messages):
        return {"provider": config.provider, "content": "gemini"}

    monkeypatch.setenv("SYNTHESIZER_DEFAULT_PROVIDER", "gemini")
    monkeypatch.delenv("SYNTHESIZER_MODEL", raising=False)
    get_settings.cache_clear()

    monkeypatch.setattr(router, "_openai_compat_chat", fake_openai)
    monkeypatch.setattr(router, "_gemini_chat", fake_gemini)

    researcher = await router.chat("researcher", [])
    synthesizer = await router.chat("synthesizer", [])

    assert researcher["content"] == "openai"
    assert synthesizer["content"] == "gemini"

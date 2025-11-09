"""Role-aware LLM router supporting OpenAI-compatible and Gemini providers."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import httpx
import google.generativeai as genai

from backend.config import RoleConfig, get_role_config


async def _openai_compat_chat(config: RoleConfig, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not config.api_key:
        raise RuntimeError(f"API key missing for provider {config.provider}")
    if not config.base_url:
        raise RuntimeError(f"Base URL missing for provider {config.provider}")
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": 0.4,
    }
    if config.extra_params:
        payload.update(config.extra_params)
    async with httpx.AsyncClient(base_url=config.base_url, timeout=60) as client:
        response = await client.post("/chat/completions", json=payload, headers=headers)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:  # type: ignore[name-defined]
            detail = exc.response.text
            raise RuntimeError(
                f"Provider '{config.provider}' error ({exc.response.status_code}): {detail}"
            ) from exc
    data = response.json()
    return data["choices"][0]["message"]


async def _gemini_chat(config: RoleConfig, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not config.api_key:
        raise RuntimeError("Gemini API key missing for role")
    genai.configure(api_key=config.api_key)
    prompt = "\n\n".join(msg["content"] for msg in messages)
    model = genai.GenerativeModel(config.model)
    response = await asyncio.to_thread(model.generate_content, prompt)
    text = response.text or ""
    return {"role": "assistant", "content": text}


async def chat(
    role: str,
    messages: List[Dict[str, Any]],
    override: RoleConfig | None = None,
) -> Dict[str, Any]:
    config = override or get_role_config(role)
    provider = config.provider.lower()
    if provider == "gemini":
        return await _gemini_chat(config, messages)
    if provider in {"openai_compat", "moonshot"}:
        return await _openai_compat_chat(config, messages)
    raise ValueError(f"Unsupported provider '{config.provider}'")

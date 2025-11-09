"""Centralized settings + role-based model routing configuration."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict, List

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()

ROLE_PROVIDER_ENV_KEYS: Dict[str, List[str]] = {
    "researcher": ["RESEARCHER_PROVIDER", "RESEARCHER_DEFAULT_PROVIDER"],
    "reviewer": [
        "REVIEWER_PROVIDER",
        "REVIEWER_DEFAULT_PROVIDER",
        "REVIEWER_DEFAUT_PROVIDER",
    ],
    "synthesizer": ["SYNTHESIZER_PROVIDER", "SYNTHESIZER_DEFAULT_PROVIDER"],
    "verifier": ["VERIFIER_PROVIDER", "VERIFIER_DEFAULT_PROVIDER"],
}

PROVIDER_ALIAS_MAP = {
    "openai": "openai_compat",
    "openai_compat": "openai_compat",
    "oai": "openai_compat",
    "groq": "openai_compat",
    "gpt": "openai_compat",
    "openai_comp": "openai_compat",
    "openai_model": "openai_compat",
    "openai_compat_model": "openai_compat",
    "openai_compat_provider": "openai_compat",
    "openai/gpt-oss-120b": "openai_compat",
    "gemini": "gemini",
    "google": "gemini",
    "google_gemini": "gemini",
    "gemini_model": "gemini",
    "moonshot": "moonshot",
    "moonshot_model": "moonshot",
    "moonshotai": "moonshot",
    "moonshotai/kimi-k2-instruct": "moonshot",
    "kimi": "moonshot",
}


class RoleConfig(BaseModel):
    provider: str
    model: str
    base_url: str | None = None
    api_key: str | None = None
    extra_params: Dict[str, Any] = Field(default_factory=dict)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    supabase_url: str = Field(default="http://localhost:54321")
    supabase_anon_key: str = Field(default="local-anon-key")
    supabase_service_role: str | None = None
    database_url: str = Field(
        default="postgresql+psycopg://user:pass@localhost:5432/postgres"
    )
    pgvector_dim: int = Field(default=384)

    embeddings_provider: str = Field(default="open-source")
    sentence_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")

    youcom_api_key: str | None = Field(default=None)
    youcom_search_url: str = Field(default="https://api.you.com/search")
    youcom_express_url: str = Field(default="https://api.you.com/express")
    youcom_default_results: int = Field(default=6)
    youcom_timeout_seconds: int = Field(default=15)

    youtube_api_key: str | None = Field(default=None)
    openai_compat_api_key: str | None = Field(default=None, env="OPENAI_COMPAT_API_KEY")
    gemini_api_key: str | None = Field(default=None, env="GEMINI_API_KEY")
    moonshot_api_key: str | None = Field(default=None, env="MOONSHOT_API_KEY")

    openai_compat_model_default: str = Field(
        default="gpt-4o-mini", env="OPENAI_COMPAT_MODEL"
    )
    openai_compat_base_url_default: str = Field(
        default="https://api.openai.com/v1", env="OPENAI_COMPAT_BASE_URL"
    )
    gemini_model_default: str = Field(default="gemini-1.5-pro", env="GEMINI_MODEL")
    gemini_base_url_default: str | None = Field(default=None, env="GEMINI_BASE_URL")
    moonshot_model_default: str = Field(
        default="moonshotai/kimi-k2-instruct", env="MOONSHOT_MODEL"
    )
    moonshot_base_url_default: str | None = Field(
        default="https://api.moonshot.cn/v1", env="MOONSHOT_BASE_URL"
    )

    researcher_provider: str = Field(default="openai_compat")
    researcher_model: str | None = Field(default=None)
    researcher_base_url: str | None = Field(default=None)
    researcher_api_key: str | None = None

    reviewer_provider: str = Field(default="openai_compat")
    reviewer_model: str | None = Field(default=None)
    reviewer_base_url: str | None = Field(default=None)
    reviewer_api_key: str | None = None

    synthesizer_provider: str = Field(default="gemini")
    synthesizer_model: str | None = Field(default=None)
    synthesizer_base_url: str | None = Field(default=None)
    synthesizer_api_key: str | None = None

    verifier_provider: str = Field(default="openai_compat")
    verifier_model: str | None = Field(default=None)
    verifier_base_url: str | None = Field(default=None)
    verifier_api_key: str | None = None

    researcher_extra_params: str = Field(default="{}")
    reviewer_extra_params: str = Field(default="{}")
    synthesizer_extra_params: str = Field(default="{}")
    verifier_extra_params: str = Field(default="{}")

    @staticmethod
    def _parse_extra(raw: str) -> Dict[str, Any]:
        import json

        if not raw:
            return {}
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            return {}
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _clean(value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed or None

    @staticmethod
    def _normalize_provider_value(raw: str | None) -> str | None:
        cleaned = Settings._clean(raw)
        if not cleaned:
            return None
        token = cleaned.lower()
        alias = PROVIDER_ALIAS_MAP.get(token)
        if alias:
            return alias
        token_slug = token.replace("-", "_")
        alias = PROVIDER_ALIAS_MAP.get(token_slug)
        if alias:
            return alias
        if token_slug.endswith("_model"):
            alias = PROVIDER_ALIAS_MAP.get(token_slug[:-6])
            if alias:
                return alias
        if token_slug.endswith("_provider"):
            alias = PROVIDER_ALIAS_MAP.get(token_slug[:-9])
            if alias:
                return alias
        if "moonshot" in token or "kimi" in token:
            return "moonshot"
        if "gemini" in token:
            return "gemini"
        if any(key in token for key in ("openai", "gpt", "groq")):
            return "openai_compat"
        return None

    def _provider_override(self, role: str, fallback: str) -> str:
        env_keys = ROLE_PROVIDER_ENV_KEYS.get(role, [])
        for env_key in env_keys:
            normalized = self._normalize_provider_value(os.getenv(env_key))
            if normalized:
                return normalized
        return fallback

    def provider_api_key(self, provider: str) -> str | None:
        provider = provider.lower()
        if provider == "openai_compat":
            return self.openai_compat_api_key
        if provider == "gemini":
            return self.gemini_api_key
        if provider == "moonshot":
            return self.moonshot_api_key or self.openai_compat_api_key
        return None

    def provider_base_url(self, provider: str) -> str | None:
        provider = provider.lower()
        if provider == "openai_compat":
            return self.openai_compat_base_url_default
        if provider == "gemini":
            return self.gemini_base_url_default
        if provider == "moonshot":
            return self.moonshot_base_url_default or self.openai_compat_base_url_default
        return None

    def provider_model(self, provider: str) -> str:
        provider = provider.lower()
        if provider == "openai_compat":
            return self.openai_compat_model_default
        if provider == "gemini":
            return self.gemini_model_default
        if provider == "moonshot":
            return self.moonshot_model_default
        return self.openai_compat_model_default

    def _resolve_model(self, role_model: str | None, provider: str) -> str:
        cleaned = self._clean(role_model)
        if cleaned:
            return cleaned
        return self.provider_model(provider)

    def _resolve_base_url(self, role_base_url: str | None, provider: str) -> str | None:
        cleaned = self._clean(role_base_url)
        if cleaned:
            return cleaned
        return self.provider_base_url(provider)

    def roles(self) -> Dict[str, RoleConfig]:
        researcher_provider = self._provider_override(
            "researcher", self.researcher_provider
        )
        reviewer_provider = self._provider_override("reviewer", self.reviewer_provider)
        synthesizer_provider = self._provider_override(
            "synthesizer", self.synthesizer_provider
        )
        verifier_provider = self._provider_override("verifier", self.verifier_provider)

        return {
            "researcher": RoleConfig(
                provider=researcher_provider,
                model=self._resolve_model(
                    self.researcher_model, researcher_provider
                ),
                base_url=self._resolve_base_url(
                    self.researcher_base_url, researcher_provider
                ),
                api_key=self.researcher_api_key
                or self.provider_api_key(researcher_provider),
                extra_params=self._parse_extra(self.researcher_extra_params),
            ),
            "reviewer": RoleConfig(
                provider=reviewer_provider,
                model=self._resolve_model(self.reviewer_model, reviewer_provider),
                base_url=self._resolve_base_url(self.reviewer_base_url, reviewer_provider),
                api_key=self.reviewer_api_key
                or self.provider_api_key(reviewer_provider),
                extra_params=self._parse_extra(self.reviewer_extra_params),
            ),
            "synthesizer": RoleConfig(
                provider=synthesizer_provider,
                model=self._resolve_model(
                    self.synthesizer_model, synthesizer_provider
                ),
                base_url=self._resolve_base_url(
                    self.synthesizer_base_url, synthesizer_provider
                ),
                api_key=self.synthesizer_api_key
                or self.provider_api_key(synthesizer_provider),
                extra_params=self._parse_extra(self.synthesizer_extra_params),
            ),
            "verifier": RoleConfig(
                provider=verifier_provider,
                model=self._resolve_model(self.verifier_model, verifier_provider),
                base_url=self._resolve_base_url(self.verifier_base_url, verifier_provider),
                api_key=self.verifier_api_key
                or self.provider_api_key(verifier_provider),
                extra_params=self._parse_extra(self.verifier_extra_params),
            ),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def get_role_config(role: str) -> RoleConfig:
    role_key = role.lower()
    settings = get_settings()
    try:
        return settings.roles()[role_key]
    except KeyError as exc:
        raise ValueError(f"Unknown role '{role}'.") from exc

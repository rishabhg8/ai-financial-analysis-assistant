from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import tomllib
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["gemini", "groq", "openai", "openrouter"]
ProviderChoice = Literal["auto", "gemini", "groq", "openai", "openrouter"]
ModuleName = Literal["research", "stocks", "rag"]

# Ordered by live speed and tool-calling reliability on OpenRouter free tier.
FREE_MODEL_FALLBACK_CHAIN: tuple[str, ...] = (
    "nvidia/nemotron-3.5-lightning:free",
    "google/gemma-4-26b-a4b-it:free",
    "recursive/flint-v1.1:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
)

# Smart per-module provider preference in "auto" mode:
# - RAG & Stocks prefer Groq (3-9s with openai/gpt-oss-120b) -> failover to OpenRouter/Gemini
# - Research prefers OpenRouter (1M ctx, long-form reports, saves Groq TPM) -> instant failover to Groq
MODULE_PROVIDER_PRIORITY: dict[ModuleName, tuple[ProviderName, ...]] = {
    "rag": ("groq", "gemini", "openrouter", "openai"),
    "stocks": ("groq", "gemini", "openrouter", "openai"),
    "research": ("openrouter", "groq", "gemini", "openai"),
}


@dataclass(frozen=True)
class ProviderSpec:
    name: ProviderName
    label: str
    base_url: str
    default_model: str
    models: tuple[str, ...]
    key_url: str


@dataclass(frozen=True)
class ModelAttempt:
    provider: ProviderName
    model_id: str
    api_key: str
    base_url: str


PROVIDERS: dict[ProviderName, ProviderSpec] = {
    "groq": ProviderSpec(
        name="groq",
        label="Groq (Free Tier)",
        base_url="https://api.groq.com/openai/v1",
        default_model="openai/gpt-oss-120b",
        models=("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"),
        key_url="https://console.groq.com/keys",
    ),
    "openrouter": ProviderSpec(
        name="openrouter",
        label="OpenRouter (Free Tier)",
        base_url="https://openrouter.ai/api/v1",
        default_model="nvidia/nemotron-3.5-lightning:free",
        models=FREE_MODEL_FALLBACK_CHAIN,
        key_url="https://openrouter.ai/keys",
    ),
    "gemini": ProviderSpec(
        name="gemini",
        label="Google Gemini (Free Tier)",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-2.5-flash",
        models=("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"),
        key_url="https://aistudio.google.com/apikey",
    ),
    "openai": ProviderSpec(
        name="openai",
        label="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        models=("gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano"),
        key_url="https://platform.openai.com/api-keys",
    ),
}


def build_candidate_models(provider: ProviderName, model_id: str, max_candidates: int = 3) -> list[str]:
    """Return ordered models to try within a single provider."""
    candidates = [model_id]
    if provider == "openrouter" and (model_id == "openrouter/free" or model_id.endswith(":free")):
        # Prefer fast verified free models ahead of the generic openrouter/free auto-router
        if model_id == "openrouter/free":
            candidates = list(FREE_MODEL_FALLBACK_CHAIN)
        else:
            for fb in FREE_MODEL_FALLBACK_CHAIN:
                if fb not in candidates:
                    candidates.append(fb)
    elif provider in ("gemini", "groq"):
        for fb in PROVIDERS[provider].models:
            if fb not in candidates:
                candidates.append(fb)
    return candidates[:max_candidates]


def _load_streamlit_secrets() -> dict:
    secrets_path = Path(".streamlit/secrets.toml")
    if not secrets_path.is_file():
        return {}
    try:
        with secrets_path.open("rb") as f:
            return tomllib.load(f)
    except Exception:
        return {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "auto"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    openrouter_api_key: str = ""
    openrouter_model: str = "nvidia/nemotron-3.5-lightning:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: list[str] = ["*"]

    def api_key_for(self, provider: ProviderName) -> str:
        mapping = {
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
            "openai": self.openai_api_key,
            "openrouter": self.openrouter_api_key,
        }
        return mapping[provider].strip()

    def default_model_for(self, provider: ProviderName) -> str:
        mapping = {
            "gemini": self.gemini_model,
            "groq": self.groq_model,
            "openai": self.openai_model,
            "openrouter": self.openrouter_model,
        }
        val = mapping[provider].strip()
        if provider == "openrouter" and val == "openrouter/free":
            return PROVIDERS["openrouter"].default_model
        return val or PROVIDERS[provider].default_model

    def base_url_for(self, provider: ProviderName) -> str:
        if provider == "openrouter":
            return self.openrouter_base_url
        return PROVIDERS[provider].base_url

    def configured_providers(self) -> list[ProviderName]:
        return [p for p in ("groq", "openrouter", "gemini", "openai") if self.api_key_for(p)]  # type: ignore[arg-type]

    def resolve_default_provider(self) -> ProviderChoice:
        explicit = self.llm_provider.strip().lower()
        if explicit == "auto" or not explicit:
            return "auto"
        if explicit in PROVIDERS:
            return explicit  # type: ignore[return-value]
        return "auto"

    def preferred_provider_for_module(self, module: ModuleName) -> ProviderName:
        for p in MODULE_PROVIDER_PRIORITY[module]:
            if self.api_key_for(p):
                return p
        return MODULE_PROVIDER_PRIORITY[module][0]

    def all_configured_secrets(self) -> list[str]:
        return [
            k
            for k in (
                self.gemini_api_key,
                self.groq_api_key,
                self.openai_api_key,
                self.openrouter_api_key,
            )
            if k and k.strip()
        ]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    secrets = _load_streamlit_secrets()
    if not settings.gemini_api_key and secrets.get("GEMINI_API_KEY"):
        settings.gemini_api_key = str(secrets["GEMINI_API_KEY"])
    if not settings.groq_api_key and secrets.get("GROQ_API_KEY"):
        settings.groq_api_key = str(secrets["GROQ_API_KEY"])
    if not settings.openai_api_key and secrets.get("OPENAI_API_KEY"):
        settings.openai_api_key = str(secrets["OPENAI_API_KEY"])
    if not settings.openrouter_api_key and secrets.get("OPENROUTER_API_KEY"):
        settings.openrouter_api_key = str(secrets["OPENROUTER_API_KEY"])

    if settings.gemini_model == "gemini-2.5-flash" and secrets.get("GEMINI_MODEL"):
        settings.gemini_model = str(secrets["GEMINI_MODEL"])
    if settings.groq_model == "openai/gpt-oss-120b" and secrets.get("GROQ_MODEL"):
        settings.groq_model = str(secrets["GROQ_MODEL"])
    if settings.openai_model == "gpt-4o-mini" and secrets.get("OPENAI_MODEL"):
        settings.openai_model = str(secrets["OPENAI_MODEL"])
    if settings.openrouter_model == "nvidia/nemotron-3.5-lightning:free" and secrets.get("OPENROUTER_MODEL"):
        settings.openrouter_model = str(secrets["OPENROUTER_MODEL"])
    if settings.llm_provider == "auto" and secrets.get("LLM_PROVIDER"):
        settings.llm_provider = str(secrets["LLM_PROVIDER"])
    return settings

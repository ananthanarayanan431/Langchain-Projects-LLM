"""Shared API-key loader for every project in this repo.

Put your keys in ONE file, `.env` at the repo root (copy `.env.example`).
Each project's `constant.py` re-exports the names below, so scripts like
`from constant import openai` keep working unchanged.
"""

import os
from pathlib import Path

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_root_env() -> None:
    """Load the repo-root .env into os.environ.

    A value already set in your shell wins, unless it is empty (some project
    folders ship an empty .env placeholder that would otherwise blank it out).
    """
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    for key, value in dotenv_values(env_file).items():
        if value and not os.environ.get(key):
            os.environ[key] = value


_load_root_env()


def _get(name: str) -> str:
    return os.environ.get(name, "")


# --- Canonical names (match the variables in .env.example) ---
OPENAI_API_KEY = _get("OPENAI_API_KEY")
GOOGLE_API_KEY = _get("GOOGLE_API_KEY")
HUGGINGFACEHUB_API_TOKEN = _get("HUGGINGFACEHUB_API_TOKEN")
GROQ_API_KEY = _get("GROQ_API_KEY")
ANTHROPIC_API_KEY = _get("ANTHROPIC_API_KEY")
REPLICATE_API_TOKEN = _get("REPLICATE_API_TOKEN")
PINECONE_API_KEY = _get("PINECONE_API_KEY")
PINECONE_API_ENV = _get("PINECONE_API_ENV")
SERPER_API_KEY = _get("SERPER_API_KEY")
GOOGLE_SEARCH_API_KEY = _get("GOOGLE_SEARCH_API_KEY")
ACTIVELOOP_TOKEN = _get("ACTIVELOOP_TOKEN")
ACTIVELOOP_ORG = _get("ACTIVELOOP_ORG")
EMBEDDING_MODEL_NAME = _get("EMBEDDING_MODEL_NAME") or "sentence-transformers/all-MiniLM-L6-v2"

# --- Model selection for the modern (LangChain 1.x) projects ---
# Format is "provider:model", e.g. "openai:gpt-6-luna", "anthropic:claude-sonnet-5-5",
# "google_genai:gemini-3.8-flash", "groq:openai/gpt-oss-120b" or "ollama:llama3.2" (free, runs locally).
DEFAULT_CHAT_MODEL = "openai:gpt-6-luna"
DEFAULT_EMBEDDING_MODEL = "openai:text-embedding-3-small"
LLM_MODEL = _get("LLM_MODEL") or DEFAULT_CHAT_MODEL
EMBEDDING_MODEL = _get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL

# --- Aliases used by the original scripts (kept so nothing breaks) ---
openai = openai_key = anantha_api = kamalesh_oepnai = OPENAI_API_KEY
huggingface = hugging_face = HUGGINGFACEHUB_API_TOKEN
Gemini_API = GOOGLE_API_KEY
google_searchAPI_key = GOOGLE_SEARCH_API_KEY
DeepLake = ACTIVELOOP_TOKEN
org = ACTIVELOOP_ORG


# Which environment variable each provider needs (Ollama runs locally: no key).
PROVIDER_KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
    "mistralai": "MISTRAL_API_KEY",
}


class MissingAPIKeyError(RuntimeError):
    """Raised when the chosen provider's API key is not configured."""


def _check_key(model: str) -> None:
    provider = model.split(":", 1)[0] if ":" in model else "openai"
    key = PROVIDER_KEYS.get(provider)
    if key and not os.environ.get(key):
        raise MissingAPIKeyError(
            f"Model '{model}' needs {key}, which is not set.\n"
            f"  Fix: add {key}=... to {REPO_ROOT / '.env'} (copy .env.example),\n"
            f"  or switch provider with LLM_MODEL=..., e.g. LLM_MODEL=ollama:llama3.2 (free, local).\n"
            f"  Tip: every project's offline tests run without any key: uv run pytest"
        )


def _friendly_missing_key_hook(exc_type, exc, tb, _default=__import__("sys").excepthook):
    """Show a short message instead of a traceback when a script has no API key."""
    if issubclass(exc_type, MissingAPIKeyError):
        print(f"\n🔑 {exc}\n", file=__import__("sys").stderr)
    else:
        _default(exc_type, exc, tb)


__import__("sys").excepthook = _friendly_missing_key_hook


def get_chat_model(model: str | None = None, **kwargs):
    """Return a chat model for any provider, chosen by LLM_MODEL in .env.

    Switch every project to Claude, Gemini or a local Ollama model by changing
    one line in .env; no code changes needed. Needs LangChain >= 0.3.
    Raises MissingAPIKeyError (with fix instructions) if the provider key is unset.
    """
    from langchain.chat_models import init_chat_model

    model = model or LLM_MODEL
    _check_key(model)
    return init_chat_model(model, **kwargs)


def get_embeddings(model: str | None = None, **kwargs):
    """Return an embeddings model chosen by EMBEDDING_MODEL in .env (LangChain 1.x)."""
    from langchain.embeddings import init_embeddings

    return init_embeddings(model or EMBEDDING_MODEL, **kwargs)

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

# --- Aliases used by the original scripts (kept so nothing breaks) ---
openai = openai_key = anantha_api = kamalesh_oepnai = OPENAI_API_KEY
huggingface = hugging_face = HUGGINGFACEHUB_API_TOKEN
Gemini_API = GOOGLE_API_KEY
google_searchAPI_key = GOOGLE_SEARCH_API_KEY
DeepLake = ACTIVELOOP_TOKEN
org = ACTIVELOOP_ORG

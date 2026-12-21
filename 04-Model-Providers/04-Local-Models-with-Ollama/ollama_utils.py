"""Small helpers so scripts fail with advice, not a traceback, when Ollama isn't ready."""

import os
import sys

import httpx

OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "llama3.2")          # ~2 GB, runs on most laptops
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")  # ~270 MB


def installed_models(base_url: str = OLLAMA_URL) -> list[str] | None:
    """Names of locally pulled models, or None if the Ollama server isn't reachable."""
    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=2)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    return [m["name"] for m in response.json().get("models", [])]


def problems(needed: list[str], base_url: str = OLLAMA_URL) -> list[str]:
    """What the learner must do before the script can run (empty list = ready)."""
    models = installed_models(base_url)
    if models is None:
        return [f"Ollama is not running at {base_url}.",
                "Install it from https://ollama.com/download, then start it (open the app, or run `ollama serve`)."]
    have = {m.split(":")[0] for m in models} | set(models)
    return [f"Model '{name}' is not pulled yet. Run:  ollama pull {name}" for name in needed if name not in have]


def require(*needed: str) -> None:
    """Exit with a friendly checklist if Ollama or a model is missing."""
    todo = problems(list(needed))
    if todo:
        print("Not ready yet:\n  - " + "\n  - ".join(todo))
        sys.exit(1)

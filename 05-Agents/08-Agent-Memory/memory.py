"""Long-term memory helpers and tools shared by the scripts in this folder.

Two kinds of long-term memory, both stored in a LangGraph Store:
  * Episodic / semantic memories : many small facts ("prefers vegetarian food"), searched by
                                   meaning with embeddings. Namespace: (user_id, "memories")
  * Profile                      : ONE document per user that you keep updating
                                   (name, language, goals). Namespace: (user_id, "profile")
Namespaces keep users apart: a search in ("alice", "memories") can never see Bob's data.
"""

import uuid
from dataclasses import dataclass

from langchain.tools import ToolRuntime, tool
from langgraph.store.memory import InMemoryStore


@dataclass
class UserContext:
    user_id: str


def make_store(embeddings, dims: int) -> InMemoryStore:
    """An in-memory store with a semantic-search index on the 'text' field.

    InMemoryStore is lost on exit; production apps use PostgresStore with the same API.
    """
    return InMemoryStore(index={"embed": embeddings, "dims": dims, "fields": ["text"]})


def memories_ns(user_id: str) -> tuple[str, str]:
    return (user_id, "memories")


def profile_ns(user_id: str) -> tuple[str, str]:
    return (user_id, "profile")


# ------------------------------------------------------------------ plain functions
def save(store, user_id: str, text: str, kind: str = "fact") -> str:
    key = uuid.uuid4().hex[:8]
    store.put(memories_ns(user_id), key, {"text": text, "kind": kind})
    return key


def search(store, user_id: str, query: str, limit: int = 3) -> list[dict]:
    hits = store.search(memories_ns(user_id), query=query, limit=limit)
    return [{"id": h.key, "text": h.value["text"], "score": round(h.score or 0, 3)} for h in hits]


def list_all(store, user_id: str) -> list[dict]:
    """Privacy: let users SEE everything you remember about them."""
    items = store.search(memories_ns(user_id), limit=1000)
    profile = store.get(profile_ns(user_id), "main")
    out = [{"id": i.key, **i.value} for i in items]
    if profile:
        out.append({"id": "profile", **profile.value})
    return out


def delete_all(store, user_id: str) -> int:
    """Privacy: 'forget me'. Removes every memory and the profile for one user."""
    items = store.search(memories_ns(user_id), limit=1000)
    for item in items:
        store.delete(memories_ns(user_id), item.key)
    if store.get(profile_ns(user_id), "main"):
        store.delete(profile_ns(user_id), "main")
        return len(items) + 1
    return len(items)


# ------------------------------------------------------------------ agent tools
# The agent decides itself when to remember, recall or forget. `runtime` is injected
# by LangChain (hidden from the model): it carries the store and the current user.
@tool
def save_memory(text: str, kind: str, runtime: ToolRuntime[UserContext]) -> str:
    """Save a lasting fact about the user, e.g. a preference, goal or personal detail.
    kind is one of: preference, fact, goal. Do not save passwords or card numbers."""
    key = save(runtime.store, runtime.context.user_id, text, kind)
    return f"Saved memory {key}: {text}"


@tool
def recall_memories(query: str, runtime: ToolRuntime[UserContext]) -> str:
    """Search what you remember about the user. Use before answering personal questions."""
    hits = search(runtime.store, runtime.context.user_id, query)
    return "\n".join(f"[{h['id']}] {h['text']}" for h in hits) or "No memories found."


@tool
def forget_memory(memory_id: str, runtime: ToolRuntime[UserContext]) -> str:
    """Delete one memory by id when the user asks you to forget something."""
    runtime.store.delete(memories_ns(runtime.context.user_id), memory_id)
    return f"Forgot memory {memory_id}."


MEMORY_TOOLS = [save_memory, recall_memories, forget_memory]

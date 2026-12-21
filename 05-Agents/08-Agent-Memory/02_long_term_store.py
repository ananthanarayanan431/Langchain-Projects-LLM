"""Step 2: long-term memory with a LangGraph Store. Survives across threads.

Short-term memory lives in ONE thread. Long-term memory lives in a Store, keyed by
namespace, so a brand-new conversation next week can still use it.
  * put(namespace, key, value)            save a JSON document
  * search(namespace, query=..., limit=)  semantic search (embeddings) inside a namespace
  * search(namespace, filter={...})       exact filter on fields
  * get / delete                          by key
This script uses only embeddings (EMBEDDING_MODEL in .env), no chat model.

Run:  uv run 02_long_term_store.py
"""

from llm_config import get_embeddings
from memory import make_store, profile_ns, save, search


def seed(store) -> None:
    save(store, "alice", "Alice is vegetarian and loves South Indian food", "preference")
    save(store, "alice", "Alice is preparing for a data engineering interview in March", "goal")
    save(store, "alice", "Alice lives in Bengaluru", "fact")
    save(store, "bob", "Bob is allergic to peanuts", "fact")
    store.put(profile_ns("alice"), "main", {"name": "Alice", "language": "English", "level": "intermediate"})


def main() -> None:
    embeddings = get_embeddings()
    dims = len(embeddings.embed_query("dimension probe"))
    store = make_store(embeddings, dims)
    seed(store)

    for query in ("what should I cook for her?", "what is she studying for?"):
        print(f"\nalice / {query!r}")
        for hit in search(store, "alice", query):
            print(f"  {hit['score']:.3f}  {hit['text']}")

    print("\nbob / 'food' -> only Bob's memories (namespaces isolate users):")
    for hit in search(store, "bob", "food"):
        print("  ", hit["text"])

    goals = store.search(("alice", "memories"), filter={"kind": "goal"})
    print("\nFilter kind=goal:", [g.value["text"] for g in goals])
    print("Profile:", store.get(profile_ns("alice"), "main").value)


if __name__ == "__main__":
    main()

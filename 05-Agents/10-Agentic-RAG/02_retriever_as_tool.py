"""Step 2: the simpler alternative: give an agent a search tool and let it decide.

`create_agent` + one retriever tool is often enough: the model chooses WHEN to search,
WHAT to search for, and can search several times for multi-part questions.

Graph (step 1)               vs   Agent with a tool (step 2)
--------------------------------  -----------------------------------
you control every step            the model controls the steps
guaranteed checks (grade, ground) checks only if the model bothers
predictable cost and latency      cost varies with the question
best for: production Q&A,         best for: open-ended, multi-part
compliance, strict citations      questions; fast prototyping

Run:  uv run 02_retriever_as_tool.py "How do I roll back a bad deploy, and can I deploy on Friday?"
"""

import sys

from langchain.agents import create_agent
from langchain.tools import tool

from llm_config import get_chat_model, get_embeddings
from retrieval import build_store, format_docs

SYSTEM_PROMPT = (
    "You answer questions about the Lumen Labs engineering handbook. Always search before answering; "
    "search again with different words if results look off. Cite source file names. "
    "If the handbook does not cover it, say so."
)


def make_search_tool(store, k: int = 4):
    @tool
    def search_handbook(query: str) -> str:
        """Search the engineering handbook (on-call, incidents, deploys, reviews, expenses, time off, security)."""
        return format_docs(store.similarity_search(query, k=k))

    return search_handbook


def build_agent(model, store):
    return create_agent(model, [make_search_tool(store)], system_prompt=SYSTEM_PROMPT)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "How do I roll back a bad deploy, and can I deploy on a Friday?"
    agent = build_agent(get_chat_model(), build_store(get_embeddings()))
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", []) or []:
            print(f"  -> search_handbook({call['args']['query']!r})")
    print("\nA:", result["messages"][-1].text)


if __name__ == "__main__":
    main()

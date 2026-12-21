"""Step 1: corrective RAG as an explicit graph.

Plain RAG retrieves once and hopes. This graph *checks its own work*:
  grade the documents -> rewrite the query if nothing relevant came back (bounded)
  -> answer with sources -> verify the answer is grounded (bounded retry).
You decide the control flow; the model only fills in small, structured decisions.

Run:  uv run 01_corrective_rag_graph.py "prod is down at 3am, who do I call?"
      uv run 01_corrective_rag_graph.py --mermaid      # print the graph diagram
"""

import sys

from graph_rag import build_graph
from llm_config import get_chat_model, get_embeddings
from retrieval import build_store


def ask(graph, question: str, verbose: bool = True) -> dict:
    final = {}
    for update in graph.stream({"question": question}, stream_mode="updates"):
        for node, changes in update.items():
            final.update(changes or {})
            if verbose:
                detail = changes.get("query") if node in ("retrieve", "rewrite") else ""
                if node == "grade":
                    detail = f"{len(changes['documents'])} relevant"
                print(f"  [{node}] {detail}")
    return final


def main() -> None:
    if "--mermaid" in sys.argv:  # drawing needs no API key: use a placeholder model, no store
        from llm_config.testing import FakeToolModel

        print(build_graph(FakeToolModel([]), store=None).get_graph().draw_mermaid())
        return
    graph = build_graph(get_chat_model(), build_store(get_embeddings()))
    question = " ".join(sys.argv[1:]) or "Prod is down at 3am and the person on call isn't answering. What happens?"
    result = ask(graph, question)
    print(f"\nA: {result['answer'].answer}\nSources: {', '.join(result['answer'].sources) or '-'}"
          f"\nGrounded: {result['grounded']}")


if __name__ == "__main__":
    main()

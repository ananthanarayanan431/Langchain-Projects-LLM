"""Corrective RAG as a LangGraph state machine.

    START -> retrieve -> grade ──relevant──────────────► generate -> check_grounded ─► END
                ▲          │                               ▲              │
                │          ├─nothing relevant, tries left─► rewrite ──┐   └─not grounded,
                └──────────┼──────────────────────────────────────────┘     retries left ─► generate
                           └─nothing relevant, no tries left─► give_up -> END

Every loop is bounded (MAX_REWRITES, MAX_GENERATIONS): an agent you cannot bound
is an agent you cannot put in production.
"""

from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from retrieval import format_docs

MAX_REWRITES = 2
MAX_GENERATIONS = 2


# --- structured outputs: the model returns data our code can branch on ------------
class Grade(BaseModel):
    """Which retrieved documents help answer the question."""

    relevant_ids: list[int] = Field(description="Ids [n] of the documents that help answer the question")


class Rewrite(BaseModel):
    """A better search query."""

    query: str = Field(description="A search query likely to find the answer in an employee handbook")


class Answer(BaseModel):
    """The final answer with its sources."""

    answer: str = Field(description="Answer using only the documents")
    sources: list[str] = Field(description="File names of the documents used, e.g. 'deploys.md'")


class Groundedness(BaseModel):
    """Whether the answer is fully supported by the documents."""

    grounded: bool = Field(description="True only if every claim in the answer is supported by the documents")


class RAGState(TypedDict, total=False):
    question: str
    query: str
    documents: list[Document]
    rewrites: int
    generations: int
    answer: Answer
    grounded: bool


def build_graph(model, store, k: int = 4):
    grader = model.with_structured_output(Grade)
    rewriter = model.with_structured_output(Rewrite)
    writer = model.with_structured_output(Answer)
    checker = model.with_structured_output(Groundedness)

    def retrieve(state: RAGState) -> RAGState:
        query = state.get("query") or state["question"]
        return {"query": query, "documents": store.similarity_search(query, k=k)}

    def grade(state: RAGState) -> RAGState:
        docs = state["documents"]
        result = grader.invoke(
            f"Question: {state['question']}\n\nDocuments:\n{format_docs(docs)}\n\n"
            "Return the ids of the documents that contain information that helps answer the question."
        )
        keep = [docs[i] for i in result.relevant_ids if 0 <= i < len(docs)]
        return {"documents": keep}

    def rewrite(state: RAGState) -> RAGState:
        result = rewriter.invoke(
            f"The search query '{state['query']}' found nothing useful for the question "
            f"'{state['question']}'. Write a different query using the vocabulary an internal "
            "engineering handbook would use."
        )
        return {"query": result.query, "rewrites": state.get("rewrites", 0) + 1}

    def generate(state: RAGState) -> RAGState:
        answer = writer.invoke(
            f"Answer the question using ONLY these documents.\n\n{format_docs(state['documents'])}\n\n"
            f"Question: {state['question']}"
        )
        return {"answer": answer, "generations": state.get("generations", 0) + 1}

    def check_grounded(state: RAGState) -> RAGState:
        result = checker.invoke(
            f"Documents:\n{format_docs(state['documents'])}\n\nAnswer: {state['answer'].answer}\n\n"
            "Is every claim in the answer supported by the documents?"
        )
        return {"grounded": result.grounded}

    def give_up(state: RAGState) -> RAGState:
        return {"answer": Answer(answer="I couldn't find this in the handbook.", sources=[]), "grounded": True}

    # --- routing functions: plain Python deciding the next node ---------------
    def after_grade(state: RAGState) -> str:
        if state["documents"]:
            return "generate"
        return "rewrite" if state.get("rewrites", 0) < MAX_REWRITES else "give_up"

    def after_check(state: RAGState) -> str:
        if state["grounded"] or state["generations"] >= MAX_GENERATIONS:
            return END
        return "generate"

    graph = StateGraph(RAGState)
    for name, fn in [("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite),
                     ("generate", generate), ("check_grounded", check_grounded), ("give_up", give_up)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "give_up"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "check_grounded")
    graph.add_conditional_edges("check_grounded", after_check, ["generate", END])
    graph.add_edge("give_up", END)
    return graph.compile()

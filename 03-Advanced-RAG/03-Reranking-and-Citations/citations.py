"""Answers that cite their sources, and a check that the citations are real.

LLMs can invent citations. So we (1) ask for a *structured* answer whose citations
are exact quotes, then (2) verify in code that every quote appears in a retrieved chunk
from the cited source. Never show users a citation you have not checked.
"""

import re

from langchain_core.documents import Document
from pydantic import BaseModel, Field

SYSTEM_PROMPT = """Answer the question using ONLY the context below.
Each context block starts with [source: <file>]. Support every claim with a citation:
the source file name and a short quote copied EXACTLY (word for word) from that block.
If the context does not contain the answer, say "I don't know" and return no citations.

Context:
{context}"""


class Citation(BaseModel):
    source: str = Field(description="File name of the source, e.g. 'returns.md'")
    quote: str = Field(description="A short quote copied word for word from that source")


class CitedAnswer(BaseModel):
    """An answer grounded in the provided context."""

    answer: str = Field(description="The answer to the user's question")
    citations: list[Citation] = Field(default_factory=list, description="Evidence for the answer")


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[source: {d.metadata['source']}]\n{d.page_content}" for d in docs)


def answer_with_citations(model, question: str, docs: list[Document]) -> CitedAnswer:
    structured = model.with_structured_output(CitedAnswer)
    return structured.invoke([
        ("system", SYSTEM_PROMPT.format(context=format_context(docs))),
        ("human", question),
    ])


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_citations(answer: CitedAnswer, docs: list[Document]) -> list[tuple[Citation, bool]]:
    """A citation is valid only if its quote appears in a retrieved chunk from that source."""
    results = []
    for citation in answer.citations:
        quote = _normalise(citation.quote)
        ok = bool(quote) and any(
            d.metadata["source"] == citation.source and quote in _normalise(d.page_content) for d in docs
        )
        results.append((citation, ok))
    return results

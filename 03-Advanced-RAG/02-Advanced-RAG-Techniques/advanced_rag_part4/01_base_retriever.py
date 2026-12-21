"""Contextual compression, part 1: the plain FAISS retriever the later parts compress.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_base_retriever.py
"""

from common import build_retriever, pretty_print_docs

retriever = build_retriever()

docs = retriever.get_relevant_documents("What is LangSmith?")

pretty_print_docs(docs)

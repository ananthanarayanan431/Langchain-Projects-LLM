"""Self-query, part 1: let the LLM turn a question into a search plus a metadata filter.

"What wines come from Italy?" becomes a filter on `country`, not just a vector search.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_self_query_retriever.py
"""

from langchain.retrievers.self_query.base import SelfQueryRetriever

from common import build_vectorstore, document_content_description, llm, metadata_field_info

vectorstore = build_vectorstore()

retriever = SelfQueryRetriever.from_llm(
    llm,
    vectorstore,
    document_content_description,
    metadata_field_info,
    verbose=True
)

print(retriever.get_relevant_documents("What are some red wines"))

print(retriever.get_relevant_documents("I want a wine that has fruity nodes"))

print(retriever.get_relevant_documents("I want a wine that has fruity nodes and has a rating above 97"))

print(retriever.get_relevant_documents("What wines come from Italy?"))

print(retriever.get_relevant_documents("What's a wine after 2015 but before 2020 that's all earthy"))

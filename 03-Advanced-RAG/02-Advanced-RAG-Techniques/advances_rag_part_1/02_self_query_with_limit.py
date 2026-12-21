"""Self-query, part 2: let the LLM also pick how many results to return.

With enable_limit=True, "two that have a rating above 97" sets k=2 as well as the filter.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_self_query_with_limit.py
"""

from langchain.retrievers.self_query.base import SelfQueryRetriever

from common import build_vectorstore, document_content_description, llm, metadata_field_info

vectorstore = build_vectorstore()

# ## **Using Filter K**

retriever = SelfQueryRetriever.from_llm(
    llm,
    vectorstore,
    document_content_description,
    metadata_field_info,
    enable_limit=True,
    verbose=True,
)

print(retriever.get_relevant_documents("what are two that have a rating above 97"))

print("By deafult the value of K is 2")

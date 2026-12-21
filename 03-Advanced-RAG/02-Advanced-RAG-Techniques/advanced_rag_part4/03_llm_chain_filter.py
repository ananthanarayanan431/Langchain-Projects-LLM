"""Contextual compression, part 3: LLMChainFilter drops chunks the model judges irrelevant.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 03_llm_chain_filter.py
"""

# # **LLMChainFilter**

from langchain.retrievers import ContextualCompressionRetriever

from common import build_retriever, llm, pretty_print_docs

retriever = build_retriever()

print("""Uses an LLM chain to select out the queries to show the final LLM - This could be shown to a model fine tuned to do this

"YES" we show it or "NO" we don't show it""")

from langchain.retrievers.document_compressors import LLMChainFilter

filter_ = LLMChainFilter.from_llm(llm)

print(filter_.llm_chain.prompt)

compression_retriever = ContextualCompressionRetriever(base_compressor=filter_, base_retriever=retriever)

compressed_docs = compression_retriever.get_relevant_documents("What is LangSmith")
pretty_print_docs(compressed_docs)

"""Contextual compression, part 2: LLMChainExtractor keeps only the relevant sentences of each chunk.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_llm_chain_extractor.py
"""

# # **LLMChainExtractor + Contextual compression**

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

from common import build_retriever, llm, pretty_print_docs

retriever = build_retriever()

compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever
)

print(compressor.llm_chain.prompt)

compressed_docs = compression_retriever.get_relevant_documents("What is Langsmith?")

pretty_print_docs(compressed_docs)

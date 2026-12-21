"""Contextual compression, part 4: EmbeddingsFilter keeps chunks above a similarity threshold, with no LLM call.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 04_embeddings_filter.py
"""

# # **EmbeddingsFilter**

from langchain.retrievers import ContextualCompressionRetriever
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI

from common import build_retriever, pretty_print_docs

retriever = build_retriever()

embeddings = GoogleGenerativeAIEmbeddings(model = "models/gemini-embedding-001")

from langchain.retrievers.document_compressors import EmbeddingsFilter

embeddings_filter = EmbeddingsFilter(embeddings=embeddings, similarity_threshold=0.16)
compression_retriever = ContextualCompressionRetriever(base_compressor=embeddings_filter, base_retriever=retriever)

compressed_docs = compression_retriever.get_relevant_documents("What is LangSmith")
pretty_print_docs(compressed_docs)

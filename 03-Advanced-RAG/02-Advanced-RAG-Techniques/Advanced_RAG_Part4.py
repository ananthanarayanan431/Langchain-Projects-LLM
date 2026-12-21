"""Advanced_RAG_Part4

Converted from the Jupyter notebook Advanced_RAG_Part4.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "Advanced_RAG_Part4.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !pip install -q langchain_experimental langchain_core google-generativeai==0.3.1 google-ai-generativelanguage==0.4.0 langchain-google-genai
# !pip install -q "langchain[docarray]"

# !pip -q install langchain huggingface_hub openai google-search-results tiktoken chromadb lark

# !pip -q install sentence_transformers
# !pip -q install -U FlagEmbedding

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

# !pip show langchain-google-genai

# !mkdir -p Data
# !unzip -q /content/langchain_blog_posts.zip -d Data

import os
import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

from langchain.vectorstores import FAISS

from langchain.schema import Document
from langchain.vectorstores import Chroma

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.storage import InMemoryByteStore
from langchain.document_loaders import TextLoader

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI

embeddings = GoogleGenerativeAIEmbeddings(model = "models/embedding-001")

loaders = [
    TextLoader('/content/Data/blog.langchain.dev_announcing-langsmith_.txt'),
    TextLoader('/content/Data/blog.langchain.dev_benchmarking-question-answering-over-csv-data_.txt'),
]
docs = []
for l in loaders:
    docs.extend(l.load())

print(len(docs))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

texts = text_splitter.split_documents(docs)

# Helper function for printing docs

def pretty_print_docs(docs):
    print(f"\n{'-' * 100}\n".join([f"Document {i+1}:\n\n" + d.page_content for i, d in enumerate(docs)]))

# !pip install -q faiss-cpu

retriever = FAISS.from_documents(
    texts,
    embeddings,
).as_retriever()

docs = retriever.get_relevant_documents("What is LangSmith?")

print(pretty_print_docs(docs))

# # **LLMChainExtractor + Contextual compression**

from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

llm = ChatGoogleGenerativeAI(
    model="gemini-pro",
    temperature=0.8,
    convert_system_message_to_human=True
)

compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever
)

print(compressor.llm_chain.prompt)

compressed_docs = compression_retriever.get_relevant_documents("What is Langsmith?")

print(pretty_print_docs(compressed_docs))

# # **LLMChainFilter**

print("""Uses an LLM chain to select out the queries to show the final LLM - This could be shown to a model fine tuned to do this

"YES" we show it or "NO" we don't show it""")

from langchain.retrievers.document_compressors import LLMChainFilter

filter_ = LLMChainFilter.from_llm(llm)

print(filter_.llm_chain.prompt)

compression_retriever = ContextualCompressionRetriever(base_compressor=filter_, base_retriever=retriever)

compressed_docs = compression_retriever.get_relevant_documents("What is LangSmith")
print(pretty_print_docs(compressed_docs))

# # **EmbeddingsFilter**

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI

embeddings = GoogleGenerativeAIEmbeddings(model = "models/embedding-001")

from langchain.retrievers.document_compressors import EmbeddingsFilter

embeddings_filter = EmbeddingsFilter(embeddings=embeddings, similarity_threshold=0.16)
compression_retriever = ContextualCompressionRetriever(base_compressor=embeddings_filter, base_retriever=retriever)

compressed_docs = compression_retriever.get_relevant_documents("What is LangSmith")
print(pretty_print_docs(compressed_docs))

# # **Pipelines**

from langchain.document_transformers import EmbeddingsRedundantFilter
from langchain.retrievers.document_compressors import DocumentCompressorPipeline
from langchain.text_splitter import CharacterTextSplitter

splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=20, separator=". ")

redundant_filter = EmbeddingsRedundantFilter(embeddings=embeddings)
relevant_filter = EmbeddingsFilter(embeddings=embeddings, similarity_threshold=0.16)


pipeline_compressor = DocumentCompressorPipeline(
    transformers=[splitter, redundant_filter, relevant_filter]
)

compression_retriever = ContextualCompressionRetriever(base_compressor=pipeline_compressor,
                                                       base_retriever=retriever)

compressed_docs = compression_retriever.get_relevant_documents("What is LangSmith")
print(pretty_print_docs(compressed_docs))

pipeline_compressor = DocumentCompressorPipeline(
    transformers=[splitter, compressor, redundant_filter, relevant_filter]
)

compression_retriever = ContextualCompressionRetriever(base_compressor=pipeline_compressor,
                                                       base_retriever=retriever)

compressed_docs = compression_retriever.get_relevant_documents("What is LangSmith")
print(pretty_print_docs(compressed_docs))

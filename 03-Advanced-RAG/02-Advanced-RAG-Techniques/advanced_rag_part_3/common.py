"""Shared setup for the hybrid search examples.

Loads API keys, creates the Gemini embeddings and the cricket documents, and
builds the two retrievers that the ensemble combines. Not meant to be run on its
own: run the numbered files instead.
"""

# !pip install -q langchain_experimental langchain_core google-generativeai==0.3.1 google-ai-generativelanguage==0.4.0 langchain-google-genai
# !pip install -q "langchain[docarray]"

# !pip -q install langchain huggingface_hub openai google-search-results tiktoken chromadb rank_bm25 faiss-cpu

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

# !pip show langchain-google-genai

# !pip show langchain

import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain.schema import Document

from langchain.vectorstores import Chroma
from langchain.vectorstores import FAISS

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model = "models/gemini-embedding-001")

cricket_doc_list = [
    "I enjoy playing cricket",
    "Cricket is a popular sport",
    "I watch cricket matches on television",
    "My favorite cricketer is Sachin Tendulkar",
    "Cricket requires skill and strategy",
    "Cricket matches bring people together",
    "Watching live cricket at the stadium is an amazing experience",
    "I play cricket with my friends on weekends"
]


def build_bm25_retriever():
    """BM25 Retriever - Sparse retriever (keyword matching, no API call)."""
    bm25_retriever = BM25Retriever.from_texts(cricket_doc_list)
    bm25_retriever.k=2
    return bm25_retriever


def build_faiss_retriever():
    """Embeddings - Dense retriever over a FAISS index (embeds the documents with Gemini)."""
    faiss_vectorstore = FAISS.from_texts(cricket_doc_list,embeddings)
    faiss_retriever = faiss_vectorstore.as_retriever(search_kwargs={"k": 2})
    return faiss_retriever

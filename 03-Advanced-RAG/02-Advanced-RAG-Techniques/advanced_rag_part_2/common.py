"""Shared setup for the parent document retriever examples.

Loads API keys, creates the Gemini embeddings and loads the LangChain blog posts.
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

import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

# !pip install -q PyPDF2

from langchain.document_loaders import TextLoader

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings

from PyPDF2 import PdfReader

embeddings = GoogleGenerativeAIEmbeddings(model = "models/gemini-embedding-001")

# !mkdir -p DataInfo
# !unzip -q /content/langchain_blog_posts.zip -d DataInfo


def load_docs():
    loaders = [
        TextLoader('/content/DataInfo/blog.langchain.dev_announcing-langsmith_.txt'),
        TextLoader('/content/DataInfo/blog.langchain.dev_announcing-langsmith_?ref=commandbar.ghost.io.txt'),
        TextLoader('/content/DataInfo/blog.langchain.dev_benchmarking-question-answering-over-csv-data_.txt')
    ]
    docs = []
    for l in loaders:
        docs.extend(l.load())
    return docs

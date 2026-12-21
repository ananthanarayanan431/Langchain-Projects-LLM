"""Shared setup for the HyDE (Hypothetical Document Embeddings) examples.

Loads API keys and creates the OpenAI chat model and base embeddings.
"""

# !pip -q install langchain huggingface_hub openai google-search-results tiktoken chromadb lark

# !pip -q install sentence_transformers
# !pip -q install -U FlagEmbedding

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

from langchain_openai import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings

# The completion model behind OpenAI() is shut down, so this uses a current chat model.
llm = ChatOpenAI(model="gpt-6-luna")

base_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

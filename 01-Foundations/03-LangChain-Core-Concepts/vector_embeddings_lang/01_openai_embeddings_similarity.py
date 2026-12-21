"""OpenAI embeddings and cosine similarity

OpenAI embeddings and cosine similarity: find the document closest to a query.
Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_openai_embeddings_similarity.py
"""

# !pip install langchain==0.0.208 deeplake openai==0.27.8 tiktoken scikit-learn

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

import openai
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain.embeddings import OpenAIEmbeddings

documents = [
    "The cat is on the mat.",
    "There is a cat on the mat.",
    "The dog is in the yard.",
    "There is a dog in the yard.",
]

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

document_embeddings = embeddings.embed_documents(documents)

query = "A cat is sitting on a mat."
query_embedding = embeddings.embed_query(query)

similarity_scores = cosine_similarity([query_embedding], document_embeddings)[0]
print(similarity_scores)

most_similar_index = np.argmax(similarity_scores)
most_similar_document = documents[most_similar_index]

print(most_similar_index)

print(most_similar_document)

print(f"Most similar document to the query '{query}':")
print(most_similar_document)

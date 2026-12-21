"""Cohere multilingual embeddings

Cohere multilingual embeddings: the same greeting in nine languages.
Run it from this folder (after `uv sync` at the repo root):
    uv run python 03_cohere_multilingual_embeddings.py
"""

import llm_config  # loads API keys from the repo-root .env into os.environ

# !pip install cohere

import cohere
from langchain.embeddings import CohereEmbeddings

cohere = CohereEmbeddings(
	model="embed-multilingual-v3.0",  # reads COHERE_API_KEY from the environment
)

texts = [
    "Hello from Cohere!",
    "مرحبًا من كوهير!",
    "Hallo von Cohere!",
    "Bonjour de Cohere!",
    "¡Hola desde Cohere!",
    "Olá do Cohere!",
    "Ciao da Cohere!",
    "您好，来自 Cohere！",
    "कोहेरे से नमस्ते!"
]

document_embeddings = cohere.embed_documents(texts)

for text, embedding in zip(texts, document_embeddings):
    print(f"Text: {text}")
    print(f"Embedding: {embedding[:5]}")

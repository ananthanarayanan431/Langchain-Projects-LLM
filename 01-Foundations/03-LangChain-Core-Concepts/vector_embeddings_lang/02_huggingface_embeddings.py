"""Hugging Face embeddings

Hugging Face embeddings: embed documents locally with sentence-transformers (no API key).
Run it from this folder (after `uv sync --extra huggingface` at the repo root):
    uv run python 02_huggingface_embeddings.py
"""

# !pip install -q sentence_transformers===2.2.2

from langchain.llms import HuggingFacePipeline
from langchain.embeddings import HuggingFaceEmbeddings

model_name = "sentence-transformers/all-mpnet-base-v2"
model_kwargs = {'device': 'cpu'}
hf = HuggingFaceEmbeddings(model_name=model_name,
                           model_kwargs=model_kwargs)

documents = ["Document 1", "Document 2", "Document 3"]
doc_embeddings = hf.embed_documents(documents)

print(len(doc_embeddings))

"""LLamaIndex_+_Openai

Converted from the Jupyter notebook LLamaIndex_+_Openai.ipynb.
Run it from this folder (after `uv sync --extra llamaindex` at the repo root):
    uv run python "LLamaIndex_+_Openai.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !pip install -q llama-index

# !pip install -q PyPdf
# !pip install -q pdfreader

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# LlamaIndex's defaults are retired OpenAI models, so name current ones explicitly
Settings.llm = OpenAI(model="gpt-6-luna")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

documents = SimpleDirectoryReader("/content/Data").load_data()

print(documents)

index = VectorStoreIndex.from_documents(documents,show_progress=True)

print(index)

query_engine = index.as_query_engine()

print(query_engine)

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import SimilarityPostprocessor

retriever = VectorIndexRetriever(
    index=index,
    similarity_top=4,
)

postprocessor=SimilarityPostprocessor(similarity_cutoff=0.80)

query_engine = RetrieverQueryEngine(retriever=retriever,
                                    node_postprocessors=[postprocessor])

response = query_engine.query("What is attention is all you need?")

from llama_index.core.response.pprint_utils import pprint_response

print(pprint_response(response,show_source=True))

import os

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
)

dir = "/content/storage1"

if not os.path.exists(dir):
  documents = SimpleDirectoryReader("/content/Data").load_data()
  index = VectorStoreIndex.from_documents(documents)
  index.storage_context.persist(persist_dir=dir)

else:
  storage_context = StorageContext.from_defaults(persist_dir=dir)
  index = load_index_from_storage(storage_context)

query_engine = index.as_query_engine()
response = query_engine.query("What are Transformer?")

print(response)

print(pprint_response(response))

"""LLamaIndex_+_Openai

Converted from the Jupyter notebook LLamaIndex_+_Openai.ipynb.
Run it with: uv run python "LLamaIndex_+_Openai.py"
"""

# !pip install -q llama-index

# !pip install -q PyPdf
# !pip install -q pdfreader

import os

os.environ['OPENAI_API_KEY']=""

from llama_index import VectorStoreIndex, SimpleDirectoryReader

documents = SimpleDirectoryReader("/content/Data").load_data()

documents

index = VectorStoreIndex.from_documents(documents,show_progress=True)

index

query_engine = index.as_query_engine()

query_engine

from llama_index.retrievers import VectorIndexRetriever
from llama_index.query_engine import RetrieverQueryEngine
from llama_index.indices.postprocessor import SimilarityPostprocessor

retriever = VectorIndexRetriever(
    index=index,
    similarity_top=4,
)

postprocessor=SimilarityPostprocessor(similarity_cutoff=0.80)

query_engine = RetrieverQueryEngine(retriever=retriever,
                                    node_postprocessors=[postprocessor])

response = query_engine.query("What is attention is all you need?")

from llama_index.response.pprint_utils import pprint_response

pprint_response(response,show_source=True)

import os

from llama_index import (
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

pprint_response(response)

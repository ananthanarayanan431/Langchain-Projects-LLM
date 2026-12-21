
# Updated for LlamaIndex >= 0.10 (`llama_index.core`). Google's PaLM API was
# retired, so this now uses Gemini for both the LLM and the embeddings.
# Install with: uv sync --extra llamaindex
from llama_index.core import SimpleDirectoryReader
from llama_index.core import VectorStoreIndex
from llama_index.core import Settings
from llama_index.core import StorageContext,load_index_from_storage
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
import os

from constant import GOOGLE_API_KEY

os.environ['GOOGLE_API_KEY'] = GOOGLE_API_KEY
from IPython.display import Markdown, display

documents = SimpleDirectoryReader("../pdfs").load_data()
# print(documents)

Settings.llm = GoogleGenAI(model="gemini-3.8-flash")
Settings.embed_model = GoogleGenAIEmbedding(model_name="gemini-embedding-001")
Settings.chunk_size = 1000
Settings.chunk_overlap = 200

index = VectorStoreIndex.from_documents(documents)

index.storage_context.persist()

query_engine = index.as_query_engine()
response = query_engine.query("Data Science?")

print(response)

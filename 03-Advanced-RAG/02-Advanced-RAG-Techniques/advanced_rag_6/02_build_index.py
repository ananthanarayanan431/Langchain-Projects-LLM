"""RAG Fusion, part 2: split the English files and save a FAISS index to ./index.

Run it from this folder (after `uv sync` at the repo root), after part 1:
    uv run python 02_build_index.py

Paths under /content/ are where Colab keeps uploaded files.
Part 1 downloads into ./singapore_text, so change the loader path below to
'singapore_text/Textfiles3/English/' when running locally.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.vectorstores.faiss import FAISS

from common import embeddings

from langchain.document_loaders import DirectoryLoader
from langchain.document_loaders import TextLoader

# !pip install -q unstructured

# %%time
loader = DirectoryLoader('/content/singapore_text/Textfiles3/English/', glob="*.txt", show_progress=False)
docs = loader.load()

print(len(docs))

print(docs[0])

raw_text = ""

for i,doc in enumerate(docs):
  text = doc.page_content
  if text:
    raw_text += text

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100,
    length_function = len,
    is_separator_regex = False
)

texts = text_splitter.split_text(raw_text)

print(len(texts))

print(texts[1])

# !pip install -q hnswlib==0.7.0 chroma-hnswlib==0.7.1 chromadb==0.4.3

# !pip uninstall -q hnswlib

# !pip install -q faiss-gpu faiss-cpu

# %%time
vectorstore = FAISS.from_texts(texts,embeddings)

print(vectorstore.save_local("index"))

# allow_dangerous_deserialization: the index is a pickle you just created yourself
vectorstore = FAISS.load_local("index",embeddings, allow_dangerous_deserialization=True)

query = "Tell me about Universal Studios Singapore?"

print(vectorstore.similarity_search(query, k=5))

retriever = vectorstore.as_retriever(k=5) # can add mmr fetch_k=20, search_type="mmr"

print(retriever.get_relevant_documents(query)[1])

"""Parent Document Retriever, part 1: retrieve full documents instead of chunks.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_full_documents.py
"""

# **Parent Document Retriever**
#
# 1. You return a Full document for small chunks if the size of original document is lesser to look up for
# 2. You also return a bigger chunk for smaller chunks to look up for

from langchain.vectorstores import Chroma
from langchain.retrievers import ParentDocumentRetriever

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.storage import InMemoryStore

from common import embeddings, load_docs

docs = load_docs()

print(len(docs))

print(docs[0])

# # **Retrieving Full Docments rathere than Chunks**

# Here, We will the return Original documents aren't too big in length

child_spitter = RecursiveCharacterTextSplitter(chunk_size=400)

vectorstore = Chroma(
    collection_name="Full_Documents",
    embedding_function=embeddings
)

store = InMemoryStore()

full_doc_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_spitter,
)

print(full_doc_retriever.add_documents(docs, ids=None))

print(list(store.yield_keys()))

sub_docs = vectorstore.similarity_search("what is langsmith", k=2)

print(len(sub_docs))

print(sub_docs[0].page_content)

retrieved_docs = full_doc_retriever.get_relevant_documents("what is langsmith")

print(len(retrieved_docs[0].page_content))

print(retrieved_docs[0].page_content)

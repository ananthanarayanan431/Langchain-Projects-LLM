"""Parent Document Retriever, part 2: retrieve larger parent chunks, then answer with Gemini.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_larger_chunks.py
"""

from langchain.schema import Document
from langchain.vectorstores import Chroma
from langchain.retrievers import ParentDocumentRetriever

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.storage import InMemoryStore

from common import embeddings, load_docs

docs = load_docs()

# # **Retrieving Larger Chunks**

parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
)

vectorstore = Chroma(
    collection_name="split_parents",
    embedding_function=embeddings
)

store = InMemoryStore()

big_chunks_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

print(big_chunks_retriever.add_documents(docs))

print(len(list(store.yield_keys())))

sub_docs = vectorstore.similarity_search("what is langsmith")

print(len(sub_docs))

print(sub_docs[0].page_content)

retrieved_docs = big_chunks_retriever.get_relevant_documents("what is langsmith")

print(len(retrieved_docs))

print(len(retrieved_docs[0].page_content))

print(retrieved_docs[0].page_content)

print(retrieved_docs[2].page_content)

from langchain.chains import RetrievalQA
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
# PaLM is shut down; GooglePalm was imported here but never used, so the import is left as a comment.
# from langchain.llms import GooglePalm

qa = RetrievalQA.from_chain_type(
    llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash",temperature=0.8,convert_system_message_to_human=True),
    chain_type="stuff",
    retriever=big_chunks_retriever
)

query = "What is Langsmith?"

print(qa.run(query))

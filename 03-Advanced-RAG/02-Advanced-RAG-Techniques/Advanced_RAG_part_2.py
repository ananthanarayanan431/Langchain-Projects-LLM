"""Advanced_RAG_part_2

Converted from the Jupyter notebook Advanced_RAG_part_2.ipynb.
Run it from this folder (after `uv sync` at the repo root):
    uv run python "Advanced_RAG_part_2.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !pip install -q langchain_experimental langchain_core google-generativeai==0.3.1 google-ai-generativelanguage==0.4.0 langchain-google-genai
# !pip install -q "langchain[docarray]"

# !pip -q install langchain huggingface_hub openai google-search-results tiktoken chromadb lark

# !pip -q install sentence_transformers
# !pip -q install -U FlagEmbedding

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

# !pip show langchain-google-genai

import os
import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

# **Parent Document Retriever**
#
# 1. You return a Full document for small chunks if the size of original document is lesser to look up for
# 2. You also return a bigger chunk for smaller chunks to look up for

# !pip install -q PyPDF2

from langchain.schema import Document
from langchain.vectorstores import Chroma
from langchain.retrievers import ParentDocumentRetriever

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.storage import InMemoryStore
from langchain.document_loaders import TextLoader

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI

from PyPDF2 import PdfReader

embeddings = GoogleGenerativeAIEmbeddings(model = "models/embedding-001")

# !mkdir -p DataInfo
# !unzip -q /content/langchain_blog_posts.zip -d DataInfo

loaders = [
    TextLoader('/content/DataInfo/blog.langchain.dev_announcing-langsmith_.txt'),
    TextLoader('/content/DataInfo/blog.langchain.dev_announcing-langsmith_?ref=commandbar.ghost.io.txt'),
    TextLoader('/content/DataInfo/blog.langchain.dev_benchmarking-question-answering-over-csv-data_.txt')
]
docs = []
for l in loaders:
    docs.extend(l.load())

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
from langchain.llms import GooglePalm

qa = RetrievalQA.from_chain_type(
    llm = ChatGoogleGenerativeAI(model="gemini-pro",temperature=0.8,convert_system_message_to_human=True),
    chain_type="stuff",
    retriever=big_chunks_retriever
)

query = "What is Langsmith?"

print(qa.run(query))

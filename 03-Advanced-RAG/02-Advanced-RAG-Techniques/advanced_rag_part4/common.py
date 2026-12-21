"""Shared setup for the contextual compression examples.

Loads API keys, the Gemini embeddings and chat model, the LangChain blog posts,
and builds the FAISS base retriever every part compresses.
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

# !mkdir -p Data
# !unzip -q /content/langchain_blog_posts.zip -d Data

import google.generativeai as genai

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

from langchain.vectorstores import FAISS

from langchain.schema import Document
from langchain.vectorstores import Chroma

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.storage import InMemoryByteStore
from langchain.document_loaders import TextLoader

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI

embeddings = GoogleGenerativeAIEmbeddings(model = "models/gemini-embedding-001")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.8,
    convert_system_message_to_human=True
)


def load_texts():
    loaders = [
        TextLoader('/content/Data/blog.langchain.dev_announcing-langsmith_.txt'),
        TextLoader('/content/Data/blog.langchain.dev_benchmarking-question-answering-over-csv-data_.txt'),
    ]
    docs = []
    for l in loaders:
        docs.extend(l.load())

    print(len(docs))

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    texts = text_splitter.split_documents(docs)
    return texts

# Helper function for printing docs

def pretty_print_docs(docs):
    print(f"\n{'-' * 100}\n".join([f"Document {i+1}:\n\n" + d.page_content for i, d in enumerate(docs)]))

# !pip install -q faiss-cpu


def build_retriever():
    texts = load_texts()
    retriever = FAISS.from_documents(
        texts,
        embeddings,
    ).as_retriever()
    return retriever

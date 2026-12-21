"""RAG / data augmentation

RAG / data augmentation: answer a question from a downloaded text with a Chroma vector store and cited sources.
Run it from this folder (after `uv sync` at the repo root):
    uv run python 04_rag_data_augmentation.py
"""

import llm_config  # loads API keys from the repo-root .env into os.environ

# RAG / Data Augmentation

from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.embeddings.cohere import CohereEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores.elastic_vector_search import ElasticVectorSearch

from langchain.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document

from langchain.chains.qa_with_sources import load_qa_with_sources_chain
from langchain_openai import ChatOpenAI

import urllib
f = urllib.request.urlopen("https://raw.githubusercontent.com/comet-ml/comet-llmops/main/data/kar-gpt.txt")
text_data = f.read().decode("utf-8")

text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0, separator=" ")
texts = text_splitter.split_text(text_data)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

docsearch = Chroma.from_texts(texts, embeddings, metadatas=[{"source": str(i)} for i in range(len(texts))])

query = "What is the course about?"
docs = docsearch.similarity_search(query)

chain = load_qa_with_sources_chain(ChatOpenAI(model="gpt-6-luna", temperature=0, reasoning_effort="none"), chain_type="stuff")
print(chain({"input_documents": docs, "question": query}, return_only_outputs=True))

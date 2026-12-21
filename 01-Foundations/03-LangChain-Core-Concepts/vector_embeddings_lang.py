"""vector_embeddings_lang

Converted from the Jupyter notebook vector_embeddings_lang.ipynb.
Run it from this folder (after `uv sync --extra deeplake` at the repo root):
    uv run python "vector_embeddings_lang.py"
"""

# !pip install langchain==0.0.208 deeplake openai==0.27.8 tiktoken scikit-learn

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

import openai
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain.embeddings import OpenAIEmbeddings

documents = [
    "The cat is on the mat.",
    "There is a cat on the mat.",
    "The dog is in the yard.",
    "There is a dog in the yard.",
]

embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

document_embeddings = embeddings.embed_documents(documents)

query = "A cat is sitting on a mat."
query_embedding = embeddings.embed_query(query)

similarity_scores = cosine_similarity([query_embedding], document_embeddings)[0]
print(similarity_scores)

most_similar_index = np.argmax(similarity_scores)
most_similar_document = documents[most_similar_index]

print(most_similar_index)

print(most_similar_document)

print(f"Most similar document to the query '{query}':")
print(most_similar_document)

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

# !pip install cohere

import cohere
from langchain.embeddings import CohereEmbeddings

cohere = CohereEmbeddings(
	model="embed-multilingual-v2.0",  # reads COHERE_API_KEY from the environment
)

texts = [
    "Hello from Cohere!",
    "مرحبًا من كوهير!",
    "Hallo von Cohere!",
    "Bonjour de Cohere!",
    "¡Hola desde Cohere!",
    "Olá do Cohere!",
    "Ciao da Cohere!",
    "您好，来自 Cohere！",
    "कोहेरे से नमस्ते!"
]

document_embeddings = cohere.embed_documents(texts)

for text, embedding in zip(texts, document_embeddings):
    print(f"Text: {text}")
    print(f"Embedding: {embedding[:5]}")

# !pip install deeplake

import os


from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import DeepLake
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

texts = [
    "Napoleon Bonaparte was born in 15 August 1769",
    "Louis XIV was born in 5 September 1638",
    "Lady Gaga was born in 28 March 1986",
    "Michael Jeffrey Jordan was born in 17 February 1963"
]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
docs = text_splitter.create_documents(texts)

embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")

my_activeloop_org_id = ""
my_activeloop_dataset_name = "langchain_course_embeddings"
dataset_path = f"hub://{my_activeloop_org_id}/{my_activeloop_dataset_name}"
db = DeepLake(dataset_path=dataset_path, embedding_function=embeddings)


print(db.add_documents(docs))

retriever = db.as_retriever()

model = ChatOpenAI(model='gpt-3.5-turbo')

qa_chain = RetrievalQA.from_llm(model, retriever=retriever)

print(qa_chain.run("When was Michael Jordan born?"))

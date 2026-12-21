"""Part 3: store texts in a Deep Lake vector store, answer with RetrievalQA,
give that QA chain to an agent as a tool, then add more documents and ask again.

Needs ACTIVELOOP_TOKEN in .env and your Activeloop org id below.
Run it from this folder (after `uv sync --extra deeplake` at the repo root):
    uv run python 03_deeplake_retrieval_agent.py
"""

from common import CHAT_MODEL, EMBEDDING_MODEL

from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import DeepLake
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

llm = ChatOpenAI(model=CHAT_MODEL, temperature=0, reasoning_effort="none")

embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

texts = [
    "Napoleon Bonaparte was born in 15 August 1769",
    "Louis XIV was born in 5 September 1638"
]

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0
)

docs = text_splitter.create_documents(texts)

org_id = "..."
datasetname="..."

dataset_path = f"hub://{org_id}/{datasetname}"

db = DeepLake(
    dataset_path=dataset_path,
    embedding_function=embeddings
)

print(db.add_documents(docs))

retrieval_qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=db.as_retriever()
)

from langchain.agents import initialize_agent,Tool
from langchain.agents import AgentType

tools = [
    Tool(
        name="Retrieval QA System",
        func=retrieval_qa.run,
        description="Useful for answering questions."
    ),
]

agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

response = agent.run("When was Napoleone born?")
print(response)

db = DeepLake(
    dataset_path=dataset_path,
    embedding_function=embeddings
)

texts = [
    "Lady Gaga was born in 28 March 1986",
    "Michael Jeffrey Jordan was born in 17 February 1963"
]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
docs = text_splitter.create_documents(texts)

print(db.add_documents(docs))

llm = ChatOpenAI(model=CHAT_MODEL, temperature=0, reasoning_effort="none")

retrieval_qa = RetrievalQA.from_chain_type(
	llm=llm,
  chain_type="stuff",
  retriever=db.as_retriever()
)

tools = [
    Tool(
        name="Retrieval QA System",
        func=retrieval_qa.run,
        description="Useful for answering questions."
    ),
]

agent = initialize_agent(
	tools,
	llm,
	agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
	verbose=True
)

response = agent.run("When was Michael Jordan born?")
print(response)

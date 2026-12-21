"""Part 2: ask questions about the video. The transcript goes into Chroma and an
LCEL chain answers from the retrieved chunks. Type quit to stop.

Run it from this folder (after `uv sync --extra whisper` at the repo root):
    uv run python 02_ask_questions.py
"""

from common import llm, load_transcript_docs

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema.runnable import RunnablePassthrough

docs = load_transcript_docs()

# # **Ask Any Question**

# !pip install -q chromadb

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings(model="text-embedding-3-small")
)

retriever = vectorstore.as_retriever()

template = """
Answer the question based only on the following context:
{context}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = (
    {'context':retriever, "question":RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

while True:
    user_input = input("User: ")
    if user_input.lower() in ["quit", "exit", "q"]:
        break
    else:
        print("Bot:", chain.invoke(user_input))

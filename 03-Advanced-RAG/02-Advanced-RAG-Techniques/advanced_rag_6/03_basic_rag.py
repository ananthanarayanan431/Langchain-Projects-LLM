"""RAG Fusion, part 3: a plain RAG chain over the saved index (the baseline).

Run it from this folder (after `uv sync` at the repo root), after part 2:
    uv run python 03_basic_rag.py
"""

from operator import itemgetter

from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnableLambda, RunnablePassthrough

from common import load_retriever, model, wrap_text

retriever = load_retriever()

template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

text_reply = chain.invoke("Tell me about Universal Studio Singapore")

print(wrap_text(text_reply))

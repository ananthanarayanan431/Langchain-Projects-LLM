"""Part 4: a mini RAG: embed a few sentences, retrieve the relevant ones and answer from them.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 04_mini_rag.py
"""

from langchain.prompts import ChatPromptTemplate

from common import CHAT_MODEL, EMBEDDING_MODEL, output_parsers

# # More Complicated Chain - Mini RAG

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import DocArrayInMemorySearch

model = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    temperature=0.7
)

embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

vectorstore = DocArrayInMemorySearch.from_texts(
    ["Gemini Pro is a Large Language Model was made by GoogleDeepMind",
     "Gemini can be either a star sign or a name of a series of language models",
     "A Language model is trained by predicting the next token",
     "LLMs can easily do a variety of NLP tasks as well as text generation"],

    embedding=embeddings
)

retriever = vectorstore.as_retriever()

print(retriever.get_relevant_documents("what is Gemini?"))

print(retriever.get_relevant_documents("what is gemini pro?"))

template = """Answer the question a a full sentence, based only on the following context:
{context}

Return you answer in three back ticks

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

from langchain.schema.runnable import RunnableMap

print(retriever.get_relevant_documents("Who made Gemini pro?"))

chain = RunnableMap({
    "context":lambda x: retriever.get_relevant_documents(x['question']),
    "question":lambda x: x['question']
}) | prompt | model | output_parsers

print(chain.invoke({'question':'Who created Gemini pro?'}))

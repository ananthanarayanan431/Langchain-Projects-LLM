"""Part 3: a prompt | model | parser chain (LCEL).

Run it from this folder (after `uv sync` at the repo root):
    uv run python 03_multi_chain.py
"""

from common import CHAT_MODEL, output_parsers

# # Basic Multi Chain

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser

model = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    temperature=0.7
)

prompt = ChatPromptTemplate.from_template(
    "Tell me a short facts about {topic} return in proper points"
)

chain = prompt | model | output_parsers

print(chain.invoke({"topic":"Large Language Model"}))

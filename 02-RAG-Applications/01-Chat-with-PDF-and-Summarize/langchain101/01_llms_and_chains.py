"""Part 1: call an LLM directly, then wrap a prompt template in an LLMChain.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_llms_and_chains.py
"""

from common import CHAT_MODEL

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.9, reasoning_effort="none")

text = "Suggest a personalized workout routine for someone looking to improve cardiovascular endurance and prefers outdoor activities."
print(llm.invoke(text).content)

from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain

llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.9, reasoning_effort="none")

prompt = PromptTemplate(
    input_variables=["product"],
    template="What is a good name for a company that makes {product}?",
)

chain = LLMChain(
    llm=llm,
    prompt=prompt
)

print(chain.run("eco-friendly water bottles"))

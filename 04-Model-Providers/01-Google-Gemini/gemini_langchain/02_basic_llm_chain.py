"""Part 2: Gemini as a LangChain chat model: invoke and stream.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_basic_llm_chain.py
"""

from common import CHAT_MODEL

# ## Google's Gemini with Langchain

print("Basic LLM Chain")

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    temperature=0.7
)

result = llm.invoke("What is extact location of Titanic ship?")

print(result.content)

for chunk in llm.stream("Write a famous titanic movie song."):
  print(chunk.content)
  print("---"*100)

"""Part 2: a ConversationChain that remembers earlier turns with ConversationBufferMemory.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_conversation_memory.py
"""

from common import CHAT_MODEL

from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory

llm = ChatOpenAI(
    model=CHAT_MODEL,
    temperature=0,
    reasoning_effort="none",
)

conversation= ConversationChain(
    llm=llm,
    verbose=True,
    memory=ConversationBufferMemory()
)

conversation.predict(input="Tell me about yourself")

conversation.predict(input="What can you do?")
conversation.predict(input="How can you help me with data analysis?")

print(conversation)

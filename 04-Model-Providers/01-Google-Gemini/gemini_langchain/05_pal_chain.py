"""Part 5: a PAL chain: the model writes Python to solve word problems, then the code is run.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 05_pal_chain.py
"""

from langchain_google_genai import ChatGoogleGenerativeAI

from common import CHAT_MODEL

# # PAL Chain

from langchain_experimental.pal_chain import PALChain
from langchain.chains.llm import LLMChain

model = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    temperature=0
)

pal_chain = PALChain.from_math_prompt(model,verbose=True)

question="There are 18 pencils in a box. If you give away 7 pencils, how many pencils are left?"

print(pal_chain.invoke(question))

question = "If you wake up at 7:00 a.m. and it takes you 1 hour and 30 minutes to get ready \
 and walk to school, at what time will you get to school?"

print(pal_chain.invoke(question))

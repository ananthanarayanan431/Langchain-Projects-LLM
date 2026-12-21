"""Part 4: a ReAct agent that answers current-events questions with a web search tool.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 04_web_search_agent.py
"""

from common import CHAT_MODEL

from langchain_openai import ChatOpenAI

from langchain.agents import AgentType
from langchain.agents import load_tools
from langchain.agents import initialize_agent

from langchain.agents import Tool
from langchain.utilities import GoogleSearchAPIWrapper

llm = ChatOpenAI(model=CHAT_MODEL, temperature=0, reasoning_effort="none")

# !pip install -U duckduckgo-search

from langchain.tools import DuckDuckGoSearchRun

search = DuckDuckGoSearchRun()

tools = [
    Tool(
        name = "google-search",
        func = search.run,
        description = "useful for when you need to search google to answer questions about current events"
    )
]

agent = initialize_agent(tools,
                         llm,
                         agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                         verbose=True,
                         max_iterations=6)

response = agent("What's the latest news about the Mars rover?")
print(response['output'])

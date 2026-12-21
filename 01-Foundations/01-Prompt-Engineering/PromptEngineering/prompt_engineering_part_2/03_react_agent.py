"""ReAct

ReAct: an agent that reasons and acts with a web-search tool (SerpAPI) and a calculator.
Run it from this folder (after `uv sync` at the repo root):
    uv run python 03_react_agent.py
"""

import llm_config  # loads API keys from the repo-root .env into os.environ

# ReAct

from langchain.agents import load_tools
from langchain.agents import AgentType
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent

llm = ChatOpenAI(model="gpt-6-luna", temperature=0, reasoning_effort="none")

# tools
tools = load_tools(["serpapi", "llm-math"], llm=llm)
agent = initialize_agent(tools, llm , agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True)

print(agent.run("Which team won the 2023 cricket world cup finals?"))

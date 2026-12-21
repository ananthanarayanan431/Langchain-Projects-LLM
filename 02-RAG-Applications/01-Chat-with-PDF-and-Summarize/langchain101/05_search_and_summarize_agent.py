"""Part 5: an agent with two tools, web search plus a summarizer chain, that searches and then summarizes.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 05_search_and_summarize_agent.py
"""

from common import CHAT_MODEL

from langchain_openai import ChatOpenAI
from langchain.llms import OpenAIChat
from langchain.agents import Tool
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.agents import initialize_agent, AgentType

from langchain.tools import DuckDuckGoSearchRun

llm = ChatOpenAI(model=CHAT_MODEL, temperature=0, reasoning_effort="none")

prompt = PromptTemplate(
    input_variables=["query"],
    template="Write a summary of the following text: {query}"
)

summarize_chain = LLMChain(llm=llm, prompt=prompt)

search = DuckDuckGoSearchRun()

tools = [
    Tool(
        name="Search",
        func=search.run,
        description="useful for finding information about recent events"
    ),

    Tool(
        name="Summarizer",
        func=summarize_chain.run,
        description='useful for summarizing texts'
    )
]

agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

response = agent("What's the latest news about the Mars rover? Then please summarize the results.")
print(response['output'])

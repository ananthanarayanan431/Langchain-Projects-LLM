"""MOA

Converted from the Jupyter notebook MOA.ipynb.
Run it from this folder (after `uv sync --extra agents` at the repo root):
    uv run python "MOA.py"
"""

# pip install -q llama-index-packs-mixture-of-agents

# !pip install -q llama-index llama-index-llms-openai

# !pip install -q llama-index-llms-mistralai

from llama_index.packs.mixture_of_agents import MixtureOfAgentsPack

import nest_asyncio

nest_asyncio.apply()

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

# !pip install -q llama-index-llms-groq

# !pip install -q llama-index-llms-anthropic

from llama_index.llms.openai import OpenAI
from llama_index.llms.anthropic import Anthropic
from llama_index.llms.groq import Groq

mixture_of_agents_pack = MixtureOfAgentsPack(
    llm=OpenAI(model="gpt-6-luna", temperature=0.7),
    reference_llms=[
      Anthropic(model="claude-sonnet-5-5"),
      Groq(model="openai/gpt-oss-120b",temperature=0.7),
    ],
    num_layers=3,
    temperature=0.7,
)

response = mixture_of_agents_pack.run("How to Improve a Problem Solving skills?")
print(response)

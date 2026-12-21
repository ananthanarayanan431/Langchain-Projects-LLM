"""MOA

Converted from the Jupyter notebook MOA.ipynb.
Run it with: uv run python "MOA.py"
"""

# pip install -q llama-index-packs-mixture-of-agents

# !pip install -q llama-index llama-index-llms-openai

# !pip install -q llama-index-llms-mistralai

from llama_index.packs.mixture_of_agents import MixtureOfAgentsPack

import nest_asyncio

nest_asyncio.apply()

from google.colab import userdata
import os

os.environ['OPENAI_API_KEY'] = userdata.get('OPENAI_API_KEY')
os.environ['ANTHROPIC_API_KEY'] = userdata.get('ANTHROPIC_API_KEY')
os.environ['GROQ_API_KEY']=userdata.get('GROQ_API_KEY')

# !pip install -q llama-index-llms-groq

# !pip install -q llama-index-llms-anthropic

from llama_index.llms.openai import OpenAI
from llama_index.llms.anthropic import Anthropic
from llama_index.llms.groq import Groq

mixture_of_agents_pack = MixtureOfAgentsPack(
    llm=OpenAI(temperature=0.7),
    reference_llms=[
      Anthropic(model="claude-3-opus-20240229"),
      Groq(model="llama3-70b-8192",temperature=0.7),
    ],
    num_layers=3,
    temperature=0.7,
)

response = mixture_of_agents_pack.run("How to Improve a Problem Solving skills?")
print(response)

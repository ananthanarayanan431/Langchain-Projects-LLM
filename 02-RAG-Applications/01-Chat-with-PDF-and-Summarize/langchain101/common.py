"""Shared setup for the Langchain101 parts.

Loads the API keys and holds the model names every part uses.
"""

# [image: real.png]

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

# !pip install langchain==0.0.208 deeplake openai==0.27.8 tiktoken

# text-davinci-003 (a completion model) was shut down. gpt-6-luna is a chat model;
# it accepts a temperature only together with reasoning_effort="none".
CHAT_MODEL = "gpt-6-luna"
EMBEDDING_MODEL = "text-embedding-3-small"  # replaces text-embedding-ada-002

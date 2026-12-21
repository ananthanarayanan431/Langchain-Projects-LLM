"""Shared setup for the prompt engineering (part 2) examples

Creates the OpenAI client and get_completion(), used by parts 01 and 02.
Not meant to be run on its own: run the numbered files instead.
"""

# !pip install -q openai langchain google-search-results chromadb tiktoken

import openai
import os
import IPython

# OPENAI_API_KEY (and SERPAPI_API_KEY for ReAct) come from the repo-root .env
import llm_config  # loads API keys from the repo-root .env into os.environ
client = openai.OpenAI()

def get_completion(messages, model="gpt-6-luna", temperature=0, max_tokens=300):
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        reasoning_effort="none",  # gpt-6 models accept a custom temperature only with reasoning turned off
        max_completion_tokens=max_tokens,
    )
    return response.choices[0].message.content

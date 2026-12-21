"""Shared setup for the prompt engineering (part 1) examples

Creates the OpenAI client and get_completion(), which every part imports.
Not meant to be run on its own: run the numbered files instead.
"""

# !pip install -q openai tiktoken

# !pip install python-dotenv

import openai
import os
import IPython

from dotenv import load_dotenv

load_dotenv()

# API configuration: OPENAI_API_KEY comes from the repo-root .env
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

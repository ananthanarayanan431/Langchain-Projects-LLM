"""Think step by step

Think step by step: break a small arithmetic problem into steps.
Run it from this folder (after `uv sync` at the repo root):
    uv run python 04_think_step_by_step.py
"""

from common import get_completion

# Think Step by Step

prompt = """The odd numbers in this group add up to an even number: 15, 32, 5, 13, 82, 7, 1.

Solve by breaking the problem into steps. First, identify the odd numbers, add them, and indicate whether the result is odd or even."""

messages = [
    {
        "role": "system",
        "content": prompt
    }
]

response= get_completion(messages)

print(response)

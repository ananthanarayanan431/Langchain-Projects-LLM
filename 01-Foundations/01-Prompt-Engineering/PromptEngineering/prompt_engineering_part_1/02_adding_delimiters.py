"""Adding delimiters

Adding delimiters: mark the input with #### so the model knows which part to act on.
Run it from this folder (after `uv sync` at the repo root):
    uv run python 02_adding_delimiters.py
"""

from common import get_completion

# Adding Delimiters

prompt = """
Convert the following code block in the #### <code> #### section to Python:

####
strings2.push("one")
strings2.push("two")
strings2.push("THREE")
strings2.push("4")
####
"""

message = [
    {
        "role": "user",
        "content": prompt
    }
]

print("```python" + get_completion(message) + "\n```")

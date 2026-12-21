"""Few-shot in-context learning

Few-shot in-context learning: classify text as offensive or not from a handful of examples in the prompt.
Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_few_shot_in_context_learning.py
"""

from common import get_completion

# Few-shot In-Context Learning

prompt = """Your task is to classify an input text (delimited by ```) as either offensive or non-offensive.

Use the following examples to help with steering your responses:

Text: I love you
Output: non-offensive

Text: I dislike all those people working at the company
Output: offensive

Text: I think this feature is not ideal
Output: non-offensive

Text: Those people are so stupid
Output: offensive

Text: {user_input}
Output:
"""

message = [
    {
        "role": "user",
        "content": prompt.format(user_input="```I respectfully disagree with your opinion.```")
    }
]

response = get_completion(message)
print(response)

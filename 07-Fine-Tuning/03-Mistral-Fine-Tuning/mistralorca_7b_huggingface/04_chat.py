"""Part 4: continuing a conversation (chat-style prompt).

Written for Google Colab: it needs a GPU.
Upload this folder to Colab and run `python 04_chat.py`, after the commented
`pip install` lines in common.py.
"""

from common import generate

# # **Chat Based model**

generate("""Anantha Naraya nan: I don't know why, I'm struggling to maintain focus while studying. Any suggestion? \n\n Bob:""",
         system_prompt="You are MistralOrca, a LLM that generates great conversations. continue as krithickRaghav here",
         max_length=512)

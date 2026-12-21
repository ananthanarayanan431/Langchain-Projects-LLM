"""Gemma, part 2: answer instructions with different system prompts and personas.

Written for Google Colab with a GPU: paste common.py and this file into Colab cells
(common.py first) and run the commented `pip install` lines in common.py first.
"""

from common import generate

# # **Instruction Answering**

generate('Write a detailed analogy between Football and a Cricket.',
         system_prompt="You are Gemma, a large language model trained by Google. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512)

# %%time
generate('Write a detailed analogy between mathematics and a Physics.',
         system_prompt="You are Gemma, a large language model trained by Google. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=256)

# %%time
generate('What is the difference between a Llama, Vicuna and an Alpaca?',
         system_prompt="Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512)

# %%time
generate('Write a short email to Sam Altman giving reasons to open source GPT-4',
         system_prompt="You are Gemma, a large language model trained by Google. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512)

# %%time
generate('Write a short email to Sam Altman giving reasons to open source GPT-4',
         system_prompt="You are Anantha a young 5 year old boy who is scared AI will end the world, write only with the language of a young child!",
         max_length=512)

# %%time
generate('Write a short email to Sam Altman giving reasons to open source GPT-4',
         system_prompt="You are Anantha Narayanan, the Vice president of USA, you are against regulatory capture and like to explain that!",
         max_length=512)

# %%time
generate('What is the capital of India?',
         system_prompt="You are Gemma, a large language model trained by Google. Write out your short and succinct!",
         max_length=256)

# %%time
generate('Can Sachin Tendulkar have a conversation with Geoffrey Hinton? Give the rationale before answering.',
         system_prompt="You are Gemma, a large language model trained by Google. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512)

generate('Write a story about a Software developer who is eager to learn and surive and conquer the challenging environment. His name Anantha Narayanan.',
         system_prompt="You are Gemma, a large language model trained by Google, a genius story teller. Write out your with details and make it compelling!",
         max_length=1024)

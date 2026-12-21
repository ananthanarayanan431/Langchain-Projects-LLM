"""Part 3: writing and reasoning prompts: analogies, emails in different personas, short factual answers, a story.

In the notebook these followed the code examples under the same heading.

Written for Google Colab: it needs a GPU.
Upload this folder to Colab and run `python 03_writing_and_reasoning.py`, after the commented
`pip install` lines in common.py.
"""

from common import generate

generate('Write a detailed analogy between mathematics and a lighthouse.',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512)

# %%time
generate('Write a detailed analogy between mathematics and a music.',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=256)

# %%time
generate('What is the difference between a Open source model and closed source model?',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512)

# %%time
generate('Write a short email to Sam Altman giving reasons to open source GPT-4',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512)

# %%time
generate('Write a short email to Sam Altman giving reasons to open source GPT-4',
         system_prompt="You are Anantha Narayanan a young 5 year old boy who is scared AI will end the world, write only with the language of a young child!",
         max_length=512)

# %%time
generate('Write a short email to Sam Altman giving reasons to open source GPT-4',
         system_prompt="You are Anantha Narayanan, the Vice president of USA, you are against regulatory capture and like to explain that!",
         max_length=512)

# %%time
generate('What is the capital of India?',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your short and succinct!",
         max_length=256)

generate('Can Geoffrey Hinton have a conversation with Sachin Tendulkar? Give the rationale before answering.',
         system_prompt="You are MistralOrca, a large language model trained by Alignment Lab AI. Write out your reasoning step-by-step to be sure you get the right answers!",
         max_length=512)

generate('reWrite a Titanic Movie story with Jack and Rose having Happy life after ship wreck.',
         system_prompt="You are MistralOrca, a genius story teller. Write out your with details and make it compelling!",
         max_length=1024)

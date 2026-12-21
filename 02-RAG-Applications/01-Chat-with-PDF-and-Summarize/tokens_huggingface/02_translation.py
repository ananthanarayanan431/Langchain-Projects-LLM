"""Llama 2, part 2: translate English to Tamil, then to Hindi with a custom system prompt.

Written for Google Colab with a GPU: paste common.py and this file into Colab cells
(common.py first) and run the commented `pip install` line in common.py first.
"""

from common import llm, B_INST, E_INST, B_SYS, E_SYS, DEFAULT_SYSTEM_PROMPT, PromptTemplate, LLMChain

instruction = "Convert the following text from English to Tamil: \n\n{text}"

SYSTEM_PROMPT=B_SYS+DEFAULT_SYSTEM_PROMPT+E_SYS

template=B_INST+SYSTEM_PROMPT+instruction+E_INST

print(template)

prompt=PromptTemplate(input_variables=["text"], template=template)

text ="How are you"

LLM_Chain=LLMChain(llm=llm, prompt=prompt)

print(LLM_Chain.run(text))

instruction = "Convert the following text from English to Hindi: \n\n{text}"

CUSTOM_SYSTEM_PROMPT="You are an advanced assistant that excels at translation."

SYSTEM_PROMPT=B_SYS+CUSTOM_SYSTEM_PROMPT+E_SYS

print(SYSTEM_PROMPT)

template=B_INST+SYSTEM_PROMPT+instruction+E_INST

print(template)

prompt=PromptTemplate(input_variables=["text"], template=template)

text ="How are you"

LLM_Chain=LLMChain(llm=llm, prompt=prompt)

output = LLM_Chain.run(text)

print(output)

import textwrap
wrapped_text = textwrap.fill(output, width=100)
print(wrapped_text +'\n\n')

"""Llama 2, part 3: summarize a passage with the default and a custom system prompt.

Written for Google Colab with a GPU: paste common.py and this file into Colab cells
(common.py first) and run the commented `pip install` line in common.py first.
"""

from common import llm, B_INST, E_INST, B_SYS, E_SYS, DEFAULT_SYSTEM_PROMPT, PromptTemplate, LLMChain

instruction = "Summarize the following text for me : {text}"

SYSTEM_PROMPT = B_SYS + DEFAULT_SYSTEM_PROMPT + E_SYS

print(SYSTEM_PROMPT)

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

text = """
Consistency is what separates those who succeed from those who don't..

Here's a Four-pillar approach to help you stay consistent and achieve your goals:


1) Set clear goals: Setting clear goals is a crucial step in achieving success and personal growth.

2) Build constructive habits: Building habits takes time and consistency. Start Small i.e. begin with a simple, manageable habit that you can easily incorporate into your daily routine.

3) Staying accountable: Accountability can help you stay focused and motivated on your goals, increasing the likelihood of achieving them. Whether it's through setting milestones, tracking progress, or sharing your goals with someone, accountability can be a powerful tool for success.

4) Clarity in one's purpose: Having clarity in one's purpose can provide direction, motivation, and a sense of fulfillment in life. It helps you make informed decisions and stay focused on what truly matters to you.
"""

prompt=PromptTemplate(input_variables=["text"],
                      template=template)

LLM_Chain = LLMChain(prompt=prompt, llm=llm)

print(template)

print(LLM_Chain.run(text))

instruction = "Summarize the following text for me : \n\n{text}"
Custom_SYSTEM_PROMPT = "You are an expert in summarizing and expressing key ideas succintly"
SYSTEM_PROMPT = B_SYS + Custom_SYSTEM_PROMPT + E_SYS
template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

prompt=PromptTemplate(input_variables=["text"],
                      template=template)

LLM_Chain = LLMChain(prompt=prompt, llm=llm)

output = LLM_Chain.run(text)

print(output)

import textwrap
wrapped_text = textwrap.fill(output, width=100)
print(wrapped_text +'\n\n')

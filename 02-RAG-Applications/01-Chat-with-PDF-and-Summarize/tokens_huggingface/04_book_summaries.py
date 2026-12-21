"""Llama 2, part 4: summarize books from the model's own knowledge, then as bullet points.

Written for Google Colab with a GPU: paste common.py and this file into Colab cells
(common.py first) and run the commented `pip install` line in common.py first.
"""

from common import llm, PromptTemplate, LLMChain

instruction = "Please provide the summary of the following book {book_name}\n"

B_INST, E_INST= "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<<SYS>>\n\n"

DEFAULT_SYSTEM_PROMPT="""\
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
"""

SYSTEM_PROMPT=B_SYS + DEFAULT_SYSTEM_PROMPT + E_SYS

print(SYSTEM_PROMPT)

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

prompt = PromptTemplate(input_variables={'book_name'}, template=template)

LLM_Chain = LLMChain(llm=llm, prompt=prompt)

print(LLM_Chain.run("Atomic Habits"))

instruction = "Please provide the summary as bullet points for this book {book_name}. Each bullet point should appear in a new line"

#instruction = "Please provide the summary of the following book {book_name}"

B_INST, E_INST= "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<<SYS>>\n\n"

CUSTOM_SYSTEM_PROMPT="""\
You are an expert in Summarizing the text and extracting key information from it
"""

SYSTEM_PROMPT=B_SYS + CUSTOM_SYSTEM_PROMPT + E_SYS

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

prompt = PromptTemplate(input_variables={'book_name'}, template=template)

LLM_Chain = LLMChain(llm=llm, prompt=prompt)

print(LLM_Chain.run("Rework"))

output = LLM_Chain.run("Rework")

import textwrap
wrapped_text = textwrap.fill(output, width=100)
output = wrapped_text +'\n\n'
print(output.strip().split("*"))

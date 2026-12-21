"""Llama 2, part 5: a chat that remembers earlier turns with ConversationBufferMemory.

Written for Google Colab with a GPU: paste common.py and this file into Colab cells
(common.py first) and run the commented `pip install` line in common.py first.
"""

from common import llm, B_INST, E_INST, B_SYS, E_SYS, PromptTemplate, LLMChain

from langchain.memory import ConversationBufferMemory

instruction = "Chat History:\n\n{chat_history} \n User:\n {user_input}"

Custom_SYSTEM_PROMPT = """You are a helpful assistant, you always only answer for the assistant then you stop. read the chat history to get context"""

SYSTEM_PROMPT=B_SYS + Custom_SYSTEM_PROMPT + E_SYS

print(SYSTEM_PROMPT)

template = B_INST + SYSTEM_PROMPT + instruction + E_INST

print(template)

prompt=PromptTemplate(input_variables=["chat_history", "user_input"], template=template)

memory=ConversationBufferMemory(memory_key="chat_history")

chain=LLMChain(llm=llm, prompt=prompt, memory=memory, verbose=True)

print(chain.run(user_input="Hello"))

print(chain.run(user_input="How is the weather today in South India"))

print(chain.run(user_input="If today is Saturday What number day of the week is that"))

print(chain.run(user_input="Which day of the week is tomorrow"))

print(chain.run(user_input="My name is Anantha Narayanan please remember"))

print(chain.run(user_input="Can you tell me the meaning of my name Anantha Narayanan"))

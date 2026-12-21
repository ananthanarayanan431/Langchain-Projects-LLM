"""Text_to_SQL

Converted from the Jupyter notebook Text_to_SQL.ipynb.
Written for Google Colab: it needs a GPU or Colab-only helpers.
Paste it into a Colab notebook and run the commented `pip install` lines first.
"""

# # **TEXT TO SQL USING LLAMA-2-7b MODEL**

# [image: colabb.png]

# !pip install -q transformers langchain huggingface_hub accelerate

from huggingface_hub import login
login()

from langchain import HuggingFacePipeline

from transformers import AutoTokenizer

import transformers
import torch

model = "meta-llama/Llama-2-7b-chat-hf"

tokenizer = AutoTokenizer.from_pretrained(model)

pipeline = transformers.pipeline("text-generation",
                model=model,
                tokenizer= tokenizer,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                max_new_tokens = 512,
                do_sample=True,
                top_k=10,
                num_return_sequences=1,
                eos_token_id=tokenizer.eos_token_id,
                )

llm = HuggingFacePipeline(pipeline = pipeline, model_kwargs = {'temperature':0})

from langchain import PromptTemplate,  LLMChain

template = """
             Create a SQL query snippet using the below text:
              ```{text}```
              Just SQL query:
           """

prompt = PromptTemplate(template=template, input_variables=["text"])

llm_chain = LLMChain(prompt=prompt, llm=llm)

text = """ Extract all the unique values from column "age"
"""

print(llm_chain.run(text))

text = '''
Notice that the "CustomerID" column in the "Orders" table refers to the "CustomerID" in the "Customers" table. The relationship between the two tables above is the "CustomerID" column.

Then, we can create the following SQL statement (that contains an INNER JOIN), that selects records that have matching values in both tables'''

print(llm_chain.run(text))

text = "Create tables- Customer detail and Product detail"

print(llm_chain.run(text))

print(llm_chain.run("Get the complete record(Customer name, product name) from both tables([CustomerDetail],[ProductDetail]), if no match is found in any table then show NULL"))

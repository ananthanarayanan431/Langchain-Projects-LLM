"""RAGAS

Converted from the Jupyter notebook RAGAS.ipynb.
Run it from this folder (after `uv sync --extra eval` at the repo root):
    uv run python "RAGAS.py"

Paths under /content/ are where Colab keeps uploaded files.
Put your own files there, or change the paths to local ones.
"""

# !pip install -q llama-index-llms-openai llama-index ragas

import os
from llama_index.core import SimpleDirectoryReader
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import VectorStoreIndex
from llama_index.core.settings import Settings

from ragas.testset.generator import TestsetGenerator
from ragas.testset.evolutions import simple,reasoning,multi_context

from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
)

from ragas.metrics.critique import harmfulness
from ragas.integrations.llama_index import evaluate

import llm_config  # loads API keys from the repo-root .env into os.environ

embeddings=OpenAIEmbedding(model="text-embedding-3-small")
Settings.embed_model=embeddings

generator_llm=OpenAI(model="gpt-6-luna")
critics_llm=OpenAI(model="gpt-6-luna")
evalutor_llm=OpenAI(model="gpt-6-luna")

PATH="./STORE"

document=SimpleDirectoryReader(input_files=[r"/content/gita.pdf"]).load_data()

generator=TestsetGenerator.from_llama_index(
    generator_llm=generator_llm,
    critic_llm=critics_llm,
    embeddings=embeddings,
)

testset=generator.generate_with_llamaindex_docs(
    documents=document,
    test_size=14,
    distributions={simple:0.25, reasoning:0.5, multi_context:0.25},
)

df=testset.to_pandas()
print(df.head())

ds=testset.to_dataset()
print(ds)

vector_index=VectorStoreIndex.from_documents(documents=document)
vector_index.storage_context.persist(persist_dir=PATH)

query_engine = vector_index.as_query_engine()

questions = testset.to_pandas()["question"].to_list()
ground_truth = testset.to_pandas()["ground_truth"].to_list()
contexts = testset.to_pandas()["contexts"].to_list()

from datasets import Dataset

data = {
    'question': [],
    'ground_truth': ground_truth,
    'answer': [],
    'contexts': contexts,
}

print(questions[0])
print(ground_truth[0])
print(contexts[0])


for item in questions:
    data['question'].append(item)
    data['answer'].append(query_engine.query(item).response)
    # data['contexts'].append([query_engine.query(item).source_nodes[1].node.get_text()])

print(data)

dataset = Dataset.from_dict(data)

metrics=[
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    harmfulness,
    answer_correctness,
]

result=evaluate(
      query_engine=query_engine,
      metrics=metrics,
      dataset=dataset,
      # llm=evalutor_llm,
      # embeddings=embeddings,
      raise_exceptions=False,
)

#dataset['answer'] is done

ans = result.to_pandas()
print(ans.head())

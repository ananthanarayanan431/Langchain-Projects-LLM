"""RAG Fusion, part 4: generate several queries, retrieve for each, merge with reciprocal rank fusion.

Run it from this folder (after `uv sync` at the repo root), after part 2:
    uv run python 04_rag_fusion.py
"""

# # **With RagFusion**

from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain.schema.output_parser import StrOutputParser
from langchain.prompts import ChatPromptTemplate
from langchain.prompts import SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain.prompts import ChatMessagePromptTemplate, PromptTemplate

from common import load_retriever, model

retriever = load_retriever()

prompt = ChatPromptTemplate(
    input_variables=['original_query'],
    messages=[
        SystemMessagePromptTemplate(prompt=PromptTemplate(input_variables=[], template='You are a helpful assistant that generates multiple search queries based on a single input query.')),
        HumanMessagePromptTemplate(prompt=PromptTemplate(input_variables=['original_query'], template='Generate multiple search queries related to: {question} \n OUTPUT (4 queries):'))
        ]
    )

print(prompt)

generate_queries = (
    prompt
    | ChatGoogleGenerativeAI(model="gemini-3.8-flash",temperature=0.8,convert_system_message_to_human=True)
    | StrOutputParser()
    | (lambda x: x.split("\n"))
)

original_query = "universal studios Singapore"

from langchain.load import dumps, loads


def reciprocal_rank_fusion(results: list[list], k=60):
    fused_scores = {}
    for docs in results:
        # Assumes the docs are returned in sorted order of relevance
        for rank, doc in enumerate(docs):
            doc_str = dumps(doc)
            if doc_str not in fused_scores:
                fused_scores[doc_str] = 0
            previous_score = fused_scores[doc_str]
            fused_scores[doc_str] += 1 / (rank + k)

    reranked_results = [
        (loads(doc), score)
        for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    ]
    return reranked_results

ragfusion_chain = generate_queries | retriever.map() | reciprocal_rank_fusion

# !pip install -q langchain

import langchain
langchain.debug = True

print(ragfusion_chain.input_schema.schema())

print(ragfusion_chain.invoke({"question": original_query}))

from langchain.schema.runnable import RunnablePassthrough
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

full_rag_fusion_chain = (
    {
        "context": ragfusion_chain,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | StrOutputParser()
)

print(full_rag_fusion_chain.input_schema.schema())

print(full_rag_fusion_chain.invoke({"question": "Tell me about Universal Studio Singapore?"}))

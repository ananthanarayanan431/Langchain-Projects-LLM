"""Question answering over transcripts

Question answering over transcripts: store text.txt in Deep Lake and ask questions with RetrievalQA (run part 03 first).
Run it from this folder (after `uv sync --extra deeplake` at the repo root):
    uv run python 04_question_answering_with_deeplake.py
"""

from common import llm, text_splitter

from langchain.text_splitter import RecursiveCharacterTextSplitter

with open('text.txt') as f:
  text = f.read()

texts = text_splitter.split_text(text)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0,
    separators=[" ", ",", "\n"]
)

texts = text_splitter.split_text(text)

from langchain.docstore.document import Document

docs = [Document(page_content=t) for t in texts[:4]]

from langchain.vectorstores import DeepLake
from langchain.embeddings.openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model='text-embedding-3-small')

org = "="
dataset = "langchain_youtube"
dataset_path = f"hub://{org}/{dataset}"


db = DeepLake(dataset_path=dataset_path, embedding_function=embeddings)
print(db.add_documents(docs))

retriever = db.as_retriever()
retriever.search_kwargs['distance_metric']='cos'
retriever.search_kwargs['k'] = 4

from langchain.prompts import PromptTemplate

prompt_template = """Use the following pieces of transcripts from a video to answer the question in bullet points and summarized. If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}

Question: {question}
Summarized answer in bullter points:"""

PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

from langchain.chains import RetrievalQA

chain_type_kwargs = {"prompt": PROMPT}
qa = RetrievalQA.from_chain_type(llm=llm,
                                 chain_type="stuff",
                                 retriever=retriever,
                                 chain_type_kwargs=chain_type_kwargs)

print( qa.run("Summarize the mentions of google according to their AI program") )

print( qa.run({"query":"Summarize the mentions of google according to their AI program"}) )

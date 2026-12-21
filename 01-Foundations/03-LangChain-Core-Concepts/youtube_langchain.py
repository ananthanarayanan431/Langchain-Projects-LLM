"""youtube_langchain

Converted from the Jupyter notebook youtube_langchain.ipynb.
Run it from this folder (after `uv sync --extra deeplake --extra whisper` at the repo root):
    uv run python "youtube_langchain.py"
"""

# ## YouTube Video Summarizer Using Whisper and LangChain[image: w=3840,quality=80.png]

# !pip install -q langchain==0.0.208 deeplake openai==0.27.8 tiktoken

# !pip install -q yt_dlp
# !pip install -q git+https://github.com/openai/whisper.git

import os

import llm_config  # loads API keys from the repo-root .env into os.environ

import yt_dlp

def download_mp4_from_youtube(url):
  filename = "aliabdal.mp4"
  ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]',
        'outtmpl': filename,
        'quiet': True,
  }

  with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    result = ydl.extract_info(url,download=True)

url="https://www.youtube.com/watch?v=URjkjY6iZxo"
print(download_mp4_from_youtube(url))

import whisper

model = whisper.load_model("base")
result = model.transcribe("aliabdal.mp4")

print(result['text'])

with open("text.txt",'w') as file:
  file.write(result['text'])

from langchain.llms import OpenAI
from langchain.chains import LLMChain

from langchain.chains.mapreduce import MapReduceChain
from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain


llm = OpenAI(model_name="text-davinci-003",temperature=0)

from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0,
    separators=[" ",",","\n"]
)

from langchain.docstore.document import Document

with open('text.txt') as f:
  text = f.read()

texts = text_splitter.split_text(text)
docs = [Document(page_content=t) for t in texts[:4]]

print(docs)

print(len(docs))

from langchain.chains.summarize import load_summarize_chain
import textwrap

chain = load_summarize_chain(llm,chain_type="map_reduce")

output_summary = chain.run(docs)
wrapped_text = textwrap.fill(output_summary,width=100)
print(wrapped_text)

print(chain.llm_chain.prompt.template)

prompt_template = """Write a concise bullet point summary of the following:


{text}


CONSCISE SUMMARY IN BULLET POINTS:"""


BULLET_POINT_PROMPT = PromptTemplate(template=prompt_template,
                        input_variables=["text"])

chain = load_summarize_chain(
    llm,
    chain_type="stuff",
    prompt=BULLET_POINT_PROMPT
)

output_summary = chain.run(docs)

wrapped_text = textwrap.fill(
    output_summary,
    width=1000,
    break_long_words=False,
    replace_whitespace=False
)

print(wrapped_text)

chain = load_summarize_chain(llm,chain_type="refine")

output_summary = chain.run(docs)

wrapped_text = textwrap.fill(output_summary,width=100)

print(wrapped_text)

import yt_dlp

def download_mp4_from_youtube(urls, job_id):
    video_info = []

    for i, url in enumerate(urls):
        file_temp = f'./{job_id}_{i}.mp4'
        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]',
            'outtmpl': file_temp,
            'quiet': True,
        }

        # Download the video file
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            result = ydl.extract_info(url, download=True)
            title = result.get('title', "")
            author = result.get('uploader', "")

        # Add the title and author to our list
        video_info.append((file_temp, title, author))

    return video_info

urls = ['https://www.youtube.com/watch?v=48jlHaxZnig',
        'https://www.youtube.com/watch?v=5HINgMMTzPE',
        ]
video_details = download_mp4_from_youtube(urls,1)

import whisper

model = whisper.load_model("base")

results = list()
for video in video_details:
  result = model.transcribe(video[0])
  results.append(result['text'])
  print(f"Transcription for {video[0]}:\n{result['text']}\n")

print(results[0])
print(len(results))

with open ('text.txt', 'w') as file:
    file.write(results[0])
    file.write(results[1])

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

embeddings = OpenAIEmbeddings(model='text-embedding-ada-002')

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

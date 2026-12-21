"""Part 1: summarize a YouTube video from its Whisper transcript.

Run it from this folder (after `uv sync --extra whisper` at the repo root):
    uv run python 01_summarize.py
"""

from common import llm, load_transcript_docs

docs = load_transcript_docs()

# # **Summarization**

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain import hub
import warnings
warnings.filterwarnings("ignore")

template = hub.pull("rlm/map-prompt")
prompt = ChatPromptTemplate.from_messages(template.messages)

chain = prompt | llm | StrOutputParser()
print(chain.invoke(docs))

print(template[0])

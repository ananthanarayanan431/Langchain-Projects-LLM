"""Transcribe one video

Transcribe one video: download a YouTube video with yt-dlp and transcribe it with Whisper into text.txt.
Run it from this folder (after `uv sync --extra whisper` at the repo root):
    uv run python 01_transcribe_one_video.py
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

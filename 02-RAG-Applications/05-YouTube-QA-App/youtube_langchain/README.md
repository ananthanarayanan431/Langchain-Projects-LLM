# YouTube Q&A

Transcribe a YouTube video with Whisper, summarize it, then ask questions about it with an LCEL RAG chain over Chroma.

## Parts, in order
1. `01_summarize.py`: summarize the transcript with a map prompt from LangChain Hub
2. `02_ask_questions.py`: index the transcript in Chroma and chat with it (type `quit` to stop)

`common.py` loads the API keys, downloads the video, transcribes it and splits the transcript (`load_transcript_docs()`). The chat model is `gpt-6-luna`.

## Run
From this folder, after `uv sync --extra whisper` at the repo root (Whisper needs `ffmpeg` installed):

```bash
uv run python 01_summarize.py
```

Converted from the notebook `youtube_langchain.ipynb`.

# YouTube video summarizer with Whisper and LangChain

Download YouTube videos, transcribe them with Whisper, summarize the transcripts and answer questions about them.

| Part | What it shows |
|------|---------------|
| [`01_transcribe_one_video.py`](01_transcribe_one_video.py) | Transcribe one video: download a YouTube video with yt-dlp and transcribe it with Whisper into text.txt. |
| [`02_summarize_transcript.py`](02_summarize_transcript.py) | Summarize the transcript: map-reduce, stuff (bullet points) and refine summarization chains over text.txt (run part 01 first). |
| [`03_transcribe_many_videos.py`](03_transcribe_many_videos.py) | Transcribe several videos: download and transcribe a list of videos, then save the transcripts to text.txt. |
| [`04_question_answering_with_deeplake.py`](04_question_answering_with_deeplake.py) | Question answering over transcripts: store text.txt in Deep Lake and ask questions with RetrievalQA (run part 03 first). |

`common.py` holds the chat model and text splitter that parts 02 and 04 share. Parts 01 and 03 write `text.txt`, which parts 02 and 04 read.

## Run
After `uv sync --extra whisper --extra deeplake` at the repo root (Whisper needs `ffmpeg` installed), put `OPENAI_API_KEY` and `ACTIVELOOP_TOKEN` in the repo-root `.env`, then from this folder:

```bash
uv run python 01_transcribe_one_video.py
uv run python 02_summarize_transcript.py
```

Converted from the notebook `youtube_langchain.ipynb`.

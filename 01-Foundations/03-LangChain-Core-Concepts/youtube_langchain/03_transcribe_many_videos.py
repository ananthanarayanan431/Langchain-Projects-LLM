"""Transcribe several videos

Transcribe several videos: download and transcribe a list of videos, then save the transcripts to text.txt.
Run it from this folder (after `uv sync --extra whisper` at the repo root):
    uv run python 03_transcribe_many_videos.py
"""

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

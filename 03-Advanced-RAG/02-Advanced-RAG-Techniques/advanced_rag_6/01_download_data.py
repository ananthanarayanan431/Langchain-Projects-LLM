"""RAG Fusion, part 1: download the Singapore travel text files.

Run it from this folder (after `uv sync` at the repo root):
    uv run python 01_download_data.py
"""

from common import download

url = "https://www.dropbox.com/scl/fi/av3nw07o5mo29cjokyp41/singapore_text_files_languages.zip?rlkey=xqdy5f1modtbnrzzga9024jyw&dl=1" # Ensure dl=1 for direct download

folder = "singapore_text"

download(url, folder)

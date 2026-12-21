"""Build LangChain *standard content blocks* for images and documents.

A multimodal message is a list of blocks. LangChain translates the standard
format into each provider's own format (OpenAI `image_url`, Anthropic `source`,
Gemini `inline_data`...), so this code works with every provider:

    {"type": "text",  "text": "What is in this picture?"}
    {"type": "image", "base64": "...", "mime_type": "image/png"}   # local file
    {"type": "image", "url": "https://..."}                        # public URL
    {"type": "file",  "base64": "...", "mime_type": "application/pdf"}
"""

import base64
import mimetypes
from pathlib import Path

from langchain_core.messages import HumanMessage


def _b64(path: Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def image_block(path: str | Path) -> dict:
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return {"type": "image", "base64": _b64(path), "mime_type": mime}


def image_url_block(url: str) -> dict:
    return {"type": "image", "url": url}


def pdf_block(path: str | Path) -> dict:
    # `extras.filename` is required by OpenAI and ignored by providers that don't need it.
    return {"type": "file", "base64": _b64(path), "mime_type": "application/pdf",
            "extras": {"filename": Path(path).name}}


def ask_about(question: str, *blocks: dict) -> HumanMessage:
    """One user message: the question text followed by any images/files."""
    return HumanMessage(content_blocks=[{"type": "text", "text": question}, *blocks])

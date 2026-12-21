"""Step 1: send an image to a vision model.

Images are just another content block in the message. Send local files as base64,
or public images by URL (the provider downloads them). Images cost tokens too:
roughly 500-1500 for a typical photo, depending on size and provider.

Vision-capable defaults: gpt-6-luna, Claude, Gemini all accept images.
For local models use a vision model, e.g. LLM_MODEL=ollama:gemma3 (`ollama pull gemma3`).

Run:  uv run 01_describe_an_image.py
"""

from pathlib import Path

from llm_config import get_chat_model
from media import ask_about, image_block, image_url_block

SAMPLES = Path(__file__).parent / "samples"
# A public-domain photo on Wikimedia Commons.
PHOTO_URL = "https://upload.wikimedia.org/wikipedia/commons/4/45/A_small_cup_of_coffee.JPG"


def describe(model, *image_blocks: dict, question: str = "Describe this image in two sentences.") -> str:
    return model.invoke([ask_about(question, *image_blocks)]).text


def main() -> None:
    model = get_chat_model()
    print("Local file ->", describe(model, image_block(SAMPLES / "receipt.png"), question="What kind of document is this?"))
    print("\nURL        ->", describe(model, image_url_block(PHOTO_URL)))


if __name__ == "__main__":
    main()

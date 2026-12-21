"""Step 3: talk to Ollama with the OpenAI SDK.

Ollama also serves an OpenAI-compatible API at http://localhost:11434/v1. Code
written for OpenAI can switch to a local model by changing `base_url` (and a dummy
api_key). vLLM, LM Studio, llama.cpp's server and many hosted providers expose the
same API, which makes it the "USB port" of LLM serving.

Setup:  ollama pull llama3.2
Run:    uv run 03_openai_compatible_api.py
"""

from langchain_openai import ChatOpenAI
from openai import OpenAI

from ollama_utils import CHAT_MODEL, OLLAMA_URL, require

OPENAI_COMPATIBLE_URL = f"{OLLAMA_URL}/v1"


def raw_sdk_client(base_url: str = OPENAI_COMPATIBLE_URL) -> OpenAI:
    return OpenAI(base_url=base_url, api_key="ollama")  # the key is required but ignored


def ask_with_sdk(client: OpenAI, prompt: str, model: str = CHAT_MODEL) -> str:
    response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
    return response.choices[0].message.content


def langchain_via_openai_api(model: str = CHAT_MODEL, base_url: str = OPENAI_COMPATIBLE_URL) -> ChatOpenAI:
    """The LangChain OpenAI class, pointed at the local server."""
    return ChatOpenAI(model=model, base_url=base_url, api_key="ollama")


def main() -> None:
    require(CHAT_MODEL)
    print("openai SDK  ->", ask_with_sdk(raw_sdk_client(), "Name one planet. One word only."))
    print("ChatOpenAI  ->", langchain_via_openai_api().invoke("Name one ocean. One word only.").text)


if __name__ == "__main__":
    main()

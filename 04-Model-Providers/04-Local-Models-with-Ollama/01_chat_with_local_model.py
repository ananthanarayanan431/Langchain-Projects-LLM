"""Step 1: chat with a model running on your own machine.

No API key, no per-token cost, and your data never leaves the laptop. The price:
smaller models are weaker than frontier APIs and speed depends on your hardware.
`ChatOllama` has the same interface as every other LangChain chat model, so
everything you learned (streaming, tools, structured output) works here too.

Setup:  ollama pull llama3.2
Run:    uv run 01_chat_with_local_model.py
"""

from langchain_ollama import ChatOllama

from ollama_utils import CHAT_MODEL, OLLAMA_URL, require


def local_model(model: str = CHAT_MODEL, **kwargs) -> ChatOllama:
    # num_ctx = context window in tokens. Ollama's default is small; raise it for RAG.
    return ChatOllama(model=model, base_url=OLLAMA_URL, num_ctx=8192, **kwargs)


def stream_reply(model, prompt: str, on_token=lambda t: print(t, end="", flush=True)) -> str:
    parts = []
    for chunk in model.stream(prompt):
        on_token(chunk.text)
        parts.append(chunk.text)
    return "".join(parts)


def main() -> None:
    require(CHAT_MODEL)
    model = local_model()
    stream_reply(model, "Explain in 3 bullet points why someone would run an LLM locally.")
    print("\n\n(Same code works with any LangChain chat model; this one ran on your machine.)")


if __name__ == "__main__":
    main()

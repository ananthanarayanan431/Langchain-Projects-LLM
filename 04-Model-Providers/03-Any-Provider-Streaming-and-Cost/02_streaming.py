"""Step 2: stream tokens as they are generated.

Users judge speed by time-to-first-token, not total time. `.stream()` yields
`AIMessageChunk`s; chunks can be added together (`full = full + chunk`) to rebuild
the final message, including `usage_metadata` (sent on the last chunk).
`astream()` is the async version: use it in web servers (FastAPI) and to run
several streams at once.

Run:  uv run 02_streaming.py
"""

import asyncio
import time

from llm_config import get_chat_model

PROMPT = "Write a 4-line poem about debugging at 2am."


def stream_answer(model, prompt: str, on_token=lambda text: print(text, end="", flush=True)):
    """Stream to the console; return (full_message, seconds_to_first_token)."""
    start, first_token_at, full = time.perf_counter(), None, None
    for chunk in model.stream(prompt):
        if chunk.text and first_token_at is None:
            first_token_at = time.perf_counter() - start
        on_token(chunk.text)
        full = chunk if full is None else full + chunk
    return full, first_token_at


async def astream_answer(model, prompt: str) -> str:
    """Async streaming: collect the text without blocking the event loop."""
    parts = []
    async for chunk in model.astream(prompt):
        parts.append(chunk.text)
    return "".join(parts)


async def two_at_once(model) -> list[str]:
    """Run two streams concurrently: total time ≈ the slower one, not the sum."""
    return await asyncio.gather(
        astream_answer(model, "One-line tip for writing clean Python."),
        astream_answer(model, "One-line tip for writing good commit messages."),
    )


def main() -> None:
    model = get_chat_model()
    full, ttft = stream_answer(model, PROMPT)
    print(f"\n\nfirst token after {ttft:.2f}s; usage on the final message: {full.usage_metadata}")

    for tip in asyncio.run(two_at_once(model)):
        print("-", tip)


if __name__ == "__main__":
    main()

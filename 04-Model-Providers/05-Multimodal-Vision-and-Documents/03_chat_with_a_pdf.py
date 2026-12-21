"""Step 3: give the model a whole PDF.

OpenAI, Anthropic and Gemini models accept PDFs directly: they read the text AND
see the pages (tables, charts, layout). That's often simpler than the
extract-text-then-chunk pipelines of stage 02, as long as the document fits in the
context window. For big document collections, RAG is still the right tool.
Local Ollama models do not accept PDFs: extract the text first (see stage 02).

Run:  uv run 03_chat_with_a_pdf.py "What was the best-selling drink?"
"""

import sys
from pathlib import Path

from langchain_core.messages import AIMessage

from llm_config import get_chat_model
from media import ask_about, pdf_block

SAMPLES = Path(__file__).parent / "samples"


def ask_pdf(model, question: str, path: Path = SAMPLES / "store_report.pdf", history=None) -> tuple[str, list]:
    """Ask about a PDF. Send the file once; follow-up questions reuse the history."""
    history = list(history or [])
    if not history:
        history.append(ask_about(f"Answer using this report. Mention the page number.\n\n{question}", pdf_block(path)))
    else:
        history.append(ask_about(question))
    reply = model.invoke(history)
    history.append(AIMessage(reply.text))
    return reply.text, history


def main() -> None:
    model = get_chat_model()
    first = " ".join(sys.argv[1:]) or "What was the revenue and how did it change?"
    answer, history = ask_pdf(model, first)
    print("Q:", first, "\nA:", answer)
    answer, _ = ask_pdf(model, "What risks does the report mention?", history=history)
    print("\nQ: What risks does the report mention?\nA:", answer)


if __name__ == "__main__":
    main()

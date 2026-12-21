"""Step 3: measure tokens and cost across a whole workflow.

Every reply carries `usage_metadata` (input/output/total tokens, plus cache details).
`get_usage_metadata_callback()` adds them up for every call made inside the
`with` block, grouped by model. That is how you answer "what does one run cost?"
before you ship it.

Run:  uv run 03_usage_and_cost.py
"""

from langchain_core.callbacks import get_usage_metadata_callback

from llm_config import get_chat_model
from pricing import cost_usd


def summarise_then_translate(model, text: str) -> str:
    """A tiny two-call workflow: summarise, then translate the summary."""
    summary = model.invoke(f"Summarise in one sentence:\n\n{text}").text
    return model.invoke(f"Translate to Hindi:\n\n{summary}").text


def run_with_cost_report(model, text: str) -> tuple[str, dict]:
    with get_usage_metadata_callback() as tracker:
        answer = summarise_then_translate(model, text)
    report = {
        name: {**usage, "cost_usd": cost_usd(name, usage)} for name, usage in tracker.usage_metadata.items()
    }
    return answer, report


def main() -> None:
    text = (
        "Retrieval-augmented generation (RAG) lets a language model answer questions about "
        "documents it was never trained on, by first searching those documents and then "
        "passing the most relevant passages to the model along with the question."
    )
    answer, report = run_with_cost_report(get_chat_model(), text)
    print(answer)
    for name, usage in report.items():
        cost = f"${usage['cost_usd']:.6f}" if usage["cost_usd"] is not None else "n/a (unknown/local model)"
        print(f"{name}: {usage['input_tokens']} in + {usage['output_tokens']} out tokens ≈ {cost}")
    print("\nScale it up: x 10,000 runs a day = your monthly bill. Check pricing.py's EXAMPLE prices first.")


if __name__ == "__main__":
    main()

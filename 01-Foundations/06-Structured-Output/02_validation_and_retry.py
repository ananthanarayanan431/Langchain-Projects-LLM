"""Step 2: validate the output and let the model fix its own mistakes.

Models sometimes return values that are well-formed but wrong (a total that
doesn't add up, a missing line item). Pydantic validators catch that in code.
With `include_raw=True` you get the error back instead of an exception, so you
can show it to the model and ask again: a cheap, reliable self-correction loop.

Run:  uv run 02_validation_and_retry.py
"""

from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage

from llm_config import get_chat_model
from schemas import Invoice

DATA = Path(__file__).parent / "data"


class ExtractionFailed(Exception):
    pass


def extract_with_retry(model, schema, text: str, max_attempts: int = 3):
    structured = model.with_structured_output(schema, include_raw=True)
    messages = [HumanMessage(f"Extract a {schema.__name__} from this document:\n\n{text}")]

    for attempt in range(1, max_attempts + 1):
        result = structured.invoke(messages)
        if result["parsing_error"] is None:
            return result["parsed"]

        print(f"attempt {attempt} rejected: {str(result['parsing_error']).splitlines()[1:3]}")
        raw = result["raw"]
        messages.append(raw)  # what the model said...
        call_id = raw.tool_calls[0]["id"] if raw.tool_calls else None
        feedback = f"Validation failed: {result['parsing_error']}\nRe-read the document and try again."
        # ...and why it was rejected. A tool call must be answered by a ToolMessage.
        messages.append(ToolMessage(feedback, tool_call_id=call_id) if call_id else HumanMessage(feedback))

    raise ExtractionFailed(f"no valid {schema.__name__} after {max_attempts} attempts")


def main() -> None:
    invoice = extract_with_retry(get_chat_model(), Invoice, (DATA / "invoice.txt").read_text())
    print(invoice.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

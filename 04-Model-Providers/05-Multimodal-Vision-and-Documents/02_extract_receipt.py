"""Step 2: image -> validated structured data.

Combine vision with structured output (stage 01/06): the model reads the receipt
and fills a Pydantic schema. The validator re-checks the arithmetic in code,
because vision models misread digits (5 <-> 6, 1 <-> 7) more often than you'd think.

Run:  uv run 02_extract_receipt.py
"""

from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from llm_config import get_chat_model
from media import ask_about, image_block

SAMPLES = Path(__file__).parent / "samples"


class ReceiptItem(BaseModel):
    name: str
    quantity: int
    line_total: float = Field(description="Price for this line (quantity x unit price)")


class Receipt(BaseModel):
    """A shop receipt. Amounts are plain numbers in the receipt's currency."""

    merchant: str
    date: str = Field(description="ISO format YYYY-MM-DD")
    items: list[ReceiptItem]
    subtotal: float
    tax: float
    total: float
    payment_method: str | None = None

    @model_validator(mode="after")
    def totals_add_up(self) -> "Receipt":
        if abs(sum(i.line_total for i in self.items) - self.subtotal) > 0.01:
            raise ValueError("item lines do not add up to the subtotal; re-read the digits")
        if abs(self.subtotal + self.tax - self.total) > 0.01:
            raise ValueError("subtotal + tax does not equal the total; re-read the digits")
        return self


def extract_receipt(model, path: Path = SAMPLES / "receipt.png") -> Receipt:
    message = ask_about("Extract this receipt.", image_block(path))
    return model.with_structured_output(Receipt).invoke([message])


def main() -> None:
    print(extract_receipt(get_chat_model()).model_dump_json(indent=2))


if __name__ == "__main__":
    main()

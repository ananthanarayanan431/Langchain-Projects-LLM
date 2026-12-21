"""Offline tests: fake models + checks that real providers receive the right format. Run: uv run pytest"""

import base64

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from llm_config.testing import FakeToolModel, ai, load_script, tool_call
from media import ask_about, image_block, image_url_block, pdf_block

describe = load_script("01_describe_an_image.py")
receipt = load_script("02_extract_receipt.py")
pdf = load_script("03_chat_with_a_pdf.py")

RECEIPT = dict(merchant="Orbit Coffee Co.", date="2026-12-14", payment_method="UPI", subtotal=1150, tax=57.5, total=1207.5,
               items=[{"name": "Nebula Latte", "quantity": 2, "line_total": 440},
                      {"name": "Comet Cold Brew", "quantity": 1, "line_total": 260},
                      {"name": "Almond Croissant", "quantity": 3, "line_total": 450}])


def test_samples_are_real_files():
    assert (receipt.SAMPLES / "receipt.png").read_bytes()[:4] == b"\x89PNG"
    assert (pdf.SAMPLES / "store_report.pdf").read_bytes()[:5] == b"%PDF-"


def test_image_block_is_base64_with_mime_type():
    block = image_block(receipt.SAMPLES / "receipt.png")
    assert block["type"] == "image" and block["mime_type"] == "image/png"
    assert base64.b64decode(block["base64"])[:4] == b"\x89PNG"


def test_standard_blocks_are_translated_for_each_provider():
    message = ask_about("What is this?", image_block(receipt.SAMPLES / "receipt.png"),
                        image_url_block("https://example.com/cat.png"), pdf_block(pdf.SAMPLES / "store_report.pdf"))
    openai = ChatOpenAI(model="gpt-5-mini", api_key="x")._get_request_payload([message])["messages"][0]["content"]
    assert [b["type"] for b in openai] == ["text", "image_url", "image_url", "file"]
    claude = ChatAnthropic(model="claude-sonnet-4-5", api_key="x")._get_request_payload([message])["messages"][0]["content"]
    assert [b["type"] for b in claude] == ["text", "image", "image", "document"]


def test_describe_sends_question_and_image():
    assert describe.describe(FakeToolModel([ai("A receipt.")]), image_url_block("https://x/y.png")) == "A receipt."


def test_receipt_extraction_and_validation():
    parsed = receipt.extract_receipt(FakeToolModel([tool_call("Receipt", **RECEIPT)]))
    assert parsed.total == 1207.5 and len(parsed.items) == 3


def test_misread_digit_is_caught_by_the_validator():
    with pytest.raises(ValidationError, match="re-read the digits"):
        receipt.Receipt(**{**RECEIPT, "total": 1267.5})


def test_pdf_is_sent_once_then_follow_ups_reuse_history():
    model = FakeToolModel([ai("1.82 crore, up 14% (page 1)"), ai("Bean prices and attrition (page 2)")])
    first, history = pdf.ask_pdf(model, "Revenue?")
    second, history = pdf.ask_pdf(model, "Risks?", history=history)
    assert first.startswith("1.82") and second.startswith("Bean")
    file_blocks = [b for m in history for b in m.content_blocks if b.get("type") == "file"]
    assert len(file_blocks) == 1

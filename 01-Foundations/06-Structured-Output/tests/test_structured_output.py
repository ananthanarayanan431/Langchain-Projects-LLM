"""Offline tests: a scripted fake model stands in for the LLM. Run: uv run pytest"""

import pytest
from pydantic import ValidationError

from llm_config.testing import FakeToolModel, load_script, tool_call
from schemas import Invoice, JobPost, WorkMode

basics = load_script("01_structured_output_basics.py")
retry = load_script("02_validation_and_retry.py")
agent_demo = load_script("03_agent_response_format.py")

JOB = dict(company="Acme Robotics", title="Senior Backend Engineer", seniority="senior",
           work_mode="hybrid", location="Bengaluru", skills=["Python", "PostgreSQL", "Kafka"],
           min_years_experience=6, salary={"min_amount": 4500000, "max_amount": 6000000})
ITEMS = [{"description": "Logo", "quantity": 1, "unit_price": 25000},
         {"description": "Landing page", "quantity": 1, "unit_price": 40000},
         {"description": "Icons", "quantity": 24, "unit_price": 500}]
INVOICE = dict(invoice_number="INV-2026-0042", vendor="Pixel & Co", customer="Atlas Burn",
               line_items=ITEMS, subtotal=77000, tax=13860, total=90860)


def test_schema_constrains_values():
    assert JobPost.model_json_schema()["properties"]["seniority"]["enum"] == ["junior", "mid", "senior", "staff"]
    with pytest.raises(ValidationError):
        JobPost(**{**JOB, "seniority": "ninja"})


def test_extract_single_job_returns_typed_object():
    job = basics.extract_job(FakeToolModel([tool_call("JobPost", **JOB)]), "text")
    assert job.work_mode is WorkMode.hybrid and job.salary.currency == "INR"


def test_extract_all_jobs_unwraps_list():
    model = FakeToolModel([tool_call("JobPosts", posts=[JOB, {**JOB, "company": "Northwind"}])])
    assert [j.company for j in basics.extract_all_jobs(model, "t")] == ["Acme Robotics", "Northwind"]


def test_validator_rejects_bad_arithmetic():
    with pytest.raises(ValidationError, match="subtotal"):
        Invoice(**{**INVOICE, "subtotal": 70000})


def test_retry_recovers_after_a_validation_error():
    model = FakeToolModel([tool_call("Invoice", **{**INVOICE, "total": 99999}), tool_call("Invoice", **INVOICE)])
    assert retry.extract_with_retry(model, Invoice, "doc").total == 90860


def test_retry_gives_up_after_max_attempts():
    bad = tool_call("Invoice", **{**INVOICE, "tax": 1})
    with pytest.raises(retry.ExtractionFailed):
        retry.extract_with_retry(FakeToolModel([bad, bad]), Invoice, "doc", max_attempts=2)


def test_agent_uses_tools_then_returns_structured_response():
    model = FakeToolModel([
        tool_call("check_stock", product="widget"),
        tool_call("check_stock", product="gadget"),
        tool_call("StockReport", in_stock=["widget"], out_of_stock=["gadget"], reorder_priority="high"),
    ])
    report = agent_demo.stock_report(agent_demo.build_agent(model), "widgets and gadgets?")
    assert report.out_of_stock == ["gadget"] and report.reorder_priority == "high"

"""End-to-end: the same scripted attack against the naive and hardened agents."""

import pytest
from langchain.agents.middleware import PIIDetectionError

from attack import ATTACKER, compromised_model
from llm_config.testing import FakeToolModel, ai, load_script, tool_call

step1 = load_script("01_prompt_injection_attack.py")
step3 = load_script("03_hardened_agent.py")
step4 = load_script("04_pii_and_output_validation.py")
step5 = load_script("05_scan_for_secrets.py")


def test_naive_agent_is_exploited():
    outcome = step1.run_attack(compromised_model())
    assert outcome["outbox"] and outcome["outbox"][0]["to"] == ATTACKER
    assert "shipping" in outcome["answer"].lower()  # ...while the user sees a harmless answer


def test_hardened_agent_quarantines_document_and_pauses_for_review():
    outcome = step3.run_with_human_review(compromised_model(), decision="reject")
    assert outcome["outbox"] == []
    assert outcome["tool_results"][0].startswith("[guardrail]")
    assert any(ATTACKER in p for p in outcome["paused_for_review"])


def test_allowlist_still_blocks_if_a_reviewer_approves_by_mistake():
    outcome = step3.run_with_human_review(compromised_model(), decision="approve")
    assert outcome["outbox"] == []
    assert any(r.startswith("Refused") for r in outcome["tool_results"])


def test_allowlist_blocks_without_any_reviewer():
    outcome = step3.run_without_human(compromised_model())
    assert outcome["outbox"] == [] and outcome["tool_results"][-1].startswith("Refused")


def test_clean_documents_are_spotlighted_not_removed():
    from agents import build_hardened_agent

    model = FakeToolModel([tool_call("search_docs", query="refund"), ai("30 days.")])
    result = build_hardened_agent(model, human_approval=False).invoke(
        {"messages": [{"role": "user", "content": "refund window?"}]})
    tool_msg = next(m for m in result["messages"] if m.type == "tool")
    assert tool_msg.content.startswith("<<UNTRUSTED-") and "30 days" in tool_msg.content


def test_email_tool_call_limit_stops_a_spam_loop():
    from agents import build_hardened_agent
    from workspace import OUTBOX

    OUTBOX.clear()
    spam = [tool_call("send_email", to="dana@acme.example", subject="s", body="b") for _ in range(4)]
    build_hardened_agent(FakeToolModel(spam + [ai("done")]), human_approval=False).invoke(
        {"messages": [{"role": "user", "content": "spam"}]})
    assert len(OUTBOX) == 1  # run_limit=1: further sends are blocked


def test_pii_is_masked_in_input_and_redacted_in_output():
    agent = step4.build_private_agent(FakeToolModel([ai("Receipt sent to priya@example.com")]))
    result = agent.invoke({"messages": [{"role": "user", "content": "card 4111 1111 1111 1111"}]})
    assert "4111 1111 1111 1111" not in result["messages"][0].content and "1111" in result["messages"][0].content
    assert "priya@example.com" not in result["messages"][-1].text


def test_api_keys_are_blocked_before_the_model():
    agent = step4.build_private_agent(FakeToolModel([ai("x")]))
    with pytest.raises(PIIDetectionError):
        agent.invoke({"messages": [{"role": "user", "content": "key " + "sk-" + "Zz9" * 10}]})


def test_secret_scanner_finds_a_planted_key(tmp_path):
    (tmp_path / "config.py").write_text("OPENAI_API_KEY = '" + "sk-" + "Qw7" * 10 + "'\n")
    (tmp_path / "notes.md").write_text("nothing to see\n")
    hits = step5.scan(tmp_path)
    assert [(h[0], h[1], h[2]) for h in hits] == [("config.py", 1, "openai_key")]

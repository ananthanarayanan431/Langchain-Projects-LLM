"""Offline tests: a scripted fake model drives each agent. Run: uv run pytest"""

import pytest
from langgraph.types import Command

import tools
from llm_config.testing import FakeToolModel, ai, load_script, tool_call

s1 = load_script("01_create_agent_basics.py")
s2 = load_script("02_structured_output.py")
s3 = load_script("03_runtime_context_and_threads.py")
s4 = load_script("04_prebuilt_middleware.py")
s5 = load_script("05_human_in_the_loop_middleware.py")
s6 = load_script("06_custom_middleware.py")

CTX = tools.UserContext()


def user(text):
    return {"messages": [{"role": "user", "content": text}]}


def test_create_agent_runs_the_tool_loop():
    agent = s1.build_agent(FakeToolModel([tool_call("get_weather", city="London"), ai("11°C and rainy")]))
    result = agent.invoke(user("weather?"), context=CTX)
    assert [m.type for m in result["messages"]] == ["human", "ai", "tool", "ai"]
    assert result["messages"][2].content == "London: 11°C, rainy"


def test_structured_output_returns_a_pydantic_object():
    model = FakeToolModel([
        tool_call("get_weather", city="London"),
        tool_call("PackingAdvice", city="London", temperature="11°C", bring_umbrella=True,
                  items=["umbrella", "jacket", "boots"]),
    ])
    advice = s2.packing_advice(s2.build_agent(model), "London")
    assert isinstance(advice, s2.PackingAdvice)
    assert advice.bring_umbrella is True


def test_runtime_context_changes_tool_output_and_threads_remember():
    model = FakeToolModel([tool_call("get_weather", city="Chennai"), ai("91°F"), ai("You asked about Chennai.")])
    agent = s3.build_agent(model)
    us = tools.UserContext(units="fahrenheit")
    s3.chat(agent, "Weather in Chennai?", "t1", us)
    state = agent.get_state({"configurable": {"thread_id": "t1"}}).values
    assert "91°F" in [m for m in state["messages"] if m.type == "tool"][0].content
    s3.chat(agent, "Which city?", "t1", us)
    assert len(agent.get_state({"configurable": {"thread_id": "t1"}}).values["messages"]) == 6  # human, ai(tool call), tool, ai, human, ai


def test_pii_is_redacted_and_flaky_tool_is_retried():
    tools_before = s4._calls["n"]
    model = FakeToolModel([tool_call("flaky_exchange_rate", currency="usd"), ai("83.2 INR")])
    agent = s4.build_agent(model)
    result = agent.invoke(user("I'm sam@example.com, card 4111-1111-1111-1111. USD rate?"),
                          {"configurable": {"thread_id": "p"}}, context=CTX)
    first = result["messages"][0].text
    assert "sam@example.com" not in first and "[REDACTED_EMAIL]" in first
    assert "4111-1111-1111-1111" not in first
    assert "83.2 INR" in [m for m in result["messages"] if m.type == "tool"][0].content
    assert s4._calls["n"] - tools_before == 2  # failed once, retried once


def test_model_call_limit_stops_runaway_agents():
    model = FakeToolModel([tool_call("get_weather", city="Tokyo")] * 20)
    agent = s4.build_agent(model)
    result = agent.invoke(user("loop forever"), {"configurable": {"thread_id": "l"}}, context=CTX)
    assert sum(1 for m in result["messages"] if m.type == "ai") <= 9


def test_summarization_shrinks_long_threads():
    replies = [ai(f"answer {i}") for i in range(10)]
    agent = s4.build_agent(FakeToolModel(replies), summary_model=FakeToolModel([ai("SUMMARY: chat so far")] * 5))
    cfg = {"configurable": {"thread_id": "long"}}
    for i in range(9):
        agent.invoke(user(f"question {i}"), cfg, context=CTX)
    messages = agent.get_state(cfg).values["messages"]
    assert len(messages) < 18  # 9 turns x 2 messages would be 18 without summarization
    assert any("SUMMARY" in m.text for m in messages)


@pytest.mark.parametrize("choice,expected_outbox", [("approve", 1), ("edit", 1), ("reject", 0)])
def test_human_in_the_loop_approve_edit_reject(choice, expected_outbox):
    tools.OUTBOX.clear()
    model = FakeToolModel([tool_call("send_email", to="p@x.com", subject="Hi", body="Draft"), ai("Done.")])
    agent = s5.build_agent(model)
    cfg = {"configurable": {"thread_id": choice}}
    result = agent.invoke(user("email p"), cfg, context=CTX)
    action = result["__interrupt__"][0].value["action_requests"][0]
    assert action["name"] == "send_email" and not tools.OUTBOX  # paused BEFORE sending
    decision = s5.make_decision(action, choice, new_body="Edited body")
    agent.invoke(Command(resume={"decisions": [decision]}), cfg, context=CTX)
    assert len(tools.OUTBOX) == expected_outbox
    if choice == "edit":
        assert tools.OUTBOX[0]["body"] == "Edited body"


def test_custom_middleware_blocks_logs_and_personalises():
    s6.AUDIT_LOG.clear()
    model = FakeToolModel([
        tool_call("search_docs", query="langgraph"),
        tool_call("send_email", to="me@x.com", subject="s", body="b"),
        ai("Here is the summary; I could not send the email."),
    ])
    result = s6.build_agent(model).invoke(user("summarise and email"), context=tools.UserContext(user_name="Ravi"))
    tool_msgs = [m.content for m in result["messages"] if m.type == "tool"]
    assert "LangGraph builds agents" in tool_msgs[0]
    assert "not allowed" in tool_msgs[1]
    assert "blocked send_email" in s6.AUDIT_LOG
    assert sum(e.startswith("model call") for e in s6.AUDIT_LOG) == 3


def test_dynamic_prompt_uses_the_role():
    seen = []

    class Capture(FakeToolModel):
        def _generate(self, messages, *a, **k):
            seen.append(messages[0].content)  # the system prompt the model received
            return super()._generate(messages, *a, **k)

    agent = s6.build_agent(Capture([ai("ok"), ai("ok")]))
    agent.invoke(user("hi"), context=tools.UserContext(user_name="Mira", role="teacher"))
    agent.invoke(user("hi"), context=tools.UserContext(user_name="Ravi", role="student"))
    assert "teacher" in seen[0] and "Mira" in seen[0]
    assert "student" in seen[1]

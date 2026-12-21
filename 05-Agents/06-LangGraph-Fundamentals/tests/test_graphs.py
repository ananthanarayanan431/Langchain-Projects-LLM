"""Offline tests for every script. Run: uv run pytest"""

import pytest
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from llm_config.testing import FakeToolModel, ai, load_script, tool_call

s1 = load_script("01_state_nodes_edges.py")
s2 = load_script("02_conditional_routing_and_loops.py")
s3 = load_script("03_parallel_fan_out.py")
s4 = load_script("04_persistence_and_time_travel.py")
s5 = load_script("05_human_in_the_loop.py")
s6 = load_script("06_llm_chatbot_and_streaming.py")
s7 = load_script("07_react_agent_graph.py")


def test_reducer_appends_while_plain_keys_overwrite():
    out = s1.build_graph().invoke({"text": "  a   b  c ", "word_count": 0, "steps": []})
    assert out["text"] == "A B C"
    assert out["word_count"] == 3
    assert len(out["steps"]) == 3
    assert "clean --> count_words" in s1.build_graph().get_graph().draw_mermaid()


@pytest.mark.parametrize("ticket,team", [("refund please", "billing"), ("login error", "tech"), ("hello", "general")])
def test_router_picks_the_right_branch(ticket, team):
    assert s2.build_router().invoke({"ticket": ticket, "team": "", "reply": ""})["team"] == team


def test_loop_exits_and_recursion_limit_protects():
    loop = s2.build_loop()
    assert s2.review_score(loop.invoke({"draft": "", "revisions": []})["draft"]) >= 10
    with pytest.raises(GraphRecursionError):
        loop.invoke({"draft": "", "revisions": []}, {"recursion_limit": 2})


def test_static_and_dynamic_fan_out_merge_results():
    out = s3.build_static().invoke({"code": "x = eval(y) " * 5, "findings": []})
    assert {"style: line too long", "security: eval() is dangerous"} <= set(out["findings"])
    assert out["findings"][-1] == "summary: 2 issue(s) found"
    out = s3.build_dynamic().invoke({"questions": ["a", "bb", "ccc"], "answers": []})
    assert len(out["answers"]) == 3


def test_threads_are_isolated_and_history_is_kept():
    app = s4.build_graph()
    a, b = ({"configurable": {"thread_id": t}} for t in ("a", "b"))
    app.invoke({"items": ["apple"]}, a)
    app.invoke({"items": ["coffee"]}, a)
    app.invoke({"items": ["milk"]}, b)
    assert app.get_state(a).values == {"items": ["apple", "coffee"], "total": 6.5}
    assert app.get_state(b).values["items"] == ["milk"]
    assert len(list(app.get_state_history(a))) >= 4


def test_time_travel_fork_from_an_old_checkpoint():
    app = s4.build_graph()
    cfg = {"configurable": {"thread_id": "t"}}
    app.invoke({"items": ["apple"]}, cfg)
    app.invoke({"items": ["coffee"]}, cfg)
    first = next(s for s in app.get_state_history(cfg) if s.values.get("items") == ["apple"] and not s.next)
    app.update_state(first.config, {"items": ["bread"]}, as_node="add_item")
    assert app.get_state(cfg).values["items"] == ["apple", "bread"]


@pytest.mark.parametrize("decision,status", [
    ({"type": "approve"}, "sent to a@b.com"),
    ({"type": "edit", "body": "New text"}, "sent to a@b.com"),
    ({"type": "reject"}, "not sent"),
])
def test_interrupt_and_resume(decision, status):
    app = s5.build_graph()
    cfg = {"configurable": {"thread_id": "x"}}
    paused = app.invoke({"to": "a@b.com", "body": "", "status": ""}, cfg)
    assert paused["__interrupt__"][0].value["to"] == "a@b.com"
    assert app.get_state(cfg).next == ("approve",)
    final = app.invoke(Command(resume=decision), cfg)
    assert final["status"] == status
    if decision["type"] == "edit":
        assert final["body"] == "New text"


def test_chatbot_remembers_within_a_thread_and_streams_tokens(capsys):
    app = s6.build_graph(FakeToolModel([ai("Hi Sam!"), ai("Your name is Sam.")]))
    cfg = {"configurable": {"thread_id": "1"}}
    app.invoke({"messages": [("user", "I'm Sam")]}, cfg)
    assert s6.stream_tokens(app, "Who am I?", cfg) == "Your name is Sam."
    assert len(app.get_state(cfg).values["messages"]) == 4  # 2 user + 2 ai


def test_react_graph_loops_through_tools():
    model = FakeToolModel([tool_call("word_length", word="LangGraph"), tool_call("multiply", a=9, b=3), ai("27")])
    out = s7.build_graph(model).invoke({"messages": [("user", "q")]}, {"configurable": {"thread_id": "r"}})
    tool_results = [m.content for m in out["messages"] if m.type == "tool"]
    assert tool_results == ["9", "27.0"]
    assert out["messages"][-1].content == "27"

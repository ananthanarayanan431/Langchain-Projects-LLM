"""Offline tests: every agent gets its own scripted fake model. Run: uv run pytest"""

from knowledge import search_facts
from llm_config.testing import FakeToolModel, ai, load_script, tool_call
from router import MAX_HANDOFFS, build_router
from supervisor import build_supervisor

supervisor_script = load_script("01_supervisor_subagents_as_tools.py")
router_script = load_script("02_router_with_handoffs.py")


def test_search_facts_ranks_by_word_overlap():
    facts = search_facts("heat pump cost")
    assert facts[0].startswith("Installing an air-source heat pump")
    assert search_facts("quantum chromodynamics") == []


def test_supervisor_delegates_to_researcher_then_writer():
    researcher = FakeToolModel([tool_call("search_facts", query="heat pump efficiency"),
                                ai("- Heat pumps: COP 3-4\n- Gas boilers: 90-95%")])
    writer = FakeToolModel([ai("Heat pumps are 3-4x more efficient than gas boilers.")])
    supervisor = FakeToolModel([
        tool_call("ask_researcher", task="Compare heat pump and gas boiler efficiency"),
        tool_call("ask_writer", brief="Homeowner note. Notes: COP 3-4 vs 90-95%"),
        ai("Heat pumps are 3-4x more efficient than gas boilers."),
    ])
    counter = supervisor_script.CallCounter()
    agent = build_supervisor(supervisor, researcher_model=researcher, writer_model=writer)
    answer = supervisor_script.run(agent, "heat pump or boiler?", [counter])

    assert answer == "Heat pumps are 3-4x more efficient than gas boilers."
    assert counter.calls == 6  # 3 supervisor + 2 researcher + 1 writer: multi-agent costs more calls


def test_subagent_output_flows_back_as_a_tool_result():
    researcher = FakeToolModel([ai("- fact A")])
    supervisor = FakeToolModel([tool_call("ask_researcher", task="find A"), ai("done")])
    result = build_supervisor(supervisor, researcher_model=researcher, writer_model=FakeToolModel([])).invoke(
        {"messages": [{"role": "user", "content": "q"}]})
    assert [m.content for m in result["messages"] if m.type == "tool"] == ["- fact A"]


def test_router_sends_request_to_the_right_specialist():
    model = FakeToolModel([
        tool_call("Route", department="tech"),
        tool_call("check_service_status", service="dashboard"),
        ai("The dashboard is degraded; we're on it."),
    ])
    result = router_script.handle(build_router(model), "dashboard slow")
    assert result["department"] == "tech"
    assert result["messages"][-1].text == "The dashboard is degraded; we're on it."


def test_router_hands_off_once_then_stops():
    model = FakeToolModel([
        tool_call("Route", department="tech"),
        tool_call("transfer_to", department="billing", reason="invoice question"),
        ai("Transferring you to billing."),
        tool_call("lookup_invoice", invoice_id="INV-1002"),
        tool_call("transfer_to", department="tech", reason="ping-pong"),  # second handoff is ignored
        ai("INV-1002 is overdue (49 euros)."),
    ])
    result = router_script.handle(build_router(model), "Is INV-1002 paid?")
    assert result["department"] == "billing"
    assert result["handoffs"] == MAX_HANDOFFS
    assert result["messages"][-1].text == "INV-1002 is overdue (49 euros)."

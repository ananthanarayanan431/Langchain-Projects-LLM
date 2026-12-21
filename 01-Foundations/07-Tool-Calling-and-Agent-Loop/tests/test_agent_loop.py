"""Offline tests: a scripted fake model stands in for the LLM. Run: uv run pytest"""

from llm_config.testing import FakeToolModel, ai, load_script, tool_call
from tools import calculator, celsius_to_fahrenheit, get_weather

basics = load_script("01_tool_calling_basics.py")
loop = load_script("02_agent_loop_from_scratch.py")


def test_tools_work_and_return_errors_as_data():
    assert calculator.invoke({"expression": "(12 + 7) * 3"}) == "57"
    assert calculator.invoke({"expression": "__import__('os')"}).startswith("Error")
    assert "33°C" in get_weather.invoke({"city": "Chennai"})
    assert get_weather.invoke({"city": "Atlantis"}).startswith("Error")
    assert celsius_to_fahrenheit.invoke({"celsius": 100}) == 212.0


def test_tool_schema_comes_from_type_hints_and_docstring():
    schema = get_weather.args_schema.model_json_schema()
    assert schema["properties"]["city"]["type"] == "string"
    assert "weather" in get_weather.description.lower()


def test_single_round_trip_runs_the_requested_tool():
    model = FakeToolModel([tool_call("get_weather", city="Tokyo"), ai("Tokyo is 18°C and clear.")])
    assert basics.ask_once(model, "Weather in Tokyo?") == "Tokyo is 18°C and clear."


def test_agent_loop_chains_several_tools():
    model = FakeToolModel([
        tool_call("get_weather", city="Chennai"),
        tool_call("calculator", expression="33 - 11"),
        ai("Chennai is 22 degrees warmer."),
    ])
    assert loop.run_agent(model, "compare", verbose=False) == "Chennai is 22 degrees warmer."


def test_agent_loop_survives_unknown_tools_and_stops_at_max_steps():
    model = FakeToolModel([tool_call("does_not_exist")] * 3)
    assert loop.run_agent(model, "q", max_steps=3, verbose=False).startswith("Stopped after 3 steps")


def test_fake_model_streams_tool_calls_through_create_agent():
    from langchain.agents import create_agent

    model = FakeToolModel([tool_call("calculator", expression="6*7"), ai("It is 42")])
    agent = create_agent(model, tools=[calculator])
    chunks = list(agent.stream({"messages": [{"role": "user", "content": "6*7?"}]}, stream_mode="messages"))
    assert any(getattr(c, "tool_call_chunks", None) for c, _ in chunks)
    assert "".join(c.content for c, _ in chunks if c.type == "AIMessageChunk") == "It is 42"

"""A tiny tool-using agent to trace. Same idea as 01-Foundations/07, built with create_agent."""

from langchain.agents import create_agent
from langchain.agents.middleware import ToolErrorMiddleware
from langchain.tools import tool

FAKE_WEATHER = {"chennai": 33, "london": 11, "tokyo": 18}


@tool
def get_weather(city: str) -> str:
    """Get the current temperature in °C for a city such as 'London'."""
    temp = FAKE_WEATHER.get(city.strip().lower())
    if temp is None:
        raise ValueError(f"no weather data for {city!r}")  # raised on purpose: shows up as a tool error
    return f"{city.title()} is {temp}°C"


@tool
def subtract(a: float, b: float) -> float:
    """Return a - b. Use it for every difference calculation."""
    return a - b


def tool_error_to_message(exc: Exception, request) -> str | None:
    """Turn a ValueError from a tool into a message the model can read (and retry from)."""
    if isinstance(exc, ValueError):
        return f"Error from {request.tool_call['name']}: {exc}"
    return None  # anything else propagates and stops the run


def build_agent(model):
    return create_agent(
        model,
        tools=[get_weather, subtract],
        system_prompt="Answer weather questions with the tools. Never do maths in your head.",
        middleware=[ToolErrorMiddleware(tool_error_to_message)],
    )

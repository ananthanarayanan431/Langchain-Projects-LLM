"""Tools shared by the scripts in this folder. All offline, with fake data."""

from dataclasses import dataclass

from langchain.tools import ToolRuntime, tool

FAKE_WEATHER = {"chennai": (33, "humid"), "london": (11, "rainy"), "tokyo": (18, "clear")}
OUTBOX: list[dict] = []  # "sent" emails land here so you can inspect them


@dataclass
class UserContext:
    """Per-run data your app passes in (who is asking, their settings).

    It is NOT shown to the model unless a tool or middleware uses it. Put things like
    user ids, permissions and DB connections here instead of in the prompt.
    """

    user_name: str = "Learner"
    units: str = "celsius"  # or "fahrenheit"
    role: str = "student"   # used by the dynamic prompt in 06_custom_middleware.py


@tool
def get_weather(city: str, runtime: ToolRuntime[UserContext]) -> str:
    """Get the current weather for a city, e.g. 'London'."""
    found = FAKE_WEATHER.get(city.strip().lower())
    if found is None:
        return f"Error: unknown city '{city}'. Known: {', '.join(FAKE_WEATHER)}"
    temp_c, condition = found
    # `runtime` is injected by LangChain and hidden from the model's tool schema.
    units = runtime.context.units if runtime.context else "celsius"
    temp = f"{round(temp_c * 9 / 5 + 32)}°F" if units == "fahrenheit" else f"{temp_c}°C"
    return f"{city.title()}: {temp}, {condition}"


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email. This has real-world side effects, so it should need approval."""
    OUTBOX.append({"to": to, "subject": subject, "body": body})
    return f"Email sent to {to}"


@tool
def search_docs(query: str) -> str:
    """Search the course notes for a topic."""
    notes = {
        "langgraph": "LangGraph builds agents as graphs with state, nodes and edges.",
        "middleware": "Middleware hooks into the agent loop before/after model and tool calls.",
        "rag": "RAG retrieves relevant documents and adds them to the prompt.",
    }
    hits = [text for key, text in notes.items() if key in query.lower()]
    return "\n".join(hits) or "No notes found."

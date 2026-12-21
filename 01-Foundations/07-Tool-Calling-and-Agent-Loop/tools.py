"""Three small tools shared by the scripts in this folder.

A tool is just a Python function with:
  * type hints   -> become the JSON schema the model fills in
  * a docstring  -> becomes the description the model reads to decide WHEN to use it
Good descriptions matter more than clever code: the model only sees the schema.
"""

import ast
import operator

from langchain.tools import tool

# Made-up data so the examples run offline and give predictable answers.
FAKE_WEATHER = {
    "chennai": {"temp_c": 33, "condition": "humid and sunny"},
    "london": {"temp_c": 11, "condition": "light rain"},
    "tokyo": {"temp_c": 18, "condition": "clear"},
}

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    """Evaluate +, -, *, /, ** on numbers only. Never use eval() on model output."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / ** are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression such as '(12 + 7) * 3'. Use for ANY maths."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval").body))
    except Exception as exc:  # return the error as data so the model can fix its input
        return f"Error: {exc}"


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city. Input is a city name like 'London'."""
    data = FAKE_WEATHER.get(city.strip().lower())
    if data is None:
        return f"Error: no weather data for '{city}'. Known cities: {', '.join(FAKE_WEATHER)}"
    return f"{city.title()}: {data['temp_c']}°C, {data['condition']}"


@tool
def celsius_to_fahrenheit(celsius: float) -> float:
    """Convert a temperature from Celsius to Fahrenheit."""
    return round(celsius * 9 / 5 + 32, 1)


ALL_TOOLS = [calculator, get_weather, celsius_to_fahrenheit]

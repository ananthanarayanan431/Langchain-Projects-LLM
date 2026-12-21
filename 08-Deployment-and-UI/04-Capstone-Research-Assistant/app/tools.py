"""The agent's tools. (Tool design taught in 01-Foundations/07-Tool-Calling-and-Agent-Loop.)

Risk classes, decided BEFORE the agent ever sees a tool:
  search_knowledge_base, calculator   -> read-only, run freely
  remember_preference                 -> writes only the user's own preferences, runs freely
  save_note                           -> side effect, pauses for human approval (see agent.py)
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from datetime import datetime, timezone

from langchain.tools import ToolRuntime, tool

from app.knowledge import KnowledgeBase


@dataclass
class UserContext:
    """Per-request context passed to the agent (not chosen by the model)."""

    user_id: str = "demo-user"


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / % ** are allowed")


def make_tools(kb: KnowledgeBase, search_k: int = 4) -> list:
    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the course knowledge base (RAG, agents, MCP, evaluation, guardrails).

        Returns passages, each starting with its citation id in square brackets,
        e.g. [rag-fundamentals.md#2]. Cite those ids in your answer.
        """
        hits = kb.search(query, k=search_k)
        if not hits:
            return "No relevant passages found."
        return "\n\n".join(f"[{h.chunk_id}] ({h.section})\n{h.text}" for h in hits)

    @tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression such as '(120 * 0.18) + 40'. Use it for ANY maths."""
        try:
            result = _safe_eval(ast.parse(expression, mode="eval").body)
            return f"{result:.10g}"  # 0.1 + 0.2 -> "0.3", not "0.30000000000000004"
        except Exception as exc:  # errors are data the model can act on
            return f"Error: {exc}"

    @tool
    def save_note(title: str, body: str, runtime: ToolRuntime[UserContext]) -> str:
        """Save a note for the user. Requires human approval before it runs."""
        user_id = runtime.context.user_id if runtime.context else "demo-user"
        key = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{title[:40]}"
        runtime.store.put(("notes", user_id), key, {"title": title, "body": body})
        return f"Saved note '{title}'."

    @tool
    def remember_preference(preference: str, runtime: ToolRuntime[UserContext]) -> str:
        """Remember a lasting preference the user states, e.g. 'prefers short answers with bullet points'."""
        user_id = runtime.context.user_id if runtime.context else "demo-user"
        runtime.store.put(("preferences", user_id), preference[:60], {"preference": preference})
        return f"I'll remember: {preference}"

    return [search_knowledge_base, calculator, save_note, remember_preference]

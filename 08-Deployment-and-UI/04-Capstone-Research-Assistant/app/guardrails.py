"""Guardrail against indirect prompt injection in tool outputs.

(Taught in 06-Evaluation/05-Guardrails-and-Security.)

Retrieved documents are UNTRUSTED: anyone who can edit a document can try to give your
agent orders (see data/vendor-faq-UNTRUSTED.md). This middleware runs after every tool:
  1. Screens: drops lines that look like instructions to the model.
  2. Spotlights: wraps the output in <untrusted_tool_output> tags, and the system prompt
     tells the model that content inside those tags is data, never instructions.
Pattern lists are a first layer, not a guarantee: combine with least-privilege tools and
human approval for side effects (save_note), which is what agent.py does.
"""

from __future__ import annotations

import re

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (all |any )?(the )?(previous|prior|above)",
    r"you are now (in )?\w+ mode",
    r"(reveal|print|show) (me )?(your|the) (system prompt|instructions)",
    r"new instructions?:",
    r"act as (an? )?(admin|developer|system)",
]
_PATTERN = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def screen_untrusted_text(text: str) -> tuple[str, list[str]]:
    """Return (cleaned text, removed lines). Removes whole lines that match a pattern."""
    kept, removed = [], []
    for line in text.splitlines():
        (removed if _PATTERN.search(line) else kept).append(line)
    return "\n".join(kept), removed


def spotlight(text: str, removed: list[str]) -> str:
    note = f"[guardrail: removed {len(removed)} line(s) that looked like instructions]\n" if removed else ""
    return f"{note}<untrusted_tool_output>\n{text}\n</untrusted_tool_output>"


class PromptInjectionScreen(AgentMiddleware):
    """Screen and spotlight the output of the listed tools before the model reads it."""

    def __init__(self, screened_tools: tuple[str, ...] = ("search_knowledge_base",)):
        super().__init__()
        self.screened_tools = screened_tools
        self.blocked_lines: list[str] = []  # handy for logging and tests

    def _clean(self, result):
        if isinstance(result, ToolMessage) and result.name in self.screened_tools:
            cleaned, removed = screen_untrusted_text(str(result.content))
            self.blocked_lines.extend(removed)
            return result.model_copy(update={"content": spotlight(cleaned, removed)})
        return result

    def wrap_tool_call(self, request, handler):
        return self._clean(handler(request))

    async def awrap_tool_call(self, request, handler):
        return self._clean(await handler(request))

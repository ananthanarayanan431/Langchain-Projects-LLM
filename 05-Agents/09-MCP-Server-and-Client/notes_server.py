"""An MCP server that exposes notes and tasks to ANY MCP client.

MCP servers offer three kinds of things:
  tools      actions the model can call            (add_task, search_notes, ...)
  resources  read-only data the client can load    (tasks://open, notes://{id})
  prompts    reusable prompt templates             (weekly_review)

Write it once and Claude Desktop, Claude Code, IDEs and your own LangChain agent
can all use it. Run it directly (stdio):  uv run notes_server.py

Least privilege: set NOTES_READ_ONLY=1 and the write tools are never registered,
so no client (or prompt-injected model) can change your data.
IMPORTANT for stdio servers: never print() to stdout. stdout carries the protocol.
"""

import json
import os

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from notes_store import NotesStore

READ_ONLY = os.environ.get("NOTES_READ_ONLY") == "1"

mcp = FastMCP(
    "notes",
    instructions="Personal notes and to-do tasks. Dates use YYYY-MM-DD.",
    log_level="WARNING",  # logs go to stderr; keep them quiet
)
store = NotesStore()


# --- read-only tools (always available) -------------------------------------
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def list_tasks(include_done: bool = False) -> list[dict]:
    """List to-do tasks. Completed tasks are hidden unless include_done is true."""
    return store.list_tasks(include_done)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def search_notes(query: str) -> list[dict]:
    """Find notes whose title or body contains ALL the words in the query."""
    return store.search_notes(query)


# --- write tools (left out in read-only mode) ------------------------------
if not READ_ONLY:

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def add_task(title: str, due: str | None = None, priority: str = "normal") -> dict:
        """Create a to-do task. `due` is an optional YYYY-MM-DD date; priority is low, normal or high."""
        return store.add_task(title, due, priority)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, idempotentHint=True))
    def complete_task(task_id: int) -> dict:
        """Mark the task with this id as done."""
        return store.complete_task(task_id)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def add_note(title: str, body: str) -> dict:
        """Save a note with a short title and a free-text body."""
        return store.add_note(title, body)


# --- resources ----------------------------------------------------------------
@mcp.resource("tasks://open", mime_type="application/json")
def open_tasks() -> str:
    """All tasks that are not done yet, as JSON."""
    return json.dumps(store.list_tasks(), indent=2)


@mcp.resource("notes://{note_id}", mime_type="application/json")
def note_by_id(note_id: str) -> str:
    """One note, addressed by id, e.g. notes://3."""
    return json.dumps(store.get_note(int(note_id)), indent=2)


# --- prompts -----------------------------------------------------------------
@mcp.prompt()
def weekly_review(focus: str = "everything") -> str:
    """Review open tasks and plan the week."""
    return (
        f"Do my weekly review, focusing on {focus}. First call list_tasks, then search my notes for "
        "anything related. Group tasks by priority, flag overdue ones, and suggest the 3 most "
        "important things to do this week. Be brief."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")

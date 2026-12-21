"""Offline tests: the store, the server in-process, and a real stdio round trip. Run: uv run pytest"""

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

from llm_config.testing import FakeToolModel, ai, load_script, tool_call
from mcp_client import make_client
from notes_store import NotesStore

agent_script = load_script("02_agent_with_mcp_tools.py")
prompts_script = load_script("03_prompts_and_read_only.py")


def test_store_tasks_and_notes(tmp_path):
    store = NotesStore(tmp_path / "db.json")
    task = store.add_task("Write report", due="2027-01-10", priority="high")
    store.add_task("Buy milk")
    store.complete_task(task["id"])
    assert [t["title"] for t in store.list_tasks()] == ["Buy milk"]
    assert len(store.list_tasks(include_done=True)) == 2

    note = store.add_note("Passport", "Photo booth on Main Street")
    assert store.search_notes("main photo") == [note]
    assert store.search_notes("airport") == []
    assert store.get_note(note["id"])["title"] == "Passport"


def test_store_validates_input(tmp_path):
    store = NotesStore(tmp_path / "db.json")
    with pytest.raises(ValueError):
        store.add_task("x", priority="urgent")
    with pytest.raises(ValueError):
        store.add_task("x", due="next friday")
    with pytest.raises(ValueError):
        store.complete_task(99)


def test_server_registers_tools_resources_and_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTES_DB", str(tmp_path / "db.json"))
    server = load_script("notes_server.py")  # loaded in-process: no subprocess, no LLM

    async def check():
        tools = {t.name: t for t in await server.mcp.list_tools()}
        assert set(tools) == {"list_tasks", "search_notes", "add_task", "complete_task", "add_note"}
        assert tools["list_tasks"].annotations.readOnlyHint is True
        await server.mcp.call_tool("add_task", {"title": "Ship it", "priority": "high"})
        contents = list(await server.mcp.read_resource("tasks://open"))
        assert json.loads(contents[0].content)[0]["title"] == "Ship it"
        prompt = await server.mcp.get_prompt("weekly_review", {"focus": "work"})
        assert "list_tasks" in prompt.messages[0].content.text

    asyncio.run(check())


def test_stdio_round_trip_through_langchain_adapters(tmp_path):
    client = make_client(db_path=tmp_path / "db.json")

    async def check():
        tools = {t.name: t for t in await client.get_tools()}
        await tools["add_task"].ainvoke({"title": "Renew passport", "due": "2027-01-15"})
        listed = await tools["list_tasks"].ainvoke({})
        assert "Renew passport" in str(listed)
        blobs = await client.get_resources("notes", uris="tasks://open")
        assert "Renew passport" in blobs[0].as_string()
        messages = await client.get_prompt("notes", "weekly_review")
        assert "weekly review" in messages[0].content.lower()

    asyncio.run(check())


def test_read_only_mode_removes_write_tools(tmp_path):
    names = asyncio.run(prompts_script.tool_names(make_client(tmp_path / "db.json", read_only=True)))
    assert names == ["list_tasks", "search_notes"]


def test_agent_uses_mcp_tools(tmp_path):
    model = FakeToolModel([
        tool_call("add_task", title="Renew passport", due="2027-01-15", priority="high"),
        tool_call("list_tasks"),
        ai("You have 1 open task: Renew passport."),
    ])
    answer = asyncio.run(agent_script.run(model, make_client(tmp_path / "db.json"), "add it"))
    assert answer == "You have 1 open task: Renew passport."
    assert NotesStore(tmp_path / "db.json").list_tasks()[0]["priority"] == "high"

"""Plain-Python storage for notes and tasks, kept in one JSON file.

Kept separate from the MCP layer on purpose: the business logic is ordinary,
testable Python, and `notes_server.py` only *exposes* it over MCP.
"""

import json
import os
from datetime import date
from pathlib import Path

DEFAULT_DB = Path(__file__).parent / "data" / "notes.json"


class NotesStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or os.environ.get("NOTES_DB") or DEFAULT_DB)

    # --- persistence -------------------------------------------------------
    def _load(self) -> dict:
        if not self.path.exists():
            return {"next_id": 1, "tasks": [], "notes": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _new_id(self, data: dict) -> int:
        data["next_id"] += 1
        return data["next_id"] - 1

    # --- tasks -------------------------------------------------------------
    def add_task(self, title: str, due: str | None = None, priority: str = "normal") -> dict:
        if priority not in {"low", "normal", "high"}:
            raise ValueError("priority must be low, normal or high")
        if due:
            date.fromisoformat(due)  # raises ValueError for anything but YYYY-MM-DD
        data = self._load()
        task = {"id": self._new_id(data), "title": title, "due": due, "priority": priority, "done": False}
        data["tasks"].append(task)
        self._save(data)
        return task

    def list_tasks(self, include_done: bool = False) -> list[dict]:
        tasks = self._load()["tasks"]
        return [t for t in tasks if include_done or not t["done"]]

    def complete_task(self, task_id: int) -> dict:
        data = self._load()
        for task in data["tasks"]:
            if task["id"] == task_id:
                task["done"] = True
                self._save(data)
                return task
        raise ValueError(f"no task with id {task_id}")

    # --- notes -------------------------------------------------------------
    def add_note(self, title: str, body: str) -> dict:
        data = self._load()
        note = {"id": self._new_id(data), "title": title, "body": body}
        data["notes"].append(note)
        self._save(data)
        return note

    def get_note(self, note_id: int) -> dict:
        for note in self._load()["notes"]:
            if note["id"] == note_id:
                return note
        raise ValueError(f"no note with id {note_id}")

    def search_notes(self, query: str) -> list[dict]:
        words = query.lower().split()
        return [n for n in self._load()["notes"]
                if all(w in (n["title"] + " " + n["body"]).lower() for w in words)]

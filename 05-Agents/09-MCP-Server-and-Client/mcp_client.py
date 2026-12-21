"""How a client connects to our server. Shared by the scripts and the tests."""

import os
import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient

SERVER = Path(__file__).parent / "notes_server.py"


def notes_connection(db_path: str | Path | None = None, read_only: bool = False) -> dict:
    """A stdio connection: the client starts the server as a subprocess and talks over stdin/stdout.

    For a remote server you would use {"transport": "streamable_http", "url": "https://..."} instead.
    The subprocess only gets the environment variables we pass, which is least privilege for secrets too.
    """
    env = {"PATH": os.environ.get("PATH", "")}
    if db_path:
        env["NOTES_DB"] = str(db_path)
    if read_only:
        env["NOTES_READ_ONLY"] = "1"
    return {"transport": "stdio", "command": sys.executable, "args": [str(SERVER)], "env": env}


def make_client(db_path: str | Path | None = None, read_only: bool = False) -> MultiServerMCPClient:
    return MultiServerMCPClient({"notes": notes_connection(db_path, read_only)})

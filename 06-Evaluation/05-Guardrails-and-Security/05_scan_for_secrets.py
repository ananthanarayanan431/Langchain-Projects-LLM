"""Step 5: secrets hygiene: scan a folder for API keys before you commit.

True story from THIS repo: real Pinecone and OpenAI keys were once hardcoded in scripts and
printed in notebook outputs, then pushed to a public GitHub repo. They had to be redacted
and rotated. Redacting is not enough, because the keys stay in git history forever. So:
  1. keep keys in .env (git-ignored), never in code or notebook output
  2. scan before every commit (this script, or tools like gitleaks / GitHub push protection)
  3. if a key leaks: ROTATE it at the provider first, then clean up

Run:  uv run 05_scan_for_secrets.py              # scans the whole repo
      uv run 05_scan_for_secrets.py path/to/dir
"""

import sys
from pathlib import Path

from guards import find_secrets

SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"}
TEXT_SUFFIXES = {".py", ".ipynb", ".md", ".txt", ".toml", ".json", ".jsonl", ".yml", ".yaml", ".env", ".cfg", ".ini"}


def scan(root: Path) -> list[tuple[str, int, str, str]]:
    hits = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts) or not path.is_file():
            continue
        if path.suffix not in TEXT_SUFFIXES and path.name != ".env":
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            for kind, masked in find_secrets(line):
                hits.append((str(path.relative_to(root)), lineno, kind, masked))
    return hits


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2])
    hits = scan(root)
    for file, lineno, kind, masked in hits:
        print(f"{file}:{lineno}: {kind} {masked}")
    print(f"\n{len(hits)} possible secret(s) in {root}" if hits else f"No secrets found in {root} ✓")
    sys.exit(1 if hits else 0)  # non-zero exit fails a pre-commit hook or CI step


if __name__ == "__main__":
    main()

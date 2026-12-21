"""Live evals: run the golden set against the REAL model and embeddings from .env.

    uv run python -m evals.run_evals              # fails (exit 1) below 80% pass rate
    uv run python -m evals.run_evals --min 1.0

This calls your model provider (about 2 model calls per case), so it costs a little.
Re-run it whenever you change the prompt, the model, chunking or the tools.
"""

from __future__ import annotations

import argparse
import sys

from llm_config import get_chat_model, get_embeddings

from app.agent import build_agent
from app.config import Settings
from app.knowledge import KnowledgeBase
from app.service import ChatService
from evals.harness import load_cases, run_case


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min", type=float, default=0.8, help="minimum pass rate (0-1)")
    args = parser.parse_args()

    settings = Settings()
    kb = KnowledgeBase.load_or_build(settings.data_dir, settings.index_path, get_embeddings())
    service = ChatService(build_agent(get_chat_model(), kb, settings), settings)

    cases = load_cases()
    results = [run_case(service, case) for case in cases]
    for r in results:
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.case_id:<14} tools={r.tools_called} cited={r.cited_ids}")
        for failure in r.failures:
            print(f"        - {failure}")
    rate = sum(r.passed for r in results) / len(results)
    print(f"\nPass rate: {rate:.0%} ({sum(r.passed for r in results)}/{len(results)}), required {args.min:.0%}")
    return 0 if rate >= args.min else 1


if __name__ == "__main__":
    sys.exit(main())

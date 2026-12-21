"""Summarise a JSONL trace file: cost per run, slowest steps and error rate.

Run:  uv run report.py traces/trace.jsonl
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def load(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def summarise(records: list[dict]) -> dict:
    runs: dict[str, dict] = defaultdict(lambda: {"llm_calls": 0, "tool_calls": 0, "tokens": 0,
                                                  "cost_usd": 0.0, "latency_ms": 0.0, "errors": 0})
    for r in records:
        run = runs[r["trace_id"]]
        run["llm_calls" if r["kind"] == "llm" else "tool_calls"] += 1
        run["tokens"] += r.get("input_tokens", 0) + r.get("output_tokens", 0)
        run["cost_usd"] += r.get("cost_usd") or 0.0
        run["latency_ms"] += r["latency_ms"]
        run["errors"] += bool(r.get("error"))

    slowest = sorted(records, key=lambda r: r["latency_ms"], reverse=True)[:3]
    errors = sum(bool(r.get("error")) for r in records)
    return {
        "runs": dict(runs),
        "total_cost_usd": round(sum(r["cost_usd"] for r in runs.values()), 6),
        "total_tokens": sum(r["tokens"] for r in runs.values()),
        "error_rate": round(errors / len(records), 3) if records else 0.0,
        "slowest_steps": [(r["kind"], r["name"], r["latency_ms"]) for r in slowest],
    }


def print_report(summary: dict) -> None:
    print(f"{'trace_id':38} {'llm':>4} {'tools':>5} {'tokens':>7} {'cost $':>10} {'ms':>9} {'errors':>6}")
    for trace_id, r in summary["runs"].items():
        print(f"{trace_id:38} {r['llm_calls']:>4} {r['tool_calls']:>5} {r['tokens']:>7} "
              f"{r['cost_usd']:>10.6f} {r['latency_ms']:>9.1f} {r['errors']:>6}")
    print(f"\nTotal cost: ${summary['total_cost_usd']:.6f}   tokens: {summary['total_tokens']}"
          f"   error rate: {summary['error_rate']:.1%}")
    print("Slowest steps:", *(f"  {k} {n}: {ms} ms" for k, n, ms in summary["slowest_steps"]), sep="\n")


if __name__ == "__main__":
    print_report(summarise(load(sys.argv[1] if len(sys.argv) > 1 else "traces/trace.jsonl")))

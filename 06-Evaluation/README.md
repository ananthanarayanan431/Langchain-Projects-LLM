# Stage 06 · Evaluation, Observability & Safety

If you can't measure it, you can't improve it, and you can't ship it safely. This stage covers measuring quality, seeing inside every run, and defending against attacks.

## Learning goals
- Evaluate RAG pipelines (faithfulness, relevancy, context precision)
- Unit-test LLM outputs and build golden datasets
- Trace every model and tool call with latency, tokens and cost
- Evaluate **agents**: final answers, tool trajectories, LLM-as-judge, CI regression gates
- Defend against prompt injection and the rest of the OWASP Top 10 for LLM apps

## Projects, in order
| # | Project | You'll learn | Env |
|---|---------|--------------|-----|
| 01 | [RAGAS](01-RAGAS) | RAG metrics on a LlamaIndex pipeline | root (`--extra eval`) |
| 02 | [DeepEval](02-DeepEval) | Pytest-style LLM unit tests | root (`--extra eval`) |
| 03 | [Tracing & Observability](03-Tracing-and-Observability) | A local JSONL tracer with no account needed, LangSmith, Langfuse, OpenTelemetry | own |
| 04 | [Agent Evals](04-Agent-Evals) | Golden sets, trajectory match, LLM-as-judge, a CI pass-rate gate | own |
| 05 | [Guardrails & Security](05-Guardrails-and-Security) | Indirect prompt injection (attack + defenses), PII, least privilege, secrets hygiene | own |

## Ready to move on when you can…
- [ ] block a release when an eval's pass rate drops
- [ ] find the slowest and most expensive step of an agent run from its trace
- [ ] explain indirect prompt injection and three layers of defense against it

**← Previous** [Stage 05](../05-Agents) · **Next →** [Stage 07 · Fine-Tuning](../07-Fine-Tuning)

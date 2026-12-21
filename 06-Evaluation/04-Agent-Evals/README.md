# Agent Evals

> **Stage 06 · Evaluation** · ~2 hours · Prerequisites: [05 · LangChain Agents and Middleware](../../05-Agents/07-LangChain-Agents-and-Middleware), [02 · DeepEval](../02-DeepEval)

## What you'll learn
- How to build a **golden dataset** for an agent: question, facts the answer must contain, and the tools it should call.
- **Final-answer checks**: exact match, contains-all, must-not-contain.
- **Trajectory checks**: did the agent take the right path? Four modes: `strict`, `unordered`, `subset`, `superset`.
- **LLM-as-judge** with a rubric and structured scores, and how to **calibrate** a judge against human labels before trusting it.
- A **CI regression gate** that fails the build when the pass rate drops, run offline by replaying recorded model turns.
- (Optional) the same evals as a **LangSmith experiment**.

## Why it matters
RAG evals (RAGAS, DeepEval) check one answer. An agent can reach a correct answer the wrong way, for example by skipping the refund-policy check and guessing, and be right only by luck. Trajectory evals catch that. Without a regression suite, every prompt or model change is a gamble: "it looked fine when I tried it" isn't engineering.

## How it works
```
golden/dataset.jsonl ─► agent ─► messages ─┬─► answer checks      (contains / exact / must-not)
                                           ├─► trajectory check   (strict | unordered | subset | superset)
                                           └─► LLM judge (rubric) ─► calibrated against golden/judge_calibration.jsonl
                                                         │
                       pass rate ≥ threshold? ──► CI green / red
```
| Mode | Passes when | Use for |
|------|-------------|---------|
| `strict` | same tools, same order | fixed workflows |
| `unordered` | same tools and counts, any order | independent lookups |
| `subset` | no tool outside the expected list | forbidding risky or surprise tools |
| `superset` | every expected tool was called, extras OK | must-do steps (always check policy) |

**Record → replay.** `01_run_evals.py --record` saves what the live model said (`golden/recorded_responses.json`). `pytest` replays those turns with a fake model through the *real* agent, tools and evaluators. That's free and deterministic, so it runs on every pull request. Set `RUN_LIVE_EVALS=1` to grade the live model instead (nightly in CI).

**Judge caveats.** LLM judges favor longer answers (verbosity bias), the first option shown (position bias) and their own model family (self-preference). Mitigations used here: score *content not style* in the rubric, have the judge write its reasoning *before* the scores, use a strict pass rule (`correctness ≥ 4 and grounded`), and measure judge–human agreement on labelled rows (`02_llm_as_judge.py`). Prefer a judge from a different model family than the agent.

## Run it
```bash
cd 06-Evaluation/04-Agent-Evals
uv run pytest                        # offline: evaluator unit tests + replayed regression suite
uv run 01_run_evals.py               # live: grade the model from LLM_MODEL in the root .env
uv run 01_run_evals.py --record      # ...and refresh the recorded cassette
uv run 02_llm_as_judge.py            # judge-human agreement on the calibration set
uv run 03_langsmith_evaluate.py      # optional, needs LANGSMITH_API_KEY
RUN_LIVE_EVALS=1 uv run pytest tests/test_regression.py   # the nightly CI gate, locally
```

## Files
| File | What it shows |
|------|---------------|
| `agent.py` | The agent under test: a support agent with `lookup_order`, `get_refund_policy`, `create_ticket` |
| `golden/dataset.jsonl` | 6 golden cases: expected facts, forbidden phrases, expected tools and trajectory mode |
| `golden/recorded_responses.json` | Recorded model turns (the "cassette") replayed in CI. The bundled one is a hand-written example; re-record it with `--record` |
| `golden/judge_calibration.jsonl` | Human-labelled answers, including verbose-but-wrong and terse-but-right traps for the judge |
| `evaluators.py` | Answer checks, `trajectory_match`, `JudgeScore` rubric and `llm_judge` |
| `cassette.py` | Record and replay model turns |
| `01_run_evals.py` / `02_llm_as_judge.py` / `03_langsmith_evaluate.py` | Live evals, judge calibration, LangSmith experiment |
| `tests/test_evaluators.py` | Unit tests for every evaluator (an eval with a bug is worse than no eval) |
| `tests/test_regression.py` | The CI gate: one test per case plus a pass-rate threshold (`EVAL_PASS_THRESHOLD`, default 0.8) |
| `ci/agent-evals.yml` | Sample GitHub Actions workflow: replay on PRs, live evals nightly |

## Exercises
1. Add a golden case where the customer asks about **two** orders in one message. Which trajectory mode fits?
2. Change the system prompt to stop mentioning `get_refund_policy`, re-run `01_run_evals.py`, and watch the trajectory check catch it.
3. Swap the judge to a different provider (`LLM_MODEL=anthropic:...`) and compare agreement scores. Is one judge stricter?
4. Add a `latency_ms` and `total_tokens` budget to `score_case` so a correct-but-expensive run fails.
5. Turn three real traces from [03 · Tracing](../03-Tracing-and-Observability) into new golden cases.

## Further reading
- [LangChain: Evaluate agents (trajectory evals)](https://docs.langchain.com/langsmith/trajectory-evals)
- [LangSmith: Evaluation concepts](https://docs.langchain.com/langsmith/evaluation-concepts)
- [Judging LLM-as-a-Judge (Zheng et al., 2023): position, verbosity and self-enhancement bias](https://arxiv.org/abs/2306.05685)
- [Hamel Husain: Your AI product needs evals](https://hamel.dev/blog/posts/evals/)

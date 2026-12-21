# Structured Output

> **Stage 01 · Foundations** · ~1 hour · Prerequisite: [04 · LCEL](../04-LangChain-Expression-Language)

## What you'll learn
- How to get **typed, validated Python objects** from an LLM with `model.with_structured_output(Schema)`.
- How to design schemas: **field descriptions are prompts**, `Literal`/`Enum` limit choices, `Optional` prevents made-up values, nested models and lists.
- How to **validate business rules** in code and let the model **retry** with the error message.
- How agents return structured results with `create_agent(response_format=...)`, and the difference between **ToolStrategy** and **ProviderStrategy**.

## Why it matters
Free text is fine for chat, but real applications need data: rows for a database, arguments for an API, fields for a UI. Asking for JSON in the prompt breaks often. Structured output uses the model's tool-calling or native JSON-schema mode, so the reply always parses into your schema. That makes LLMs reliable building blocks, and it's the same mechanism tool calling uses ([07](../07-Tool-Calling-and-Agent-Loop)).

## How it works
```
Pydantic schema ──► JSON schema sent with the prompt ──► model fills it in
                                                          │
            your object ◄── Pydantic validation ◄─────────┘
                 ▲                 │ fails?
                 └── retry with ───┘ the validation error as feedback
```
- **Schema design** (`schemas.py`): `JobPost` uses `Literal` (seniority), `Enum` (work mode), `Optional` (salary, location), a nested `SalaryRange` and `list[str]`. `Invoice` has a `model_validator` that checks the arithmetic, because models are bad at maths.
- **Retry loop**: `include_raw=True` returns `{"raw", "parsed", "parsing_error"}` instead of raising, so you can send the error back to the model and ask again.
- **Agents**: `ToolStrategy` adds your schema as a final "tool" and works with any tool-calling model. `ProviderStrategy` uses the provider's native structured-output mode for stricter guarantees on supported models.

## Run it
```bash
cd 01-Foundations/06-Structured-Output
uv run 01_structured_output_basics.py    # messy job posts -> JobPost objects
uv run 02_validation_and_retry.py        # invoice extraction with validation + self-correction
uv run 03_agent_response_format.py       # an agent that uses a tool, then returns a typed report
uv run pytest                            # offline tests, no API key needed
```
The model comes from `LLM_MODEL` in the repo-root `.env` (default `openai:gpt-5-mini`). Any provider that supports tool calling works.

## Files
| File | What it shows |
|------|---------------|
| `schemas.py` | Schema design: descriptions, `Literal`, `Enum`, `Optional`, nested models, validators |
| `data/` | Messy sample inputs: three job adverts and an invoice |
| `01_structured_output_basics.py` | `with_structured_output`, one object vs a list of objects |
| `02_validation_and_retry.py` | `include_raw=True` + feeding validation errors back to the model |
| `03_agent_response_format.py` | `create_agent(response_format=ToolStrategy(...))` |
| `tests/` | Offline tests using a scripted fake model (`llm_config.testing.FakeToolModel`) |

## Exercises
1. Remove the `description` from `SalaryRange.min_amount` and run step 1 again. Does "45-60 LPA" still become `4500000`?
2. Make `salary` required (drop `Optional`). What does the model invent for the post with no disclosed pay? This is why `Optional` matters.
3. Add a `remote_friendly: bool` field and a validator that forbids `location` when `work_mode` is `remote`.
4. Write a schema for your own documents (a resume, a bank statement, a meeting note) and extract three samples.
5. In step 3, switch to `ProviderStrategy(StockReport)` and compare providers. Which ones support it?

## Next
➡️ [07 · Tool Calling and the Agent Loop](../07-Tool-Calling-and-Agent-Loop): the same schema mechanism, but now the model asks *your code* to do things.

## Further reading
- [LangChain: Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)
- [LangChain: Models, structured output](https://docs.langchain.com/oss/python/langchain/models#structured-output)
- [Pydantic: Models and validators](https://docs.pydantic.dev/latest/concepts/validators/)

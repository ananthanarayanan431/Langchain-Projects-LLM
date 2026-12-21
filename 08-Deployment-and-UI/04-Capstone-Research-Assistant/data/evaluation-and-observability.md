# Evaluation and Observability

## Golden datasets
An evaluation set is a list of realistic questions with the expected outcome for each: facts the answer
must contain, tools the agent should call, and sources it should cite. Start with 20 to 50 cases taken
from real usage and grow it every time you find a failure.

## What to measure
Measure the final answer (correctness, groundedness), the trajectory (did the agent call the right tools
in a sensible order) and the cost (tokens and latency). LLM-as-a-judge can grade open-ended answers but
must itself be checked against human labels.

## Regression testing
Run the evaluation set in continuous integration. Recorded conversations can be replayed with a scripted
model so a code change that breaks a working flow fails the build without paying for API calls.

## Tracing
Record every model call and tool call with inputs, outputs, token counts and latency. Tools such as
LangSmith, Langfuse and OpenTelemetry collect traces; a JSON Lines file is enough to start.

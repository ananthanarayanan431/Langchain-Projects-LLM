# Agents and Tool Calling

## The agent loop
An agent is a loop: call the model with a list of tools, run any tools it requests, append the results,
and repeat until the model answers without requesting a tool. The model never executes code itself; it
emits a structured request that the application decides whether to run.

## Safety limits
Every agent needs a maximum number of steps and a spending limit. Tools should return errors as data,
for example "Error: city not found", so the model can recover instead of the loop crashing.

## Human in the loop
Tools are classified by risk. Read-only tools run freely. Tools with side effects, such as sending an
email or writing a file, pause for human approval. The reviewer can approve, edit or reject the call.

## Memory
Short-term memory is the conversation thread, saved by a checkpointer so a conversation can resume.
Long-term memory is a store of facts that outlives a single thread, such as a user's preferences.
Old turns can be summarized so long conversations stay inside the context window.

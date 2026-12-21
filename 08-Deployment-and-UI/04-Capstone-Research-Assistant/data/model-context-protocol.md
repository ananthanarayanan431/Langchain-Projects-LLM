# Model Context Protocol (MCP)

## Purpose
The Model Context Protocol is an open standard for connecting AI applications to tools and data.
A tool written once as an MCP server can be used by any MCP client, instead of writing one integration
per application.

## Building blocks
An MCP server exposes three kinds of capability: tools (actions the model can call), resources
(read-only data the client can load) and prompts (reusable prompt templates). Servers communicate over
standard input/output for local use or over HTTP for remote use.

## Security
Treat a third-party MCP server as untrusted code with access to your data. Review what it does, give it
the least privilege it needs, and require approval for tools that change anything.

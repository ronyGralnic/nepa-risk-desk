# 2. LangGraph planner-executor with a human-approval interrupt

- Status: accepted
- Date: 2026-12-05

## Context and problem statement
The risk memo needs several research steps, must stop for a human before anything is final,
and must survive a server restart while it waits (a reviewer may answer tomorrow).

## Considered options
1. LangGraph `StateGraph` + `interrupt()` + SQLite checkpointer, planner-executor pattern.
2. A hand-written ReAct tool loop on the plain SDK (project 01's pattern).
3. Claude Agent SDK.

## Decision outcome
Option 1. The model plans once (structured JSON validated against the tool schemas), plain code
executes the plan, the model writes, code verifies, and `interrupt()` pauses until
`Command(resume=...)`. State is checkpointed after every node.

### Consequences
- Good: an injected document cannot trigger a tool call: tools run only from a plan that was
  made before any document was read and that passed validation.
- Good: each node is a method we unit-test; the graph is explicit and drawable.
- Good: approval is durable (SQLite) and bounded (max 2 revisions, 1 replan, USD budget).
- Bad: less adaptive than ReAct: the agent cannot decide mid-way to search for something new
  (only one replan, on failure). Acceptable for a fixed memo structure.
- Bad: a new dependency with a fast-moving API; pinned in uv.lock.

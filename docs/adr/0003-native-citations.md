# 3. Native citations with search_result blocks, not model-written citation markers

- Status: accepted
- Date: 2026-12-05

## Context and problem statement
Every factual sentence must point to its source. Asking the model to write "[3]" markers or
JSON with chunk ids invites invented or mismatched citations.

## Considered options
1. Claude `search_result` content blocks with `citations: {enabled: true}`.
2. Structured output (JSON Schema) with a `citations` array the model fills in.
3. Free text with markers, validated after the fact (project 01).

## Decision outcome
Option 1 for answers and memos. The API returns `search_result_location` citations that point
at the exact block (we split chunks into 1–2 sentence blocks for finer citations). The API
does not allow citations together with `output_config.format`, so the planner (which needs JSON)
uses structured output and the writer uses citations: two calls, each with the right tool.

### Consequences
- Good: citations cannot point at a source we did not send; we still reject unknown sources.
- Good: tool outputs (statistics) are also sent as search results, so numbers are citable.
- Bad: the memo is prose; sections are recovered from headings, not from a schema.

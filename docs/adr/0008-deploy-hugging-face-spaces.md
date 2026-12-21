# 8. Deploy the Docker image to a Hugging Face Space

- Status: superseded by 0009
- Date: 2026-12-05

## Considered options
Hugging Face Spaces (Docker SDK), Render free web service, Fly.io, Google Cloud Run.

## Decision outcome
Hugging Face Spaces: free CPU hardware, Docker support, no credit card, and the audience for an
AI portfolio is already there. The release workflow pushes the tagged commit to the Space. The
Space runs with embedded Qdrant (the corpus is re-indexed at start-up, a few seconds) and
`RISKDESK_LLM=fake` unless the owner adds an API key as a Space secret.

### Consequences
- Good: a stable public URL at no cost.
- Bad: free Spaces sleep when idle (first request is slow) and disk is not persistent, so
  memo runs are lost on restart unless persistent storage is added.

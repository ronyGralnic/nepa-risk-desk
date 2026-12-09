# 5. Offline-first tests and evals; live evals weekly

- Status: accepted
- Date: 2026-12-05

## Decision outcome
Every layer runs without keys: `FakeLLM` (deterministic, cites the first sentences of the
first trusted results), a hashing embedder, embedded Qdrant, an offline citation verifier.
CI runs unit/integration tests, the offline eval gate and browser tests on every PR. Real
models, fastembed, the cross-encoder and CourtListener run in `eval-live.yml` weekly or on
demand, behind a GitHub environment that holds the secrets.

### Consequences
- Good: PRs are fast, free and deterministic; regressions in plumbing are caught.
- Bad: offline answer metrics measure the pipeline, not language quality. The README shows
  both columns and labels them.

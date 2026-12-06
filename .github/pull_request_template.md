## What and why
<!-- One paragraph. Link the issue: Closes #N -->

Closes #

## How it was tested
- [ ] `uv run pytest` (coverage >= 80%)
- [ ] `uv run python -m evals.run all --gate`
- [ ] `uv run pytest -m e2e e2e` (if UI or API changed)

## Eval impact
<!-- Paste the before/after rows from evals/results/offline.md if retrieval, prompts or the agent changed. -->

## AI assistance
<!-- What did Cursor/Claude write? What did you check, change or reject, and why? -->

## Security
- [ ] No new tool can write, send or approve
- [ ] Untrusted text is still spotlighted before it reaches a model
- [ ] No secrets in code, logs or fixtures

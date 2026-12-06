# Contributing

1. Open an issue with the Feature or Bug form. Larger work gets sub-issues.
2. Branch from `main`: `feat/<issue>-short-name` or `fix/<issue>-short-name`.
3. Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `ci:`, `refactor:`), small and logical.
4. Before pushing: `uv run ruff check . && uv run ruff format --check . && uv run mypy &&
   uv run pytest && uv run python -m evals.run all --gate`.
5. Open a PR with the template, `Closes #N`, and the eval rows if retrieval, prompts or the agent
   changed. `main` is protected: required checks + one review; squash merge.

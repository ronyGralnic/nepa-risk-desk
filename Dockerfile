# ---- build stage: resolve dependencies with uv from the lock file -------------------------
FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Dependencies first, project second: editing src/ does not invalidate the dependency layer.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

# ---- runtime stage: no uv, no compilers, non-root user -----------------------------------
FROM python:3.12-slim-bookworm AS runtime
RUN useradd --create-home --uid 1000 app
WORKDIR /app
# WORKDIR creates /app as root; the app writes checkpoints to /app/var, so that folder must
# belong to `app` (the first smoke test failed with PermissionError without this line).
RUN mkdir -p /app/var && chown app:app /app/var
COPY --from=build --chown=app:app /app/.venv /app/.venv
COPY --from=build --chown=app:app /app/src /app/src
COPY --chown=app:app data ./data
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    RISKDESK_CORPUS=/app/data/corpus \
    RISKDESK_REVIEWS_CSV=/app/data/reviews_synthetic.csv \
    RISKDESK_VAR=/app/var \
    PORT=8000
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
# sh expands $PORT (platforms set their own); exec replaces sh so the app receives SIGTERM.
CMD ["sh", "-c", "exec riskdesk serve --host 0.0.0.0 --port ${PORT}"]

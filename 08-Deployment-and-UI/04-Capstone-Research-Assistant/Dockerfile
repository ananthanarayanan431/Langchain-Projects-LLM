# Build from the REPO ROOT (the app depends on ../../shared):
#   docker build -f 08-Deployment-and-UI/04-Capstone-Research-Assistant/Dockerfile -t research-assistant .
#   docker run --rm -p 8000:8000 --env-file .env research-assistant
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PYTHONUNBUFFERED=1

# Mirror the repo layout so the "../../shared" path in pyproject.toml and uv.lock still resolves.
WORKDIR /repo/08-Deployment-and-UI/04-Capstone-Research-Assistant

# 1) Dependencies first, so this layer is cached until pyproject/uv.lock change.
COPY shared /repo/shared
COPY 08-Deployment-and-UI/04-Capstone-Research-Assistant/pyproject.toml \
     08-Deployment-and-UI/04-Capstone-Research-Assistant/uv.lock \
     08-Deployment-and-UI/04-Capstone-Research-Assistant/.python-version ./
RUN uv sync --frozen --no-dev

# 2) Application code and the knowledge base.
COPY 08-Deployment-and-UI/04-Capstone-Research-Assistant/app ./app
COPY 08-Deployment-and-UI/04-Capstone-Research-Assistant/static ./static
COPY 08-Deployment-and-UI/04-Capstone-Research-Assistant/data ./data

# 3) Run as an unprivileged user; storage/ holds the vector index and traces.
RUN useradd --create-home --uid 10001 app && mkdir -p storage && chown -R app:app storage
USER app

ENV PATH="/opt/venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

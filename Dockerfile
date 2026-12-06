# syntax=docker/dockerfile:1
# Base image pinned by tag AND immutable digest.
FROM python:3.11.9-slim-bookworm@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first (layer cache). Every transitive package is pinned *and* hash-verified;
# --no-deps guarantees nothing outside the lockfile can be resolved at build time.
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock \
 && python -c "import numpy, scipy, sklearn, pydantic, fastapi; print('deps ok')"

COPY pyproject.toml README.md SUBMISSION.md Makefile Dockerfile ./
COPY src ./src
COPY tests ./tests

RUN useradd --create-home --uid 10001 app && mkdir -p /app/artifacts && chown -R app /app
USER app

# Runtime needs no network and no API keys: all data is generated deterministically.
EXPOSE 8000
ENTRYPOINT ["python", "-m", "illiquid_valuation"]
CMD ["run", "--out", "/app/artifacts"]

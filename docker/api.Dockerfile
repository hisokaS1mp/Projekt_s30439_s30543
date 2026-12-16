FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY constraints.txt ./
COPY requirements/preflight-s3.txt requirements/preflight-s4.txt ./requirements/

RUN python -m pip install --upgrade pip \
    && python -m pip install \
        -r requirements/preflight-s3.txt \
        -r requirements/preflight-s4.txt \
        -c constraints.txt \
    && python -m pip check

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --no-deps .

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn asi_project.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

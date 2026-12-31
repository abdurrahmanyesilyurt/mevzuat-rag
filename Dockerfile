FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MEVZUAT_DATA_DIR=/app/data \
    MEVZUAT_EMBEDDING_CACHE_DIR=/models

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install . \
 && useradd --create-home --uid 10001 app \
 && mkdir -p /models && chown app /models
COPY data ./data

USER app
EXPOSE 8000
# The embedding model is downloaded into the /models volume on first use.
CMD ["uvicorn", "mevzuat_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]

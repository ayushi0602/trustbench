# TrustBench backend (FastAPI). Build context: repository root.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    HF_HOME=/app/.hf-cache \
    TRUSTBENCH_DATA_DIR=/app/data/runtime \
    TRUSTBENCH_MODELS_DIR=/app/models

WORKDIR /app/backend
COPY backend/requirements.txt .
RUN pip install -r requirements.txt

# Pre-download the open-source models so the container works offline at runtime.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/nli-deberta-v3-xsmall')"

COPY backend/ /app/backend/
COPY data/sample_docs /app/data/sample_docs
COPY data/eval /app/data/eval
COPY data/security /app/data/security
COPY models/ /app/models/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

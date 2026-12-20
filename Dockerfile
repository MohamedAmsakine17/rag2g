# rag2g — Graph RAG service sized for a 2 GiB container limit.
#   docker build -t rag2g .
#   docker run --memory=2g -p 8090:8090 -v rag2g-data:/data -e RAG_SERVICE_TOKEN=... rag2g
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    RAG_DATA_DIR=/data \
    RAG_MODELS_DIR=/app/models \
    RAG_MEMORY_LIMIT_MB=2048 \
    RAG_THREADS=2 \
    RAG_EMBED_PARALLEL=2

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --retries 10 --timeout 60 -r requirements.txt

COPY scripts/download_model.py scripts/
COPY rag2g/__init__.py rag2g/paths.py rag2g/
RUN python scripts/download_model.py /app/models/granite-97m-r2

# Optional OCR for scanned PDF pages and images (Arabic, French, English models).
# Build with --build-arg OCR=0 to leave it out (saves ~60 MB).
ARG OCR=1
RUN if [ "$OCR" = "1" ]; then apt-get -o Acquire::Retries=5 update \
      && apt-get -o Acquire::Retries=5 install -y --no-install-recommends tesseract-ocr tesseract-ocr-ara tesseract-ocr-fra tesseract-ocr-eng \
      && rm -rf /var/lib/apt/lists/*; fi

COPY rag2g/ rag2g/

RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown app /data
USER app
VOLUME ["/data"]
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=4)"
CMD ["python", "-m", "rag2g", "serve", "--host", "0.0.0.0", "--port", "8090"]

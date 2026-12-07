FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    PORT=10000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt

COPY data ./data
COPY msme_vendors ./msme_vendors

# Pre-download all-MiniLM-L6-v2 and build the FAISS index into the image
# so Render cold starts don't re-download weights or rebuild artifacts.
RUN python -m msme_vendors.cli build

EXPOSE 10000

CMD ["sh", "-c", "uvicorn msme_vendors.api:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]

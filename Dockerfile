FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    numpy>=1.26 \
    pandas>=2.2 \
    pyarrow>=17.0 \
    db-dtypes>=1.3 \
    python-dotenv>=1.0 \
    google-cloud-bigquery>=3.25 \
    google-cloud-storage>=2.18 \
    matplotlib>=3.9 \
    streamlit>=1.39 \
    pillow>=10.4

COPY app/ ./app/
COPY configs/ ./configs/

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8080/_stcore/health || exit 1

CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8080", "--server.address=0.0.0.0", "--server.headless=true"]

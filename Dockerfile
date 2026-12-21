FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install runtime dependencies (CPU PyTorch to keep image compact)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu \
       --extra-index-url https://pypi.org/simple \
       torch>=2.4,<3.0 \
    && pip install numpy pandas scikit-learn xgboost lightgbm fastapi "uvicorn[standard]" pydantic httpx joblib

COPY src/ ./src/
COPY api/ ./api/
COPY data/metadata/ ./data/metadata/
COPY artifacts/models/ ./artifacts/models/
COPY artifacts/metrics/ ./artifacts/metrics/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

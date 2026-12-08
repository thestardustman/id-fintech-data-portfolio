FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sql/ ./sql/
COPY src/ ./src/
COPY tests/ ./tests/
COPY data/README.md ./data/README.md

# Build deterministic DuckDB warehouse, calibrated models, HTML validation report & PNG figures
RUN python -m src.pipeline

CMD ["python", "-m", "src.cli", "--help"]

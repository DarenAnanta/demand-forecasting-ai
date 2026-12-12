# Single image for API and dashboard (command chosen in docker-compose).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements.txt .
# CPU-only PyTorch wheel keeps the image small.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt "psycopg[binary]"

COPY src ./src
COPY app ./app
COPY configs ./configs
COPY scripts ./scripts
COPY research/bibliography.bib ./research/bibliography.bib
COPY experiments/results ./experiments/results

# Data and trained artifacts are NOT baked in (dataset licence & size):
# mount ./data and ./artifacts at runtime (see docker-compose.yml).
EXPOSE 8000 8501
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

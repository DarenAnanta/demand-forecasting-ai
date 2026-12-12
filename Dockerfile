# Single image for the API and the dashboard (the command is chosen in docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# libgomp1: OpenMP runtime for LightGBM / XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements.txt .
# CPU-only PyTorch wheels keep the image smaller; psycopg is the PostgreSQL driver.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt "psycopg[binary]==3.3.3"

COPY src ./src
COPY app ./app
COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests
COPY pytest.ini ruff.toml ./
COPY .streamlit ./.streamlit
COPY research/bibliography.bib ./research/bibliography.bib
COPY experiments/results ./experiments/results

# Data and trained artifacts are NOT baked into the image (dataset licence and size):
# mount ./data and ./artifacts at runtime (see docker-compose.yml).
RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app
EXPOSE 8000 8501
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

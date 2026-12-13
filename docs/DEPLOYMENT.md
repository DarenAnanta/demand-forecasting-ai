# Deployment (Docker Compose, local)

The stack has three services: `db` (PostgreSQL 16), `api` (FastAPI) and `dashboard` (Streamlit). The API and
the dashboard share one image (`dfai:latest`). Ports are published on `127.0.0.1` only.

The dataset and trained models are **not** baked into the image, for licence and size reasons. They are
mounted read-only from `./data` and `./artifacts`, so run the pipeline locally first
(see the README, *Installation*).

```bash
cp .env.example .env              # set POSTGRES_PASSWORD (never commit .env)
docker compose build
docker compose up -d
# API        http://127.0.0.1:8000/docs
# Dashboard  http://127.0.0.1:8501
docker compose down               # keeps the pgdata volume; add -v to delete the database
```

Host ports can be changed without editing the file: `API_PORT=8200 UI_PORT=8701 docker compose up -d`.
For a lighter local demo without Docker, see `make demo` in [DEMO_GUIDE.md](../DEMO_GUIDE.md).

At start-up the API copies the backtest runs of the served run tag from
`artifacts/results/<tag>/runs_*.json` into PostgreSQL. This step is idempotent, so restarting inserts nothing
new, and it is what populates the **Experiment Tracking** page. Every API forecast and inventory request is
also stored in the `prediction_requests` table.

## Verification log (2026-12-13)

- **Environment:** macOS (Apple Silicon), colima VM with 4 CPU, 6 GB RAM and a 40 GB disk; Docker Engine
  29.5.2 and Docker Compose 5.8.1. colima is free and runs locally; no paid service was used.

| Check | Result |
|---|---|
| `docker compose build` | OK in 3 min 35 s; image 855 MB content (3.37 GB unpacked); `psycopg[binary]==3.3.3` installed |
| Test suite inside the image (`pytest` installed into a throwaway container, run as the non-root `app` user) | **76 passed** |
| `docker compose up -d` | `db` healthy, then `api` healthy, then `dashboard` started |
| Run sync into PostgreSQL | first start: `experiment runs synced from v2: 40 new`; after restart: `0 new` (idempotent) |
| `psql`: `experiment_runs` | 16 validation + 24 test rows (8 models × 5 origins) |
| Forecasts (backtest mode) for 6 models incl. LSTM (torch worker inside the container) | identical to the stored backtest predictions (max abs difference 0.0005) |
| Forecasts (future mode), `/inventory/optimize`, `/inventory/risk`, and the 6 GET endpoints tested | HTTP 200 |
| `prediction_requests` | 12 forecast rows + 1 inventory row written by the requests above |
| Dashboard (container) | all 7 pages rendered in headless Chrome via `scripts/take_screenshots.py`; Experiment Tracking shows the 40 PostgreSQL runs |
| Container logs | no errors from the application. The only two `ERROR` lines came from manual `psql` queries that used a wrong table name. |
| Memory usage | api ≈ 430 MB, dashboard ≈ 170 MB, db ≈ 30 MB |

## Re-verification (2026-12-13, demo preparation)

The image was rebuilt with the dashboard changes (cached build, 8 s) and started on ports 8200/8701. API sync:
`0 new` (the pgdata volume already held the 40 runs). The end-to-end API script passed 88/88 against the
container, the dashboard AppTest suite passed 43/43 against the container API, and all 7 pages of the
containerised dashboard rendered in headless Chrome. Memory: api 1.1 GB (after forecasts and portfolio risk),
dashboard 0.18 GB, db 0.06 GB. The stack was then stopped with `docker compose down` and `colima stop`.

## Notes and limitations

- `created_at` in PostgreSQL is the time the row was **synced**, not the time the experiment ran. The run's
  real provenance (git commit, seed, library versions, panel hash) is in
  `artifacts/models/<tag>/manifest.json` and is shown on the Experiment Tracking page (ISSUE-024).
- MLflow tracking (`mlflow.db`) is written by the local experiment scripts and is not part of the compose stack.
- The GitHub Actions workflow (`.github/workflows/ci.yml`) runs ruff, pytest and `docker build`. It has
  **not** run on GitHub yet because the repository has no remote.
- Docker was tested locally only. No cloud deployment was made.

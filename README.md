# Machine Learning-Based Demand Forecasting and Inventory Optimization

End-to-end, reproducible system that forecasts daily SKU demand with **8 models** (baselines, AutoARIMA, Random Forest, XGBoost, LightGBM, LSTM), evaluates them with **rolling-origin backtesting and paired significance tests**, and turns the forecasts into **inventory policies** (safety stock, reorder point, order-up-to level, stockout/overstock risk) compared in a cost simulation. A **FastAPI** backend serves everything to a 7-page **Streamlit** dashboard.

> Dataset: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (Chen, 2015, CC BY 4.0). The project was designed around the M5 competition framework (Makridakis et al., 2022); it switched to UCI Online Retail because Kaggle access was unavailable. M5-specific elements (WRMSSE hierarchy, store analysis) were **adapted** and labelled as such.

## Key results (run `main`, 1,075 SKUs, final 28-day test window)

| Model | MAE | RMSE | WAPE | RMSSE | WRMSSE* | Train (s) | Inference (s) |
|---|---|---|---|---|---|---|---|
| Naive | 20.06 | 67.63 | 1.590 | 1.079 | 1.300 | 0.0 | 0.0 |
| Seasonal Naive (7) | 15.24 | 56.33 | 1.208 | 1.040 | 0.774 | 0.0 | 0.0 |
| Moving Average (28) | 12.44 | 41.56 | 0.986 | 0.824 | 0.955 | 0.0 | 0.0 |
| AutoARIMA (weekly) | 12.47 | 41.24 | 0.989 | 0.830 | 0.916 | – | 216.5 |
| Random Forest | 13.05 | 42.21 | 1.035 | 0.836 | 0.670 | 87.6 | 0.08 |
| XGBoost | 12.05 | 41.74 | 0.955 | 0.812 | 0.627 | 18.3 | 0.05 |
| **LightGBM** | 12.00 | 41.63 | 0.951 | **0.811** | **0.621** | 21.8 | 0.21 |
| LSTM | **11.92** | **39.58** | **0.945** | 0.824 | 0.626 | 186.9 | 0.04 |

\*WRMSSE adapted to a 3-level hierarchy (total, demand class, SKU). Full tables, per-origin results, bias, horizon/demand-class breakdowns and statistical tests: [experiments/results/RESULTS.md](experiments/results/RESULTS.md).

**Findings**

- **RQ1:** global XGBoost, LightGBM and LSTM beat AutoARIMA on per-SKU RMSSE (Wilcoxon, Holm-adjusted p < 1e-4; LightGBM is better on 66% of SKU-origins). The per-SKU effect is small (median ΔRMSSE ≈ −0.012). The large WRMSSE gap comes mainly from aggregate levels.
- **Metrics disagree:** MAPE favours the moving average and AutoARIMA, which under-forecast. No single metric identifies a "best" model.
- **RQ2:** ML/DL models win on erratic and medium/high-volume SKUs. For low-volume and lumpy SKUs, the 28-day moving average is as good as or better than every learned model.
- **RQ3:** error grows only mildly over 28 days. The weekly cycle (Sundays are hardest) dominates the horizon effect.
- **RQ4 (simulation, assumed costs):** at matched realised fill rate, XGBoost- and LightGBM-based (R, S) policies cost 2.8% and 2.0% less than a static moving-average policy. The LSTM policy costs 1.9% more. Across models, accuracy rank did not significantly predict inventory cost (Spearman ρ = 0.50, p = 0.21). All policies under-achieved the 95% fill-rate target.

| WRMSSE on the test window | Cost–service trade-off |
|---|---|
| ![](reports/figures/11_wrmsse_test.png) | ![](reports/figures/16_inventory_tradeoff.png) |


## Problem statement

An online wholesaler/retailer must decide how much of each of ~1,000 SKUs to stock. Demand is daily, highly **lumpy** (934 of 1,075 SKUs by the Syntetos–Boylan classification), strongly weekly (closed on Saturdays) and ramps up before Christmas. Questions:

- **RQ1** How do statistical models compare with machine-learning models?
- **RQ2** Which model is best for different product characteristics?
- **RQ3** How does accuracy change with the forecast horizon?
- **RQ4** Do forecasts lead to more efficient inventory decisions than a simple baseline policy?

## Features

| Area | What it does |
|---|---|
| Data pipeline | Checksum-verified download, cleaning (duplicates, non-merchandise codes, cancellations matched to their orders, partial last day), daily SKU panel, leakage-free SKU selection |
| EDA | 9 figures + interpretation (`docs/EDA_FINDINGS.md`, `notebooks/01_eda.ipynb`) |
| Forecasting engine | Common `Forecaster` interface, 8 models, origin-based leakage-safe features, direct multi-horizon strategy |
| Evaluation | MAE, RMSE, MAPE (y>0), sMAPE, WAPE, RMSSE, adapted WRMSSE; by horizon, demand class, volume tier; Friedman + Holm-corrected Wilcoxon tests |
| Inventory engine | Safety stock, reorder point, (R, S) order-up-to, EOQ, stockout probability, days of cover, overstock flag, lost-sales cost simulation, service-level sweep |
| Tracking | Every run stored in SQL (SQLite/PostgreSQL) and MLflow |
| API | FastAPI + Pydantic, OpenAPI docs at `/docs` |
| Dashboard | Overview, Data Explorer, Demand Forecasting, Model Evaluation, Inventory Optimization, Experiment Tracking, About/Research |
| Quality | pytest suite (data, features incl. leakage tests, models, metrics, inventory, backtest, API) |

## Architecture

```
            ┌──────────────────────── Offline / research ─────────────────────────┐
 UCI xlsx ─▶│ src/data        load → clean → daily panel → SKU selection            │
            │ src/features    origin-based lags, rolling stats, calendar (no leak)  │
            │ src/models      naive · snaive · MA · AutoARIMA · RF · XGB · LGBM · LSTM│
            │ src/forecasting rolling-origin backtest (truncate before fit)         │
            │ src/evaluation  metrics, WRMSSE (adapted), statistical tests         │
            │ src/inventory   (R,S) policy, safety stock, ROP, EOQ, simulation      │
            │ src/storage     SQLAlchemy runs + prediction log     MLflow tracking  │
            └───────────────┬─────────────────────────────────────────────────────┘
                            │ data/processed · artifacts/models · experiments/results
                 ┌──────────▼──────────┐      subprocess      ┌──────────────────┐
                 │ app/backend FastAPI │ ───────────────────▶ │ torch worker     │
                 │ /api/v1/...         │  (OpenMP isolation)  │ (LSTM inference) │
                 └──────────┬──────────┘                      └──────────────────┘
                            │ HTTP/JSON
                 ┌──────────▼──────────┐
                 │ app/frontend        │ Streamlit, 7 pages
                 └─────────────────────┘
```

Forecasting and inventory are separate packages that communicate only through a forecast array plus an out-of-sample error estimate (σ).

## Dataset

| | |
|---|---|
| Source | UCI Machine Learning Repository, id 352, doi:10.24432/C5BW33 — CC BY 4.0 |
| Raw | 541,909 invoice lines, 2010-12-01 → 2011-12-09, 4,070 stock codes, 38 countries |
| Clean | 518,076 sales lines; daily panel 2010-12-01 → 2011-12-08 (373 days) |
| Modelled | 1,075 SKUs (67.8% of units, 68.1% of revenue), selected with data up to the first origin only |

The raw data is **not** committed; `make data` downloads it and verifies its SHA-256. Details: [DATA_DICTIONARY.md](DATA_DICTIONARY.md), [DATA_AUDIT.md](DATA_AUDIT.md), [DATA_PIPELINE.md](DATA_PIPELINE.md).

## Methodology

- **Rolling-origin evaluation**: origins 2011-09-15, 2011-10-13, 2011-11-10, each followed by a 28-day evaluation window; models are re-trained at every origin on data up to that origin only. The last window is the final test.
- **Global ML models** (RF, XGBoost, LightGBM) learn from all SKUs using features computed at the forecast origin (lags 1–14, rolling means/std up to 112 days, same-weekday history, recency, price) plus calendar features of the target day and the horizon `h` (direct strategy).
- **LSTM**: global sequence-to-vector network (56-day window, per-window scaling, 28 outputs), early-stopped on the last 28 days of each training set.
- **AutoARIMA**: seasonal (m = 7), fitted per SKU (statsforecast).
- **Inventory**: periodic-review (R = 7, L = 3) order-up-to policy with lost sales. Baseline = static MA28 ± z·σ; forecast policy = forecast over the protection interval + z·σ̂, where σ̂ is the model's RMSE at the **previous** origin. All costs are **assumptions** (`configs/inventory.yaml`).

Full design: [research/methodology.md](research/methodology.md), [research/experimental_design.md](research/experimental_design.md).

## Models

| Family | Model | Notes |
|---|---|---|
| Baseline | Naive, Seasonal Naive (7), Moving Average (28) | Hyndman & Athanasopoulos (2021) |
| Statistical | AutoARIMA (weekly seasonal) | Hyndman & Khandakar (2008) |
| Machine learning | Random Forest, XGBoost (Tweedie), LightGBM (Tweedie) | global, direct multi-horizon |
| Deep learning | LSTM (PyTorch) | global, MIMO, DeepAR-style scaling |

## Evaluation metrics

| Metric | Definition |
|---|---|
| MAE / RMSE | mean absolute / root mean squared error (units) |
| MAPE | mean of \|e\|/y over points with y > 0 only (coverage reported) |
| sMAPE | mean of 2\|e\|/(\|y\|+\|ŷ\|), 0/0 := 0 |
| WAPE | Σ\|e\| / Σy |
| RMSSE | √(MSE / in-sample MSE of the one-step naive forecast, from the first sale) |
| WRMSSE (adapted) | revenue-weighted RMSSE averaged over 3 levels: total, demand class, SKU. **Not comparable to official 12-level M5 scores** |

## Installation

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/) (or pip), macOS users need `brew install libomp` for XGBoost/LightGBM.

```bash
git clone <repo-url> demand-forecasting-ai && cd demand-forecasting-ai
make setup                # creates .venv and installs requirements-dev.txt
cp .env.example .env      # optional; defaults work without changes
```

## Usage

```bash
make data          # download + preprocess (~15 s)
make eda           # EDA figures
make experiment    # full backtest: 1,075 SKUs × 3 origins × 8 models (~30 min on Apple M4)
make evaluate      # tables, statistical tests, figures -> experiments/results/
make inventory     # inventory simulation
make test          # pytest

make api           # http://localhost:8000/docs
make dashboard     # http://localhost:8501  (in a second terminal)
make mlflow        # MLflow UI on the stored runs
```

Quick pipeline check (100 SKUs, last origin, ~1 min): `make experiment-dev`.

Docker (written but **not tested** on the development machine, which has no Docker): run the pipeline locally first, then `docker compose up --build` (API + dashboard + PostgreSQL).

## Screenshots

| Overview | Demand Forecasting |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Forecasting](docs/screenshots/forecasting.png) |
| **Model Evaluation** | **Inventory Optimization** |
| ![Evaluation](docs/screenshots/evaluation.png) | ![Inventory](docs/screenshots/inventory.png) |

More: [Data Explorer](docs/screenshots/data_explorer.png), [Experiment Tracking](docs/screenshots/experiments.png).


## API documentation

Interactive docs at `http://localhost:8000/docs`. Main endpoints (prefix `/api/v1`):

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` (no prefix) | status, run tag, available models |
| GET | `/overview` | KPIs, daily totals, forecast & inventory summaries |
| GET | `/products` | SKU list with demand class / volume tier filters and search |
| GET | `/products/{sku}` | daily history (units, price) |
| GET | `/models` | models, families, availability, test metrics |
| POST | `/forecast` | `{sku, model, horizon≤28, mode: backtest|future}` → forecast (+ actuals & metrics in backtest mode); logged in DB |
| GET | `/backtest/{sku}` | stored rolling-origin predictions of all models |
| GET | `/evaluation` | all evaluation tables and tests |
| POST | `/inventory/optimize` | policy parameters, risks and (backtest) simulation for one SKU with custom assumptions |
| GET | `/inventory/risk` | portfolio table: safety stock, ROP, order qty, stockout risk, overstock flag for every SKU |
| GET | `/inventory/summary` | baseline vs forecast policy comparison, service-level sweep, tests |
| GET | `/experiments` | stored experiment runs (params, metrics, timings) |
| GET | `/predictions/log` | recent API predictions |
| GET | `/about` | methodology, assumptions, limitations, references |

Example:

```bash
curl -X POST localhost:8000/api/v1/forecast -H 'Content-Type: application/json' \
     -d '{"sku": "85123A", "model": "lightgbm", "horizon": 28, "mode": "backtest"}'
```

## Repository structure

```
app/backend      FastAPI app (main.py, schemas.py, store.py, settings.py)
app/frontend     Streamlit dashboard (app.py, views/, api_client.py)
configs/         default.yaml (data/experiment/models), inventory.yaml (assumptions)
data/            raw/ interim/ processed/  (git-ignored)
docs/            EDA_FINDINGS.md
experiments/     results/ — small versioned result tables (auto-generated)
notebooks/       01_eda.ipynb, 02_results.ipynb (executed)
reports/figures  static figures used in docs and paper
research/        literature review, gap, methodology, design, bibliography.bib, paper_draft.md
scripts/         download, prepare, eda, run_experiments, evaluate, run_inventory, build_notebooks
src/             data, features, models, forecasting, evaluation, inventory, storage, utils
tests/           pytest suite
```

## Research references

Key sources (full list with verified DOIs in [research/bibliography.bib](research/bibliography.bib)):

- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
- Fildes, R., Ma, S., & Kolassa, S. (2022). Retail forecasting: Research and practice. *IJF*, 38(4), 1283–1318. https://doi.org/10.1016/j.ijforecast.2019.06.004
- Spiliotis, E., et al. (2022). Comparison of statistical and machine learning methods for daily SKU demand forecasting. *Operational Research*, 22(3), 3037–3061. https://doi.org/10.1007/s12351-020-00605-2
- Goltsos, T. E., Syntetos, A. A., Glock, C. H., & Ioannou, G. (2022). Inventory – forecasting: Mind the gap. *EJOR*, 299(2), 397–419. https://doi.org/10.1016/j.ejor.2021.07.040
- Syntetos, A. A., Boylan, J. E., & Croston, J. D. (2005). On the categorization of demand patterns. *JORS*, 56(5), 495–503. https://doi.org/10.1057/palgrave.jors.2601841
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *IJF*, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

## Limitations

- One retailer and ~12 months of history: yearly seasonality is seen only once; the test window is the pre-Christmas peak.
- Demand is approximated by net sales; stock-outs in the original data cannot be detected (censoring).
- New SKUs (cold start) are excluded by the selection rule.
- Hyperparameters were not extensively tuned (to avoid overfitting the test window); ML/DL results may be improvable.
- Point forecasts only; the inventory module uses an empirical σ and a normal approximation, which is crude for lumpy demand.
- Inventory costs, lead times and stock levels are assumptions; simulated costs are for **relative** comparison only.
- WRMSSE is adapted to a 3-level hierarchy.
- Docker/PostgreSQL configuration is provided but was not executed on the development machine.

## Future development

- Probabilistic forecasts (quantile LightGBM, DeepAR) and inventory policies optimised on the forecast distribution.
- Intermittent-demand methods (Croston, SBA, TSB) as additional baselines.
- Hyperparameter tuning with nested rolling origins; forecast combinations.
- Replication on M5 once Kaggle access is available.
- React front-end, authentication and scheduled retraining.

## License

Code: MIT ([LICENSE](LICENSE)). Data: UCI Online Retail, CC BY 4.0 — not redistributed here.

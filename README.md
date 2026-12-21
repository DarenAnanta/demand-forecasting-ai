# Demand Forecasting & Inventory Optimization with Machine Learning

**End-to-end ML system that forecasts daily demand for 1,092 retail SKUs with 8 models, tests the differences
statistically, and turns the forecasts into inventory policies, served through a FastAPI backend and a
Streamlit dashboard.**

[![CI](https://github.com/DarenAnanta/demand-forecasting-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/DarenAnanta/demand-forecasting-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Dashboard overview](docs/screenshots/overview.png)

## At a glance

| | |
|---|---|
| **Problem** | How much stock should a wholesaler hold for ~1,000 SKUs whose daily demand is mostly zero with large spikes? |
| **Approach** | 8 forecasting models (baselines, AutoARIMA, Random Forest, XGBoost, LightGBM, LSTM) compared on a leakage-free rolling-origin backtest, then plugged into a fill-rate inventory policy and a cost simulation |
| **Result** | Learned global models reach lower revenue-weighted error than AutoARIMA and the baselines (LSTM WRMSSE 0.633 vs 0.719), but only LSTM is significantly better, the gain sits at aggregate level, and per SKU the picture reverses. Accuracy rank and inventory cost are only weakly related (Spearman ρ = 0.24) |
| **Engineering** | Reproducible pipeline (`make` targets, pinned versions, run manifests), FastAPI with 15 endpoints, 7-page Streamlit dashboard, SQL + MLflow experiment tracking, 76 tests, GitHub Actions CI, Docker Compose |

**What this project demonstrates**

- **Time-series ML done carefully:** point-in-time features, no test-set leakage, tuning on validation origins only, and a model-selection rule fixed before the final run.
- **Honest evaluation:** confidence intervals, Diebold–Mariano, Wilcoxon and Friedman tests, an ablation study, and results reported even where they do not favour the most complex model.
- **From model to decision:** forecasts are converted into safety stock, reorder points and order quantities, and evaluated by simulated cost and service level.
- **Production-style delivery:** versioned model artifacts, a typed REST API, an interactive dashboard, tests, CI and containers.

## Quick start

```bash
git clone https://github.com/DarenAnanta/demand-forecasting-ai.git && cd demand-forecasting-ai
make setup        # Python 3.12 virtual env (uv) + dependencies; macOS: brew install libomp
make data         # download the UCI dataset (checksum-verified) and build the daily panel
make experiment   # train and backtest all 8 models
make demo         # start the API (http://127.0.0.1:8000/docs) and dashboard (http://127.0.0.1:8501)
```

Full instructions are in [Installation](#installation) and [Usage](#usage). The tests run on synthetic
fixtures, so `make test` works without downloading the dataset.

## About this project

A reproducible research system. It forecasts daily SKU demand with **8 models** (Naive, Seasonal Naive,
Moving Average, AutoARIMA, Random Forest, XGBoost, LightGBM, LSTM) and compares them with **rolling-origin
backtesting and paired significance tests**. It then turns the forecasts into **inventory policies** (safety
stock, reorder point, order-up-to level, stockout and overstock risk), evaluated in a cost simulation. A
**FastAPI** backend serves real model outputs to a 7-page **Streamlit** dashboard, and experiment runs are
tracked in SQL (SQLite or PostgreSQL) and MLflow.

> **Dataset:** [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (Chen, 2015, CC BY 4.0),
> a UK online wholesaler with 373 days of invoices. The project was first planned on M5. That replication is
> **blocked** (no Kaggle access), and M5-style elements such as WRMSSE are **adapted** and labelled as such.
> See [docs/DATASET_ASSESSMENT.md](docs/DATASET_ASSESSMENT.md).

## Overview

| | |
|---|---|
| Scope | 1,092 SKUs (66.5% of units, 67.6% of revenue), daily, 2010-12-01 to 2011-12-08 |
| Protocol | 2 validation origins (tuning only) and 3 test origins, each followed by a **28-day** window; models are retrained at each origin on data up to that origin |
| Main metric | adapted WRMSSE (revenue-weighted RMSSE over total, demand-class and SKU levels), plus MAE, RMSE, WAPE, RMSSE, MAPE (on y > 0), bias |
| Inference | paired SKU bootstrap CIs, Diebold–Mariano tests (HAC, HLN, Holm), Wilcoxon, Friedman, ablation study |
| Inventory | periodic-review (R = 7, L = 3) order-up-to policy with lost sales, fill-rate safety stock (normal and empirical); **all costs are assumptions** |

## Problem statement

A wholesaler must decide how much of each of ~1,000 SKUs to hold. Demand is daily and highly **lumpy**: 950
of 1,092 SKUs are lumpy under the Syntetos–Boylan classification. The shop is closed on Saturdays, bank
holidays and over the year-end shutdown, and demand ramps up strongly before Christmas. Forecast accuracy
and inventory outcomes are often evaluated separately (Goltsos et al., 2022). This project evaluates both on
the same backtest:

- **RQ1** How do statistical and machine-learning / deep-learning models compare under a leakage-free rolling-origin protocol?
- **RQ2** Which models work best for which product characteristics (demand class, volume)?
- **RQ3** How does accuracy change with the forecast horizon (7, 14, 28 days)?
- **RQ4** Do model-based inventory policies beat a simple baseline policy, and does better accuracy mean lower inventory cost?

## Key results (run `v2`, 3 test origins, H = 28)

All numbers below come from [experiments/results/RESULTS.md](experiments/results/RESULTS.md) and
[experiments/results/inventory_summary.csv](experiments/results/inventory_summary.csv), which
`scripts/evaluate.py` and `scripts/run_inventory.py` generate.

| Model | WRMSSE | 95% CI | RMSSE | WAPE | MAE | Bias | Declared worse¹ | Train (s)² |
|---|---|---|---|---|---|---|---|---|
| **LSTM** | **0.633** | [0.595, 0.704] | 0.780 | 1.012 | 10.73 | −3.7% | – (lowest) | 166.5 |
| Random Forest | 0.656 | [0.630, 0.718] | 0.823 | 1.100 | 11.65 | +12.0% | no | 77.2 |
| LightGBM | 0.689 | [0.642, 0.759] | 0.773 | 0.998 | 10.58 | −9.3% | no | 17.9 |
| XGBoost | 0.701 | [0.650, 0.771] | 0.765 | **0.974** | **10.32** | −15.5% | no | 13.3 |
| AutoARIMA | 0.719 | [0.663, 0.788] | 0.765 | 1.006 | 10.66 | −11.3% | **yes** | 107.8 (fit + predict) |
| Moving Average (56) | 0.728 | [0.671, 0.796] | **0.760** | 0.998 | 10.57 | −12.3% | **yes** | 0.0 |
| Seasonal Naive (7) | 0.862 | [0.825, 0.951] | 0.978 | 1.279 | 13.56 | −2.1% | **yes** | 0.0 |
| Naive | 0.939 | [0.834, 1.079] | 0.953 | 1.406 | 14.90 | +15.1% | no³ | 0.0 |

¹ Declared worse than the lowest-WRMSSE model only if the paired bootstrap CI of the difference excludes 0
**and** the Holm-adjusted Diebold–Mariano test is significant (rule fixed before the final run, DECISION_LOG D-026).
² Mean seconds per origin on an Apple M4 (CPU).
³ Naive is not declared worse only because its DM test is not significant after Holm correction. Its CI is very
wide, which shows how little power three 28-day windows give.
WAPE is around 1 because the errors are measured on daily SKU-level demand that is mostly zero with large spikes.

**Findings**

- **RQ1:** the learned global models (LSTM, RF, LightGBM, XGBoost) have lower WRMSSE than AutoARIMA and the
  baselines. The gain sits mainly at the **aggregate** levels: WRMSSE at the total level is 0.520 for LSTM vs
  0.656 for AutoARIMA, while at the SKU level it is 0.834 vs 0.835. On the daily revenue-weighted loss, LSTM is
  significantly better than AutoARIMA and the moving average (DM, Holm p = 0.015 and 0.006). Random Forest,
  LightGBM and XGBoost are not significantly different from those two, and the four learned models do **not**
  differ significantly from each other. **Per SKU the picture reverses:** on per-SKU RMSSE,
  LSTM is significantly *worse* than XGBoost, the moving average, LightGBM and AutoARIMA (Wilcoxon, Holm). These
  are small effects, with |rank-biserial r| ≤ 0.18. Only XGBoost and the moving average beat AutoARIMA per SKU
  (r = −0.07 and −0.10).
- **Model choice:** LSTM has the lowest WRMSSE. The pre-registered rule recommends **XGBoost**, which has the
  best mean rank on RMSSE, WAPE, MAE and |bias| within the statistically indistinguishable top group. Metrics
  disagree: the moving average has the lowest mean SKU RMSSE (0.760).
- **RQ2:** on intermittent and low-volume SKUs, the moving average is as good as or better than every learned
  model (mean RMSSE 0.947 and 0.901). Random Forest is weakest on low-volume SKUs and carries a +47% bias there.
- **RQ3:** the ranking is stable across 7, 14 and 28 days. Random Forest leads at H = 7 (0.625), and LSTM leads
  at H = 14 and H = 28.
- **Ablation:** removing calendar information hurts every model: WRMSSE +0.245 Naive, +0.176 MA, +0.160 AutoARIMA,
  +0.083 LightGBM; all are DM-significant. Removing price or same-weekday lags from LightGBM does not hurt
  (differences −0.009 and −0.003, not significant).
- **RQ4 (simulation, assumed costs):** at the 95% fill-rate target, every model-based policy is 4–17% cheaper
  than the static MA-28 baseline, but realised fill rates are only **0.85–0.91** (baseline 0.83). Most of that
  saving comes from holding more stock. When costs are compared at **matched fill rate**, the differences shrink
  to between −1.2% (Random Forest with empirical safety stock) and +3.3% (Naive). Accuracy rank and
  matched-fill cost are only weakly related (Spearman ρ = 0.24 over 8 models).

| Test WRMSSE with 95% CI | Inventory cost by policy (assumed costs) |
|---|---|
| ![](reports/figures/11_wrmsse_test.png) | ![](reports/figures/15_inventory_cost.png) |

## Features

| Area | What it does |
|---|---|
| Data pipeline | Checksum-verified download, cleaning, daily SKU panel, **point-in-time** cancellation handling (a sale cancelled after the origin is still a sale at the origin), operating calendar learned from history, SKU selection as of the first validation origin, data validation |
| Forecasting engine | Common `Forecaster` interface for 8 models. Calendar-aware: every model forecasts 0 on closed days. Leakage-safe origin-based features, direct multi-horizon strategy |
| Experiment protocol | Rolling origins with separate validation and test sets, controlled tuning on validation only (`configs/tuned.yaml`), fixed seed, saved config, library versions, git commit, panel hash and raw predictions |
| Evaluation | Metrics with explicit zero handling, cumulative horizons 7/14/28, demand-class and volume tiers, residual analysis (bias, spikes, Ljung–Box), bootstrap CIs, DM/Wilcoxon/Friedman tests, ablation |
| Inventory engine | Fill-rate safety stock (normal loss function or empirical out-of-sample errors), reorder point, (R, S) order-up-to, EOQ (reference), stockout risk, days of cover, overstock flag, lost-sales cost simulation, service-level, lead-time and cost sensitivity |
| Model versioning | `artifacts/models/<tag>/{backtest,production}/` with `manifest.json` (provenance, parameters, split) |
| Tracking | Runs stored in SQL (synced into PostgreSQL at API start-up) and MLflow; every API request logged |
| API | FastAPI + Pydantic, 15 endpoints, OpenAPI docs at `/docs` |
| Dashboard | Overview, Data Explorer, Demand Forecasting, Model Evaluation, Inventory Optimization, Experiment Tracking, About/Research |
| Quality | 76 tests (unit, leakage, integration, API, dashboard AppTest), ruff, GitHub Actions workflow, Docker Compose verified locally |

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline research pipeline (scripts/)"]
        raw[UCI xlsx<br/>SHA-256 checked] --> data[src/data<br/>clean · point-in-time panel<br/>operating calendar · SKU selection]
        data --> feat[src/features<br/>origin-based lags, rolling stats,<br/>calendar, price]
        feat --> models[src/models<br/>Naive · SNaive · MA · AutoARIMA<br/>RF · XGBoost · LightGBM · LSTM]
        models --> bt[src/forecasting<br/>rolling-origin backtest]
        bt --> ev[src/evaluation<br/>metrics · WRMSSE · DM · bootstrap]
        bt --> inv[src/inventory<br/>fill-rate SS · R,S policy · simulation]
    end
    bt --> art[(artifacts/models<br/>artifacts/results<br/>manifest.json)]
    ev --> res[(experiments/results<br/>reports/figures)]
    inv --> res
    art --> api[FastAPI<br/>app/backend]
    res --> api
    api -- subprocess<br/>OpenMP isolation --> tw[torch worker<br/>LSTM inference]
    api <--> db[(SQLite / PostgreSQL<br/>runs · request log)]
    api -- HTTP/JSON --> ui[Streamlit<br/>7 pages]
```

Forecasting and inventory are separate packages. They exchange only the forecast array and the model's past
out-of-sample errors (windows that end on or before the origin).

## Tech stack

Python 3.12 · pandas · NumPy · scikit-learn · XGBoost · LightGBM · statsforecast (AutoARIMA) · PyTorch
(LSTM) · SciPy · FastAPI · Pydantic · SQLAlchemy · PostgreSQL / SQLite · MLflow · Streamlit · Plotly ·
Matplotlib · pytest · ruff · Docker Compose. The exact versions are pinned in `requirements.txt` and recorded
in each run manifest.

## Dataset

| | |
|---|---|
| Source | UCI Machine Learning Repository, id 352, doi:10.24432/C5BW33, CC BY 4.0 |
| Raw | 541,909 invoice lines, 2010-12-01 to 2011-12-09 |
| Clean | 518,076 sales lines, after removing 5,268 duplicates, 2,989 non-merchandise lines, 1,617 lines from the partial last day, 8,662 cancellation lines, 2,480 other invalid lines, and 2,817 sales matched to a later cancellation (kept until the cancellation date) |
| Panel | 373 days × 3,786 SKUs |
| Modelled | 1,092 SKUs selected using data up to 2011-07-21 only: 950 lumpy, 136 erratic, 6 intermittent |

The raw data is **not** committed: `make data` downloads it and verifies the checksum. Every preprocessing
decision is documented in [DATA_PIPELINE.md](DATA_PIPELINE.md), [DATA_AUDIT.md](DATA_AUDIT.md),
[DATA_DICTIONARY.md](DATA_DICTIONARY.md) and [DECISION_LOG.md](DECISION_LOG.md).

## Methodology

- **Splits:** validation origins 2011-07-21 and 2011-08-18 (tuning only); test origins 2011-09-15,
  2011-10-13 and 2011-11-10. Each origin is followed by a 28-day window, and the test windows were never used
  for any decision.
- **Point-in-time data:** at origin *o* the panel contains only what was known at *o*. Cancellations made after
  *o* are reversed, and the operating calendar and SKU metadata are estimated from history up to *o*.
- **Models:**

  | Family | Model | Notes |
  |---|---|---|
  | Baseline | Naive, Seasonal Naive (7), Moving Average (window 56, tuned) | estimated on open days |
  | Statistical | AutoARIMA (weekly, statsforecast) | per SKU, on open days |
  | Machine learning | Random Forest, XGBoost (Tweedie), LightGBM (Tweedie) | global, direct multi-horizon, tuned on validation |
  | Deep learning | LSTM (PyTorch) | global, 56-day window, log1p input, softplus output, Tweedie loss, closed days masked |

- **Tuning:** small grids, scored by mean validation WRMSSE ([experiments/tuning/](experiments/tuning)).
  The LSTM default was kept because no trial beat it.
- **Metrics:** WRMSSE is adapted to three levels: total, demand class and SKU. It is **not comparable to
  official M5 scores**. MAPE is computed only where y > 0, and its coverage is reported.
- **Statistics:**
  - DM tests on daily loss with a Newey–West variance (lag 7) and the Harvey–Leybourne–Newbold correction,
    Holm-adjusted;
  - 500 paired SKU-bootstrap resamples;
  - Wilcoxon signed-rank and Friedman tests on per-SKU RMSSE.
- **Inventory:**
  - safety stock targets a **fill rate**, using either the normal loss function or empirical cumulative
    errors from earlier windows;
  - three policies per model are compared over the 3 test windows: a static baseline, model + normal safety
    stock, and model + empirical safety stock;
  - costs are compared at the target service level and at matched fill rate, with sensitivity to lead time
    (1, 3, 7 days) and to 27 cost scenarios.

Full design: [research/methodology.md](research/methodology.md),
[research/experimental_design.md](research/experimental_design.md).

## Inventory optimization

`configs/inventory.yaml` holds every parameter. **None of them come from the retailer**: the dataset has no
stock, cost or lead-time data.

| Parameter | Default (assumption) |
|---|---|
| Lead time / review period | 3 / 7 days |
| Target fill rate | 0.95 (configurable; grid 0.80–0.99) |
| Unit cost | 60% of price |
| Holding cost | 25% of unit cost per year |
| Ordering cost | £15 per order line |
| Stockout penalty | 50% of price per lost unit |

The simulated costs are for **relative comparison between policies only**. They are not the retailer's
operating costs. Known gap (ISSUE-013): no policy reaches the 95% fill-rate target. 54–65% of the lost units
fall on days when a single day's demand exceeds the whole order-up-to level, that is, wholesale spikes.

## Installation

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/) (or pip). On macOS, run `brew install libomp`
for XGBoost and LightGBM.

```bash
git clone https://github.com/DarenAnanta/demand-forecasting-ai.git && cd demand-forecasting-ai
make setup                # .venv + requirements-dev.txt
cp .env.example .env      # optional locally; required for Docker (POSTGRES_PASSWORD)
```

## Usage

```bash
make data          # download + preprocess + validation
make eda           # EDA figures
make tune          # optional: re-run tuning on the validation origins (~1.5 h, Apple M4)
make experiment    # 8 models x 5 origins, saves backtest + production models
make ablation      # ablation variants on the test origins
make evaluate      # tables, statistical tests, figures -> experiments/results/
make inventory     # inventory simulation -> experiments/results/
make test          # tests with coverage;  make lint

make demo          # API + dashboard in the background (separate demo DB); stop with: make demo-stop
make api           # http://127.0.0.1:8000/docs
make dashboard     # http://127.0.0.1:8501 (second terminal)
make mlflow        # MLflow UI on http://127.0.0.1:5001 (stored runs)
```

**Demo walkthrough:** [DEMO_GUIDE.md](DEMO_GUIDE.md) (in Indonesian) covers start-up, every page, a 15-minute demo script and troubleshooting.

**Docker** (tested with colima; verification log in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)): run
`make data experiment` first, then `make docker-up` to start PostgreSQL, the API and the dashboard. The data
and models are mounted read-only and are not baked into the image.

## API documentation

Interactive docs are at `http://127.0.0.1:8000/docs`. The endpoints below use the prefix `/api/v1`, except `/health`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, run tag, models available in backtest and future mode |
| GET | `/overview` | KPIs, daily totals, origins, recommended model, operating calendar |
| GET | `/products`, `/products/{sku}` | SKU list with filters and search; daily history |
| GET | `/models` | models, availability per mode, tuned parameters, test metrics |
| POST | `/forecast` | `{sku, model, horizon≤28, mode: backtest\|future}`: forecast from the saved model, plus actuals and metrics in backtest mode |
| GET | `/backtest/{sku}` | stored rolling-origin predictions of all models |
| GET | `/evaluation` | evaluation tables, statistical tests, model selection, ablation |
| POST | `/inventory/optimize` | one SKU: safety stock (`ss_method`: empirical or normal), ROP, order quantity, risks, and a simulation in backtest mode |
| GET | `/inventory/risk` | portfolio table for all SKUs |
| GET | `/inventory/summary` | policy comparison, matched-fill costs, sensitivity, tests |
| GET | `/experiments`, `/experiments/manifest` | tracked runs; reproducibility record of the served run |
| GET | `/predictions/log` | recent API requests |
| GET | `/about` | methodology, assumptions, limitations, references |

```bash
curl -X POST 127.0.0.1:8000/api/v1/forecast -H 'Content-Type: application/json' \
     -d '{"sku": "85123A", "model": "xgboost", "horizon": 28, "mode": "future"}'
```

## Screenshots

The screenshots below show the dashboard running against the real `v2` artifacts. They were captured with
`scripts/take_screenshots.py`.

| Overview | Demand Forecasting |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Forecasting](docs/screenshots/forecasting.png) |
| **Model Evaluation** | **Inventory Optimization** |
| ![Evaluation](docs/screenshots/evaluation.png) | ![Inventory](docs/screenshots/inventory.png) |

More: [Data Explorer](docs/screenshots/data_explorer.png),
[Experiment Tracking](docs/screenshots/experiments.png), [About](docs/screenshots/about.png).

## Repository structure

```
app/backend      FastAPI (main.py, schemas.py, store.py, settings.py)
app/frontend     Streamlit dashboard (app.py, views/, api_client.py, ui.py)
configs/         default.yaml, tuned.yaml (validation tuning), inventory.yaml (assumptions)
data/            raw/ interim/ processed/                   (git-ignored)
artifacts/       models/, results/, logs/                    (git-ignored)
docs/            dataset assessment, EDA findings, deployment log, screenshots
experiments/     results/ (generated tables), tuning/ (tuning trials)
notebooks/       01_eda.ipynb, 02_results.ipynb (executed)
reports/figures  figures used in the documentation
research/        literature review, research gap, methodology, experimental design, bibliography.bib
scripts/         download, prepare, eda, tune, run_experiments, evaluate, run_inventory, ...
src/             data, features, models, forecasting, evaluation, inventory, storage, utils
tests/           pytest suite
```

Project logs: [PROGRESS_LOG.md](PROGRESS_LOG.md), [DECISION_LOG.md](DECISION_LOG.md),
[ISSUES_LOG.md](ISSUES_LOG.md), [CHANGELOG.md](CHANGELOG.md), and the final status report
[FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md).

## Limitations

- **Data and test period**
  - One retailer and 373 days of history, so yearly seasonality is seen only once.
  - The three test windows cover the pre-Christmas ramp (September–December 2011).
  - Three 28-day windows give limited statistical power (see the wide CIs).
- **Demand measurement**
  - Demand is approximated by net sales. Stock-outs in the source data cannot be observed (censored demand).
  - New SKUs (cold start) are excluded by the selection rule.
- **Metric:** WRMSSE is adapted to three levels, so the scores cannot be compared with official M5 results.
- **Models**
  - Tuning used small grids on two validation origins.
  - The LSTM was refitted for only 1–2 epochs at four of the five origins (validation loss was lowest after
    epoch 1), so its result may depend on training settings.
  - All models produce point forecasts only.
- **Inventory**
  - The inventory parameters are assumptions.
  - No policy reaches the 95% fill-rate target.
  - The cost ranking at the target service level mostly reflects stock levels, not forecast quality.
- **Replication:** an M5 replication was not possible (no Kaggle access).

## Future work

- Probabilistic forecasts (quantile GBMs, DeepAR-type models) and policies optimised on the forecast distribution.
- Intermittent-demand methods (Croston, SBA, TSB) and spike-aware safety stock for wholesale orders.
- More origins (or a second dataset such as M5) for stronger tests; forecast combinations.
- Scheduled retraining and authentication for the API.

## References

The full list, with checked DOIs, is in [research/bibliography.bib](research/bibliography.bib).

- Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4
- Syntetos, A. A., Boylan, J. E., & Croston, J. D. (2005). On the categorization of demand patterns. *Journal of the Operational Research Society*, 56(5), 495–503. https://doi.org/10.1057/palgrave.jors.2601841
- Goltsos, T. E., Syntetos, A. A., Glock, C. H., & Ioannou, G. (2022). Inventory – forecasting: Mind the gap. *European Journal of Operational Research*, 299(2), 397–419. https://doi.org/10.1016/j.ejor.2021.07.040
- Fildes, R., Ma, S., & Kolassa, S. (2022). Retail forecasting: Research and practice. *International Journal of Forecasting*, 38(4), 1283–1318. https://doi.org/10.1016/j.ijforecast.2019.06.004

## Publication

A journal manuscript based on this project is in preparation. The manuscript itself is not part of this
repository; the code, configuration, tuning logs, tests and result tables needed to reproduce its numbers are.

## Author

**Daren Ananta**, Informatics Engineering (Teknik Informatika), UIN Maulana Malik Ibrahim Malang, Indonesia.
GitHub: [@DarenAnanta](https://github.com/DarenAnanta)

## License

Code: MIT ([LICENSE](LICENSE)). Data: UCI Online Retail, CC BY 4.0, not redistributed here.

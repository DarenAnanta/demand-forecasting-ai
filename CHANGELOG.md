# Changelog

Format based on [Keep a Changelog](https://keepachangelog.com/).

## [2.0.1] — 2026-12-13 (demo preparation)

### Added
- `DEMO_GUIDE.md`: start/stop commands, every dashboard page, a 15-minute demo script, API examples, troubleshooting, test evidence.
- `scripts/demo.sh` and `make demo` / `demo-stop` / `demo-status`: prerequisite check, API + dashboard in the background, separate demo database `artifacts/demo/dfai_demo.db`, ports configurable with `API_PORT` / `UI_PORT`.
- Inventory page: expander with every simulation assumption and the simulation rules (policy, baseline, costs, ROP meaning); notes that the policy comparison is pre-computed with the default assumptions and that the projected stock below zero means shortfall.
- Experiment Tracking: caption explaining that `created_at` is the sync time (ISSUE-024).

### Changed
- Forecasting and inventory pages default to the recommended model (XGBoost) instead of LightGBM.
- `docker-compose.yml`: host ports configurable (`API_PORT`, `UI_PORT`; defaults unchanged).
- `make mlflow` binds 127.0.0.1:5001 (port 5000 is taken by AirPlay Receiver on macOS, ISSUE-026).
- `scripts/take_screenshots.py`: `DASHBOARD_URL` and `SCREENSHOT_DIR` overrides.

## [2.0.0] — 2026-12-13 (branch `fix/v2-methodology`)

Methodology fixes from `PROJECT_AUDIT_REPORT.md`; all results regenerated (run `v2`). v1 is tagged
`v1-audit-baseline` and backed up in `artifacts/backup_v1_2026-12-12/`.

### Fixed
- Cancellation look-ahead: sales cancelled after the forecast origin are kept at that origin (point-in-time panel, `cancel_adjustments.parquet`); SKU selection and metadata as of the first validation origin (ISSUE-015).
- Unfair comparison: an operating calendar (closed Saturdays, bank holidays, year-end shutdown) is learned from history and applied to every model, so all models forecast 0 on closed days (ISSUE-016).
- Fill rate vs target mismatch: safety stock now targets the fill rate (normal loss function and empirical out-of-sample errors) (ISSUE-013, still open as a reported limitation).
- `src/models/` was excluded by `.gitignore` (ISSUE-020).
- Empty Experiment Tracking page under PostgreSQL: runs are synced at API start-up (ISSUE-017).

### Added
- Protocol with 2 validation and 3 test origins; controlled tuning on validation only (`scripts/tune.py`, `configs/tuned.yaml`).
- LSTM v2 (log1p input, Tweedie loss, closed days masked, refit at the best epoch).
- Diebold–Mariano tests (HAC, HLN, Holm), paired SKU-bootstrap CIs, Wilcoxon with rank-biserial effect size and direction, residual analysis, cumulative horizons 7/14/28, ablation study, and a model-selection rule fixed before the final run.
- Inventory: three policies per model, matched-fill comparison, lead-time and cost sensitivity, per-window fill rates and spike diagnostics.
- Model versioning (`artifacts/models/<tag>/{backtest,production}` + `manifest.json`); the API serves real backtest and production models.
- Docker verified with colima (`docs/DEPLOYMENT.md`); `.dockerignore`, healthchecks, non-root image.
- `ruff`, coverage, GitHub Actions workflow (not yet run: no remote), `scripts/take_screenshots.py`.
- `docs/DATASET_ASSESSMENT.md` (UCI kept as the main dataset; M5 blocked), README and research documents rewritten.

### Changed
- `ISSUES_AND_SOLUTIONS.md` renamed `ISSUES_LOG.md`; `FINAL_REPORT.md` archived to `docs/archive/FINAL_REPORT_v1.md`.
- API version 2.0.0: `ss_method`, `/experiments/manifest`, availability per mode; CORS restricted to the dashboard origin.

## [1.0.0] — 2026-12-12

### Added
- Project audit, plan, progress/issue/decision logs.
- Data pipeline for UCI Online Retail: checksum-verified download, cleaning with cancellation matching, daily SKU panel, leakage-free SKU selection, Syntetos–Boylan demand classes.
- EDA script, 9 figures, written findings, executed notebook.
- Forecasting engine: common `Forecaster` interface; Naive, Seasonal Naive, Moving Average, AutoARIMA, Random Forest, XGBoost, LightGBM, LSTM.
- Origin-based leakage-safe feature builder (direct multi-horizon).
- Rolling-origin backtester (3 origins × 28 days), SQL + MLflow tracking.
- Metrics: MAE, RMSE, MAPE (y>0), sMAPE, WAPE, RMSSE, adapted WRMSSE; Friedman and Holm-corrected Wilcoxon tests.
- Inventory engine: safety stock, ROP, (R, S) order-up-to, EOQ, stockout probability, overstock flag, lost-sales cost simulation, service-level sweep.
- FastAPI backend (14 endpoints) with out-of-process PyTorch inference.
- Streamlit dashboard (7 pages).
- pytest suite; Dockerfile and docker-compose (untested locally); Makefile.
- Research documents, verified bibliography, paper draft.

### Changed
- Dataset switched from M5 (Kaggle access blocked) to UCI Online Retail; M5-specific metric hierarchy adapted.

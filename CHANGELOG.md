# Changelog

Format based on [Keep a Changelog](https://keepachangelog.com/).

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

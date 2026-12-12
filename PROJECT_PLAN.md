# PROJECT PLAN — Machine Learning-Based Demand Forecasting and Inventory Optimization

> **Update 2026-12-12:** dataset diganti dari M5 ke **UCI Online Retail** (lihat DECISION_LOG D-008). Bagian 1–3 di bawah ditulis saat audit awal untuk M5; desain aktual (origin 2011-09-15/10-13/11-10, 1.075 SKU, WRMSSE 3 level) ada di `research/experimental_design.md`. Semua tahap selesai — lihat FINAL_REPORT.md.

> Dokumen perencanaan hidup. Diperbarui setiap tahap selesai. Status aktual ada di `PROGRESS_LOG.md`.

## 1. Hasil Audit Environment (2026-12-12)

| Komponen | Temuan | Implikasi |
|---|---|---|
| Direktori kerja | Kosong (proyek baru) | Tidak ada file yang berisiko tertimpa |
| OS / Hardware | macOS (Darwin 25.6), Apple M4, 10 core, **16 GB RAM**, ±113 GB disk kosong | M5 penuh (~59 juta baris long-format) muat jika dtype di-downcast; model berat perlu subset/sampling |
| Python sistem | 3.9.6 (usang) | Tidak dipakai |
| Python proyek | 3.12.13 via `uv` → `.venv/` | Kompatibilitas wheel terbaik untuk LightGBM/XGBoost/PyTorch |
| Package manager | `uv` 0.11, `pip3`, Homebrew | `uv pip` dipakai untuk instal cepat & reprodusibel |
| Git | 2.55 | Repo diinisialisasi (`main`) |
| Docker | **Tidak terpasang** | Dockerfile/compose tetap ditulis, tetapi tidak dapat diuji lokal → dicatat sebagai keterbatasan |
| PostgreSQL | **Tidak terpasang** | Layer DB memakai SQLAlchemy: SQLite default lokal, PostgreSQL via `DATABASE_URL` (docker-compose) |
| libomp | Tidak terpasang | Mungkin dibutuhkan LightGBM/XGBoost di macOS — dicek saat instalasi |
| Kaggle CLI | Tidak terpasang | Kaggle MCP adalah jalur utama |
| Kaggle MCP | Tersedia; `get_competition` berhasil; **`list/download` → `Unauthenticated`** | **BLOCKED**: perlu re-autentikasi via `/mcp` oleh pengguna |

Tool MCP aktual yang relevan (nama di harness ini): `mcp__kaggle__download_competition_data_files(request.competitionName)`, `mcp__kaggle__download_competition_data_file(request.competitionName, request.fileName)`, `mcp__kaggle__list_competition_data_files`. Lisensi data: *"Subject to Competition Rules"*.

## 2. Arsitektur Sistem

```
            ┌────────────────────── Offline / Research ──────────────────────┐
 data/raw ─▶│ src/data (load, downcast, melt → parquet)                       │
 (M5 CSV)   │ src/features (lag/rolling/kalender/harga, leakage-safe)        │
            │ src/models (naive, snaive, MA, ARIMA, RF, XGB, LGBM, LSTM)     │
            │ src/forecasting (backtest rolling-origin, recursive/direct)    │
            │ src/evaluation (MAE, RMSE, MAPE*, WAPE, RMSSE, WRMSSE)         │
            │ src/inventory (safety stock, ROP, (s,Q)/order-up-to, simulasi)  │
            │ experiments/ + MLflow (config, metrik, artefak)                │
            └──────────────────────────────┬──────────────────────────────────┘
                                           │ data/processed/*.parquet, models/*.pkl, DB
                    ┌──────────────────────▼─────────────────┐
                    │ app/backend — FastAPI + Pydantic        │
                    │  /series /forecast /metrics /inventory  │
                    │  /experiments  (SQLAlchemy → SQLite/PG) │
                    └──────────────────────┬─────────────────┘
                                           │ HTTP (JSON)
                    ┌──────────────────────▼─────────────────┐
                    │ app/frontend — Streamlit (7 halaman)    │
                    └────────────────────────────────────────┘
```

Prinsip: **Forecasting Engine** (`src/forecasting`, `src/models`) dan **Inventory Engine** (`src/inventory`) terpisah; integrasi hanya melalui kontrak data (DataFrame forecast: `id, date, horizon, yhat` + estimasi ketidakpastian). Frontend tidak mengakses file langsung — semua melalui API.

## 3. Desain Eksperimen (ringkas — detail di `research/experimental_design.md`)

- **Data**: `sales_train_evaluation.csv` (d_1–d_1941) bila tersedia.
- **Test holdout**: d_1914–d_1941 (28 hari; ground truth publik = periode validasi M5).
- **Backtest rolling-origin**: 3 origin (cutoff d_1857, d_1885, d_1913), horizon 28; tuning hanya di origin non-test.
- **Horizon**: utama 28; analisis 1–7, 8–14, 15–28.
- **Skala**: dev subset (1 store / 1 dept) → full 30.490 series untuk baseline + LightGBM; RF/XGB/ARIMA/LSTM pada sampel terstratifikasi + level agregat (alasan: biaya komputasi di 16 GB RAM) — keterbatasan dicatat eksplisit.
- **Metrik**: MAE, RMSE, MAPE (hanya y>0) / sMAPE, WAPE, RMSSE, WRMSSE (12 level, bobot dolar 28 hari terakhir train).
- **Inventory**: simulasi harian periodic-review order-up-to; baseline (moving average + safety stock statis) vs forecast-based; parameter = asumsi eksplisit di `configs/inventory.yaml`.

## 4. Roadmap

| # | Tahap | Output kunci | Status |
|---|---|---|---|
| 1 | Audit & planning | PROJECT_PLAN.md, struktur, venv, log | [COMPLETED] |
| 2 | Data acquisition | data/raw/*, DATA_DICTIONARY/AUDIT/PIPELINE.md | [COMPLETED] — UCI Online Retail (D-008) |
| 3 | EDA | notebooks/01_eda.ipynb, reports/figures, docs/EDA_FINDINGS.md | [COMPLETED] |
| 4 | Research design | research/*.md, bibliography.bib | [COMPLETED] |
| 5 | Model development | src/models/*, scripts/run_experiment.py | [COMPLETED] |
| 6 | Evaluation | experiments/results, tabel perbandingan | [COMPLETED] |
| 7 | Inventory optimization | src/inventory/*, hasil simulasi | [COMPLETED] |
| 8 | Application | FastAPI + Streamlit | [COMPLETED] |
| 9 | Software engineering | tests/, logging, config | [COMPLETED] |
| 10 | Docs & GitHub | README, Dockerfile, LICENSE | [COMPLETED] |
| 11 | Paper | research/paper_draft.md | [COMPLETED] |
| 12 | Final validation | FINAL_REPORT.md | [COMPLETED] |

## 5. Risiko & Mitigasi

| Risiko | Mitigasi |
|---|---|
| RAM 16 GB vs 59 juta baris × fitur | dtype int16/float32/category, parquet, fitur bertahap per store |
| ARIMA/LSTM lambat pada 30k series | Sampel terstratifikasi + agregat; dinyatakan sebagai keterbatasan |
| Docker/PostgreSQL tidak tersedia | SQLite fallback; compose ditulis tetapi ditandai "belum diuji lokal" |
| Parameter inventory tidak ada di M5 | Semua asumsi di config, dipisah dari data asli |
| Leakage fitur | Semua lag ≥ horizon (direct) atau recursive; unit test leakage |

> **Archived (v1, 2026-12-12).** Superseded by `FINAL_PROJECT_REPORT.md` (v2). Numbers below refer to run `main` (v1), which had a cancellation look-ahead and an unfair calendar treatment; see ISSUES_LOG ISSUE-015/016.

# FINAL REPORT — Demand Forecasting & Inventory Optimization AI

Tanggal: 2026-12-12 · Run eksperimen: `main` · Lingkungan: macOS, Apple M4, 16 GB RAM, Python 3.12.13

## 1. Fitur yang berhasil dibuat

| Komponen | Status | Bukti |
|---|---|---|
| Pipeline data (download + checksum, cleaning, panel harian, seleksi SKU tanpa look-ahead) | ✅ | `scripts/prepare_data.py`, `data/processed/data_report.json` |
| EDA (9 figur + interpretasi + notebook tereksekusi) | ✅ | `docs/EDA_FINDINGS.md`, `notebooks/01_eda.ipynb` |
| Demand Forecasting Engine (8 model, antarmuka bersama) | ✅ | `src/models/`, `src/features/`, `src/forecasting/` |
| Evaluasi (7 metrik, per horizon/kelas/tier, Friedman + Wilcoxon-Holm, bias) | ✅ | `experiments/results/RESULTS.md` |
| Inventory Optimization Engine (SS, ROP, (R,S), EOQ, risiko stockout/overstock, simulasi biaya, sweep service level) | ✅ | `src/inventory/`, `inventory_summary.json` |
| Experiment tracking (SQL + MLflow, 24 run utama + 8 run dev) | ✅ | `artifacts/dfai.db`, `mlflow.db` |
| Backend FastAPI (14 endpoint, validasi Pydantic, OpenAPI) | ✅ | `app/backend/`, `/docs` |
| Dashboard Streamlit (7 halaman, semua lewat API) | ✅ | `app/frontend/`, `docs/screenshots/` |
| Automated tests | ✅ 51/51 lulus | `tests/` |
| Docker / docker-compose (PostgreSQL) | ⚠️ ditulis, **tidak diuji** | Docker tidak terpasang |
| Draft paper | ✅ | `research/paper_draft.md` |

## 2. Model yang berhasil dijalankan

Kedelapan model dijalankan pada 1.075 SKU × 3 origin (2011-09-15, 10-13, 11-10) × 28 hari: Naive, Seasonal Naive, Moving Average, AutoARIMA, Random Forest, XGBoost, LightGBM, LSTM. Model origin terakhir disimpan di `artifacts/models/` dan dilayani API.

## 3. Hasil evaluasi aktual (test window 2011-11-11 – 2011-12-08)

| Model | MAE | RMSE | WAPE | RMSSE | WRMSSE* | Train s | Infer s |
|---|---|---|---|---|---|---|---|
| Naive | 20.06 | 67.63 | 1.590 | 1.079 | 1.300 | 0.0 | 0.0 |
| Seasonal Naive | 15.24 | 56.33 | 1.208 | 1.040 | 0.774 | 0.0 | 0.0 |
| Moving Average | 12.44 | 41.56 | 0.986 | 0.824 | 0.955 | 0.0 | 0.0 |
| AutoARIMA | 12.47 | 41.24 | 0.989 | 0.830 | 0.916 | – | 216.5 |
| Random Forest | 13.05 | 42.21 | 1.035 | 0.836 | 0.670 | 87.6 | 0.08 |
| XGBoost | 12.05 | 41.74 | 0.955 | 0.812 | 0.627 | 18.3 | 0.05 |
| LightGBM | 12.00 | 41.63 | 0.951 | 0.811 | 0.621 | 21.8 | 0.21 |
| LSTM | 11.92 | 39.58 | 0.945 | 0.824 | 0.626 | 186.9 | 0.04 |

\*WRMSSE adaptasi 3 level.

Ringkasan:
- **RQ1:** XGBoost, LightGBM, dan LSTM lebih baik dari AutoARIMA secara signifikan (p < 1e-4, Holm), tetapi efek per-SKU kecil (median ΔRMSSE ≈ −0,01).
- **Ranking bergantung metrik:** MAPE justru mengunggulkan MA dan ARIMA.
- **RQ2:** ML unggul pada SKU erratic serta volume sedang/tinggi; MA menang pada SKU volume rendah.
- **RQ3:** efek horizon lemah; siklus mingguan lebih dominan.

## 4. Hasil inventory optimization (simulasi, asumsi biaya)

- Pada target SL 95%, Random Forest tampak termurah (−6,6%), tetapi karena over-forecast (fill rate lebih tinggi).
- **Pada fill rate yang disamakan:** XGBoost −2,8%, LightGBM −2,0%, LSTM +1,9% vs baseline MA28 statis.
- Korelasi Spearman WRMSSE–biaya ρ = 0,50 (p = 0,21) → tidak signifikan.
- Semua kebijakan tidak mencapai target fill rate 95% (0,875–0,909).
- **Kesimpulan:** optimasi memberi penghematan kecil untuk model boosting saja; klaim "optimasi berhasil" secara umum **tidak** didukung.

## 5. Status testing

- `pytest`: **51 passed**, 1 warning eksternal (starlette). Cakupan: cleaning, panel, kalender, fitur (termasuk uji leakage), 8 model (LSTM di subprocess), metrik, inventory (konservasi stok, formula, biaya), backtest (bukti truncation), API (16 skenario).
- Uji manual: 14 endpoint via curl dengan artefak nyata. Forecast API identik dengan prediksi eksperimen (|Δ| ≤ 0,0005).
- Dashboard: 7 halaman + interaksi diuji dengan Streamlit AppTest (0 exception, 0 error) dan screenshot Chrome headless.

## 6. Status deployment

- Lokal: `make api` + `make dashboard` berjalan, keduanya bind ke 127.0.0.1.
- Docker: Dockerfile + compose (API, dashboard, PostgreSQL) ditulis **tetapi belum pernah dibangun/dijalankan**. Driver PostgreSQL (`psycopg`) hanya dipasang di image.

## 7. Status dokumentasi

README (EN), PROJECT_PLAN, DATA_DICTIONARY, DATA_AUDIT, DATA_PIPELINE, EDA_FINDINGS, research/* (5 dokumen + bibliography 26 entri, DOI terverifikasi), PROGRESS_LOG, ISSUES_AND_SOLUTIONS (14 isu), DECISION_LOG (20 keputusan), CHANGELOG, LICENSE (MIT + catatan lisensi data CC BY 4.0).

## 8. Status draft paper

`research/paper_draft.md` lengkap (abstract s.d. references): semua angka dari run `main`, hasil simulasi dipisahkan dari hasil aktual, hipotesis yang tidak didukung dilaporkan apa adanya (H1c lemah, H1d parsial, H1e tidak didukung). Belum melalui review manusia.

## 9. Kendala, solusi, dan yang belum selesai

| Kendala | Solusi | Status |
|---|---|---|
| Kaggle MCP tidak terautentikasi (M5) | Dataset diganti ke UCI Online Retail atas instruksi pengguna | Selesai (diganti) |
| libomp tidak ada (XGBoost) | `brew install libomp` | Selesai |
| Segfault/deadlock torch × LightGBM (OpenMP) | Isolasi proses (subprocess + worker API) | Selesai |
| Bias timing karena proses paralel | Run diulang berurutan | Selesai |
| Bug `days_of_cover`, deprecation pandas/numpy & Streamlit | Diperbaiki, pipeline diverifikasi identik | Selesai |
| Streamlit terbuka ke jaringan | Bind localhost | Selesai |
| Docker tidak terpasang | Konfigurasi ditulis, belum diuji | **Belum** |
| Fill rate < target; σ sensitif pesanan besar | Didokumentasikan, perbandingan matched-fill | **Keterbatasan** |
| Hyperparameter belum di-tuning | Sengaja (hindari overfit test) | **Keterbatasan** |

Catatan: repository belum di-commit. Git sudah diinisialisasi dan dry-run `git add` sudah dicek (141 file, tanpa data/artefak/credential/path absolut). Commit dan push menunggu persetujuan pengguna.

## 10. Rekomendasi pengembangan

1. Forecast probabilistik (LightGBM kuantil / DeepAR) → safety stock berbasis kuantil, untuk mengatasi fill rate < target.
2. Baseline intermittent (Croston/SBA/TSB) untuk SKU lumpy volume rendah, tempat MA saat ini paling kuat.
3. Tuning dengan nested rolling origin + kombinasi forecast (LightGBM + LSTM).
4. Replikasi pada M5 setelah akses Kaggle tersedia, untuk menguji generalisasi.
5. Uji Docker/PostgreSQL di mesin yang mendukung; CI (GitHub Actions) untuk pytest.
6. React frontend + autentikasi bila menjadi produk.

## 11. Cara menjalankan ulang

```bash
make setup && make pipeline   # data → EDA → eksperimen (~25 menit) → evaluasi → inventory
make test
make api        # terminal 1 → http://localhost:8000/docs
make dashboard  # terminal 2 → http://localhost:8501
```

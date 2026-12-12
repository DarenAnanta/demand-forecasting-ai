# PROGRESS LOG

Status: [COMPLETED] [IN PROGRESS] [BLOCKED] [PENDING]

---

## 2026-12-12 — Tahap 1: Project Audit & Planning — [COMPLETED]

**Aktivitas**
- Audit direktori (kosong), OS/hardware (Apple M4, 16 GB RAM), Python, Git, package manager.
- Pemeriksaan Kaggle MCP: tool `download_competition_data_files`, `download_competition_data_file`, `list_competition_data_files` tersedia.
- Inisialisasi git (`main`), struktur direktori, `.venv` Python 3.12.13 via `uv` + paket inti (pandas, numpy, pyarrow, pyyaml, matplotlib, pytest).

**File dibuat**: `PROJECT_PLAN.md`, `PROGRESS_LOG.md`, `ISSUES_AND_SOLUTIONS.md`, `DECISION_LOG.md`, `.gitignore`, struktur `src/ app/ data/ tests/ ...`

**Hasil**: Environment siap; arsitektur dan roadmap tersusun.

**Error**: Kaggle MCP `list_competition_data_files` → `Unauthenticated`; `authorize` → "needs you to sign in again (run /mcp)". Lihat ISSUE-001.

**Berikutnya**: Tahap 2 (data acquisition) — menunggu re-autentikasi Kaggle oleh pengguna.

---

## 2026-12-12 — Tahap 2: Data Acquisition — [COMPLETED] (dataset diganti)

**Aktivitas**: Kaggle MCP terblokir (ISSUE-001). Atas instruksi pengguna, dataset diganti ke UCI Online Retail (id 352, CC BY 4.0) — D-008. Unduh zip (23,7 MB), verifikasi SHA-256, ekstrak, konversi ke Parquet, cleaning, panel harian, seleksi SKU tanpa look-ahead.
**File**: `src/data/{download,load,clean,calendar,panel}.py`, `scripts/{download_data,prepare_data}.py`, `configs/default.yaml`, `DATA_DICTIONARY.md`, `DATA_AUDIT.md`, `DATA_PIPELINE.md`.
**Hasil**: 541.909 → 518.076 baris bersih; panel 3.786 SKU × 373 hari; 1.075 SKU terpilih (68% revenue).
**Error**: ISSUE-004 (`Description` campuran tipe) → diselesaikan.

---

## 2026-12-12 — Tahap 3: EDA — [COMPLETED]

**File**: `scripts/run_eda.py`, `reports/figures/01–09`, `reports/eda_stats.json`, `docs/EDA_FINDINGS.md`, `notebooks/01_eda.ipynb` (dieksekusi).
**Hasil**: musiman mingguan kuat (F_s = 0,69), tren Q4, 87% SKU lumpy, harga bertingkat (bukan elastisitas), toko tutup pada Sabtu & bank holiday.

---

## 2026-12-12 — Tahap 4: Research Design — [COMPLETED]

**File**: `research/{literature_review,research_gap,methodology,experimental_design}.md`, `research/bibliography.bib` (26 entri; 22 DOI diverifikasi via Crossref/DataCite).

---

## 2026-12-12 — Tahap 5–6: Model Development & Evaluation — [COMPLETED]

**Aktivitas**: 8 model modular (`src/models/`), fitur origin-based (`src/features/build.py`), backtester rolling-origin, metrik + uji statistik. Dev run 100 SKU → run utama 1.075 SKU × 3 origin × 8 model (≈25 menit), DB + MLflow.
**Hasil**: WRMSSE test terbaik LightGBM 0,621 (LSTM 0,626, XGBoost 0,627; AutoARIMA 0,916). Keunggulan per-SKU vs AutoARIMA signifikan tetapi kecil.
**Error**: ISSUE-005 (segfault/deadlock OpenMP torch vs LightGBM) → isolasi proses; ISSUE-006 (libomp) → brew; ISSUE-007 (timing bias karena proses paralel) → run diulang berurutan.

---

## 2026-12-12 — Tahap 7: Inventory Optimization — [COMPLETED]

**File**: `src/inventory/{policy,simulation,service}.py`, `configs/inventory.yaml`, `scripts/run_inventory.py`.
**Hasil**: pada fill rate yang disamakan, kebijakan XGBoost/LightGBM 2,8%/2,0% lebih murah dari baseline; LSTM +1,9%; korelasi akurasi–biaya tidak signifikan. Semua fill rate < target 95%.

---

## 2026-12-12 — Tahap 8–9: Application & Software Engineering — [COMPLETED]

**File**: `app/backend/{main,schemas,store,settings}.py`, `src/models/torch_worker.py`, `app/frontend/{app,api_client,ui}.py`, `app/frontend/views/*.py` (7 halaman), `src/storage/db.py`, `tests/` (51 test).
**Hasil**: 14 endpoint diuji manual (curl) + otomatis (TestClient); forecast API identik dengan prediksi tersimpan (selisih ≤ 0,0005); 7 halaman diuji dengan Streamlit AppTest (0 exception) + screenshot.
**Error & solusi**: `days_of_cover` gagal untuk input skalar → ditulis ulang; DeprecationWarning `Timestamp + Timedelta` (pandas 2.3 × numpy 2.5) → `pd.DateOffset`; `use_container_width` deprecated → `width="stretch"`; Streamlit terbuka ke jaringan → dikunci ke localhost.

---

## 2026-12-12 — Tahap 10–12: Docs, Paper, Final Validation — [COMPLETED]

**File**: `README.md`, `CHANGELOG.md`, `LICENSE`, `Dockerfile`, `docker-compose.yml`, `Makefile`, `requirements*.txt`, `.env.example`, `research/paper_draft.md`, `notebooks/02_results.ipynb`, `FINAL_REPORT.md`.
**Status**: 51/51 test lulus; tidak ada path absolut, credential, atau data mentah di kandidat Git. Docker **belum diuji** (tidak terpasang).
**Berikutnya**: lihat FINAL_REPORT.md — rekomendasi pengembangan.

---

## 2026-12-12 — Audit Progres Menyeluruh — [COMPLETED]

**Aktivitas**: Audit berbasis kode, data, dan pengujian langsung (tanpa mengubah kode, tanpa training). Detail: `PROJECT_AUDIT_REPORT.md`.
**Terverifikasi**: metrik dihitung ulang dari prediksi mentah (selisih ≤ 4e-6); 22/22 DOI valid; 51 test lulus; 14 endpoint dan 7 halaman berfungsi (API diuji pada salinan DB); tidak ada secret.
**Temuan baru (belum tercatat sebelumnya)**:
- Baseline (AutoARIMA/MA) menaruh 13–14% forecast di hari Sabtu (toko tutup); AutoARIMA datar pada 41,4% SKU → perbandingan RQ1 bias ke ML.
- Look-ahead kecil di cleaning: penjualan sebelum origin dihapus oleh pembatalan sesudah origin (0,016–0,064% unit historis).
- LSTM nyaris tidak belajar (val RMSE berubah ~1%).
- Draft paper: klaim pesanan 80.995 unit salah, abstract vs §6.1 tidak konsisten, 1 referensi tidak dikutip.
- Docker: tanpa `.dockerignore`; mode PostgreSQL membuat halaman Experiments kosong. Belum ada commit/CI.
**Status tahap yang direvisi**: Tahap 7 (kalibrasi), 10 (deployment), 11 (paper) → [IN PROGRESS].
**Skor rata-rata**: ≈ 69/100. **Berikutnya**: menunggu instruksi pengguna (rekomendasi P0-1 s.d. P0-4 di laporan audit).

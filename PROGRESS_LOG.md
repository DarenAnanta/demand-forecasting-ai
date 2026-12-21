# PROGRESS LOG

Status: [COMPLETED] [IN PROGRESS] [BLOCKED] [PENDING]

---

## 2026-12-12 — Tahap 1: Project Audit & Planning — [COMPLETED]

**Aktivitas**
- Audit direktori (kosong), OS/hardware (Apple M4, 16 GB RAM), Python, Git, package manager.
- Pemeriksaan Kaggle MCP: tool `download_competition_data_files`, `download_competition_data_file`, `list_competition_data_files` tersedia.
- Inisialisasi git (`main`), struktur direktori, `.venv` Python 3.12.13 via `uv` + paket inti (pandas, numpy, pyarrow, pyyaml, matplotlib, pytest).

**File dibuat**: `PROJECT_PLAN.md`, `PROGRESS_LOG.md`, `ISSUES_LOG.md`, `DECISION_LOG.md`, `.gitignore`, struktur `src/ app/ data/ tests/ ...`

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

---

## 2026-12-12 — v2 (MASTER EXECUTION PROMPT): perbaikan metodologi & engineering — [COMPLETED, lanjut di entri 2026-12-13]

Branch `fix/v2-methodology`; baseline v1 di-tag `v1-audit-baseline`; artefak v1 dicadangkan di `artifacts/backup_v1_2026-12-12/` (75 MB).

**Selesai & diuji**
- Data point-in-time: pembatalan dengan `CancelDate`, `truncate()` point-in-time, seleksi SKU as-of 2011-07-21 (1.092 SKU), validasi data di tiap tahap (ISSUE-015, D-022).
- Kalender operasional dipelajari dari data, diterapkan ke semua model; baseline/AutoARIMA diestimasi pada hari buka (ISSUE-016, D-021).
- Protokol 5 origin (2 validasi + 3 test), varian ablasi, LSTM v2, tuning terkontrol pada origin validasi (D-023–D-025). Hasil tuning: `configs/tuned.yaml`, log `experiments/tuning/`.
- Evaluasi: DM (HAC + HLN, Holm), CI bootstrap SKU berpasangan, residual, horizon kumulatif 7/14/28, ablasi, aturan pemilihan model tetap (D-026, D-028).
- Inventory: safety stock berbasis fill rate (normal & empiris), 3 window test, sensitivitas lead time & biaya (D-027).
- App: layout model v2 (backtest/production), sinkronisasi DB saat start-up (ISSUE-017), endpoint manifest, CORS dibatasi; 7 halaman diperbarui; AppTest untuk 7 halaman masuk suite test.
- Engineering: `.dockerignore`, Dockerfile non-root, compose dengan healthcheck, CI GitHub Actions (belum di-push → belum terverifikasi), ruff bersih, **perbaikan `.gitignore` yang membuat `src/models/` tidak ter-commit** (ISSUE-020).
- Test: 76 lulus (unit, integrasi, API, dashboard).
- Smoke run pipeline penuh (60 SKU, 4 model) → evaluate → inventory berhasil; output smoke tidak di-commit.

**Sedang berjalan**: tuning LSTM → run final `v2` (8 model × 5 origin, model backtest + production) → run ablasi `v2-ablation` (3 origin test).
**Berikutnya**: evaluate + inventory pada run final; uji Docker nyata (colima); notebook; README, paper (EN + penjelasan ID), FINAL_PROJECT_REPORT.md.
**Jika sesi terputus**: cek `artifacts/logs/tune_lstm.log`, `artifacts/logs/run_v2.log` (baris terakhir `v2 exit N`), `artifacts/logs/run_v2_ablation.log`; lanjutkan dengan `make evaluate inventory TAG=v2`.

---

## 2026-12-13 — v2: hasil final, verifikasi aplikasi & Docker, dokumentasi, paper — [COMPLETED]

**Eksperimen**
- `evaluate.py --tag v2 --n-boot 500` (±85 s) dan `run_inventory.py --tag v2`. Tambahan: diagnostik lonjakan, fill rate per window, serta Wilcoxon dengan effect size rank-biserial dan arah.
- Temuan baru: per SKU, LSTM signifikan **lebih buruk** daripada XGBoost/MA/LightGBM/AutoARIMA (efek kecil), walaupun WRMSSE-nya terendah.

**Aplikasi**
- API pada artefak nyata: 16 forecast identik dengan prediksi tersimpan (≤ 0,0005); semua endpoint 200; hari tutup = 0.
- AppTest 7 halaman terhadap API live: 0 exception.
- Screenshot baru via `scripts/take_screenshots.py` (CDP; ISSUE-025).

**Docker** (colima): build OK; 76 test di image; stack db+api+dashboard healthy; 40 run tersinkron ke PostgreSQL (idempoten); forecast di container identik (ISSUE-022, `docs/DEPLOYMENT.md`).

**CI**: langkah lint + test disimulasikan pada `git archive HEAD` di container `python:3.12` (ruff bersih, 77 lulus, coverage 77%). Workflow GitHub belum pernah berjalan (tidak ada remote).

**Dokumentasi**
- README ditulis ulang.
- Diperbarui: `research/experimental_design.md`, `methodology.md`, `research_gap.md`.
- Paper v2 (EN) + `paper_penjelasan_id.md`.
- EDA dijalankan ulang pada panel v2 (`EDA_FINDINGS.md` diperbarui); notebook dieksekusi ulang (0 error).
- `FINAL_REPORT.md` diarsipkan ke `docs/archive/`; CHANGELOG 2.0.0; `FINAL_PROJECT_REPORT.md` (skor ≈ 82/100).

**QA**: secret scan bersih; tidak ada data, artefak, atau `.env` yang ter-track; tidak ada path absolut.

**Catatan**: `ipykernel install --user` sempat membuat `~/Library/Jupyter/kernels/python3` (di luar repo). Folder itu belum ada sebelumnya, sehingga dihapus kembali; notebook memakai kernelspec di `.venv`.

**Belum dikerjakan / butuh persetujuan**: remote GitHub + push (CI nyata), merge ke `main`, M5 (akses Kaggle), metode intermittent, perluasan literature review, deployment cloud.

## 2026-12-13: Persiapan demo (Tahap 1)

- Diperiksa: README, FINAL_PROJECT_REPORT, PROJECT_AUDIT_REPORT, DEPLOYMENT, backend/frontend, artefak `v2`.
- Ditambahkan `scripts/demo.sh` + `make demo` (DB demo terpisah) dan `DEMO_GUIDE.md`.
- Dashboard: panel asumsi simulasi inventory, default ke model yang direkomendasikan, caption `created_at`.
- Pengujian:
  - `pytest` 77 lulus; ruff bersih;
  - API end-to-end 88/88 (lokal dan Docker + PostgreSQL);
  - 7 halaman + 36 interaksi widget 43/43 (lokal dan terhadap API Docker);
  - render Chrome headless untuk semua halaman (lokal dan kontainer).
- Checksum 92 berkas data/hasil/model/config identik sebelum dan sesudah pengujian.
- Issue baru: ISSUE-026 (port MLflow), ISSUE-027 (race restart demo), ISSUE-028 (tie-break rekomendasi, untuk paper).


## 2026-12-13: Riset jurnal dan naskah JUTI (Tahap 2–4)

- Tahap 2: `research/journal_selection.md`. Pilihan: JUTI (ITS), SINTA 3 (SK 295/C/C3/KPT/2026), APC Rp0. Disetujui pengguna.
- Tahap 3: `research/submission/juti/`:
  - template resmi (tidak diubah, SHA-256 dicatat);
  - `build/paper_JUTI.docx` dibangun dari template dengan `build_docx.py`;
  - gambar 600 dpi dari CSV hasil (`make_figures.py`);
  - penjelasan bahasa Indonesia.
- Tahap 4:
  - `check_numbers.py`: 102/102 angka di teks cocok dengan hasil;
  - `check_references.py`: 36 DOI dicek ke Crossref/doi.org;
  - validasi skema OOXML lulus;
  - checklist template, simulasi reviewer, `revisi_tersisa.md`.
- Checksum 92 berkas data/hasil/model/config tetap identik.
- Belum: render di Microsoft Word (otomasi Word/Pages tidak merespons), data penulis, URL repositori.
- Tidak ada yang dikirim ke jurnal.

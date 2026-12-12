# FINAL PROJECT REPORT: Demand Forecasting & Inventory Optimization (v2)

**Tanggal:** 2026-12-13 · **Branch:** `fix/v2-methodology` (belum di-merge, belum di-push: repo tidak punya
remote) · **Baseline audit:** tag `v1-audit-baseline` · **Run final:** `v2` + `v2-ablation`

## Label status

| Label | Arti |
|---|---|
| **VERIFIED** | Diimplementasikan dan diuji, dengan bukti yang dapat diulang |
| **IMPLEMENTED BUT NOT VERIFIED** | Kode ada, tetapi belum dijalankan di lingkungan sasaran |
| **NOT IMPLEMENTED** | Tidak dikerjakan |
| **BLOCKED** | Butuh akses atau persetujuan eksternal |

Semua angka di laporan ini disalin dari berkas hasil (`experiments/results/`), log (`artifacts/logs/`),
atau output perintah yang dijalankan pada sesi ini.

---

## 1. Ringkasan

Proyek v1 (skor audit ≈ 69/100) memiliki tiga cacat metodologis:

- look-ahead dari pembatalan pesanan;
- perbandingan yang tidak adil, karena hanya model ML yang tahu hari tutup;
- safety stock yang tidak cocok dengan KPI fill rate.

Selain itu, Docker dan CI tidak pernah dijalankan. Di v2, semua cacat tersebut diperbaiki, eksperimen dijalankan
ulang dari nol dengan protokol validasi/test yang terpisah, dan seluruh aplikasi diverifikasi pada artefak
nyata, termasuk di Docker dengan PostgreSQL.

Hasil ilmiah utama:

- **Akurasi.** LSTM mencapai WRMSSE uji terendah (0,633), tetapi tidak berbeda signifikan dari RF, LightGBM,
  dan XGBoost. Per SKU, LSTM justru lebih buruk.
- **Rekomendasi.** Berdasarkan aturan yang ditetapkan sebelum run final, model yang direkomendasikan adalah
  **XGBoost**.
- **Ablasi.** Informasi kalender lebih berpengaruh daripada pilihan keluarga model.
- **Inventory.** Semua kebijakan berbasis model lebih murah daripada baseline pada target SL. Namun tidak ada
  yang mencapai fill rate 95%, dan pada fill rate yang disamakan selisih biayanya hanya −1,2% sampai +3,3%.

**Skor akhir: ≈ 82 / 100** (rata-rata 81,8; rincian di §4).

## 2. Status per kebutuhan (MASTER EXECUTION PROMPT)

### 2.1 Persiapan & tata kelola

| Item | Status | Bukti |
|---|---|---|
| Verifikasi audit, branch khusus, backup artefak lama | **VERIFIED** | Branch `fix/v2-methodology` (13 commit setelah baseline v1), tag `v1-audit-baseline`, `artifacts/backup_v1_2026-12-12/`; v1 juga ada di riwayat git |
| PROGRESS_LOG, DECISION_LOG, ISSUES_LOG | **VERIFIED** | D-021–D-030; ISSUE-015–025; entri progres v2 |

### 2.2 Data & metodologi

| Item | Status | Bukti |
|---|---|---|
| Perbaikan leakage pembatalan (point-in-time) | **VERIFIED** | `PanelData.truncate`, `cancel_adjustments.parquet`, `tests/test_data.py`; 0,016–0,17% unit riwayat per origin dikembalikan (`data_report.json`) |
| Audit ulang preprocessing, fitur, dan seleksi SKU | **VERIFIED** | Seleksi as-of 2011-07-21 (1.092 SKU); `DATA_AUDIT.md`, `DATA_PIPELINE.md`; koreksi klaim 80.995 unit dari v1 |
| Kelayakan UCI dinilai; UCI tetap sebagai dataset utama | **VERIFIED** | `docs/DATASET_ASSESSMENT.md`, D-029 |
| Eksperimen tambahan M5 | **BLOCKED** | Autentikasi Kaggle gagal (ISSUE-001); butuh login dan persetujuan aturan kompetisi oleh pengguna |
| Kalender diberikan adil ke semua model; 0 pada hari tutup | **VERIFIED** | D-021; dicek 0 mismatch pada 5 window; API future-mode memberi 0 pada Sabtu dan 24 Des–2 Jan (diuji live) |
| Setiap keputusan preprocessing terdokumentasi | **VERIFIED** | `DATA_PIPELINE.md`, `DATA_DICTIONARY.md`, `DECISION_LOG.md` |

### 2.3 Model

| Item | Status | Bukti |
|---|---|---|
| Naive, Seasonal Naive, MA, AutoARIMA, RF, XGBoost, LightGBM, LSTM | **VERIFIED** | 8 model × 5 origin pada `artifacts/logs/run_v2.log` ("v2 exit 0"); tabel `table_main_test.csv` |
| Tuning terkontrol (hanya pada validasi) | **VERIFIED** | `experiments/tuning/*.csv`, `configs/tuned.yaml`; WRMSSE validasi pada run final sama dengan nilai tuning |
| Metode intermittent (Croston/SBA/TSB) | **NOT IMPLEMENTED** | Tidak diminta di daftar model; dicatat sebagai future work |
| Forecast probabilistik | **NOT IMPLEMENTED** | Future work |

### 2.4 Protokol eksperimen

| Item | Status | Bukti |
|---|---|---|
| Split waktu train/validasi/test + walk-forward | **VERIFIED** | D-023; origin validasi 232/260, test 288/316/344 |
| Horizon utama 28; analisis tambahan 7 dan 14 | **VERIFIED** | `table_cumulative_horizon.csv` |
| Konfigurasi, seed, versi library, dan prediksi mentah disimpan | **VERIFIED** | `artifacts/models/v2/manifest.json` (commit, seed 42, versi, SHA-256 panel); `predictions_*.parquet` |
| Test set tidak diubah dan tidak dipakai untuk keputusan | **VERIFIED** | Tuning dan aturan seleksi hanya memakai validasi atau ditetapkan sebelum run final (D-025, D-026) |

### 2.5 Metrik & inferensi

| Item | Status | Bukti |
|---|---|---|
| MAE, RMSE, WAPE, MAPE (zero handling + coverage), RMSSE, WRMSSE (adaptasi) | **VERIFIED** | `src/evaluation/metrics.py` (coverage test 100%), `RESULTS.md` |
| Analisis residual | **VERIFIED** | `residual_analysis.csv`, `bias_by_weekday.csv`, Ljung–Box |
| Diebold–Mariano (bila asumsi wajar) | **VERIFIED** | HAC lag 7 + HLN + Holm, `dm_tests_pairwise.csv`. Keterbatasan asumsi stasioneritas dicatat di paper §8 |
| CI bootstrap, Wilcoxon (+ effect size dan arah), Friedman | **VERIFIED** | `table_main_test.csv`, `wilcoxon_vs_*.csv`, `statistical_tests.json`; assert titik bootstrap = WRMSSE backtest (toleransi 1e-6) lulus |
| Studi ablasi | **VERIFIED** | `ablation_study.csv`, figur 19 |
| Model terbaik dipilih dari bukti keseluruhan; LSTM tidak dipaksakan | **VERIFIED** | `model_selection.json`: WRMSSE terendah = LSTM, rekomendasi = XGBoost |

### 2.6 Inventory

| Item | Status | Bukti |
|---|---|---|
| Safety stock, ROP, order quantity, lead time, service level, fill rate, risiko stockout/overstock, simulasi biaya | **VERIFIED** | `src/inventory/*` (coverage 96–100%), `inventory_summary.csv`, endpoint `/inventory/*` |
| SL 95% sebagai titik awal yang dapat dikonfigurasi | **VERIFIED** | `configs/inventory.yaml`, slider di dashboard, grid 0,80–0,99 |
| Tidak mengarang biaya; semua asumsi diberi label | **VERIFIED** | Label ASSUMPTION di YAML, README, dashboard, dan paper |
| Simulasi reproducible | **VERIFIED** | Dijalankan ulang 4× pada sesi ini dengan hasil identik |
| Fill rate mencapai target 95% | **NOT ACHIEVED** (dilaporkan, bukan ditutupi) | Fill rate 0,850–0,912. 54–65% unit hilang terjadi pada hari lonjakan yang melebihi seluruh order-up-to level (ISSUE-013) |

### 2.7 Riset & paper

| Item | Status | Bukti |
|---|---|---|
| Problem, gap, RQ, kontribusi | **VERIFIED** | `research/research_gap.md`, `methodology.md`, paper §1–3 |
| Keterbatasan dijelaskan jujur | **VERIFIED** | Paper §8, README *Limitations* |
| Referensi terverifikasi | **VERIFIED** | `bibliography.bib` (34 entri; DOI dicek, Holm 1979 via JSTOR tanpa DOI); paper hanya mengutip entri ini |
| Paper ditulis ulang penuh dalam bahasa Inggris setelah eksperimen final | **VERIFIED** (konten) | `research/paper_draft.md` v2; belum ditelaah sejawat |
| Versi penjelasan bahasa Indonesia | **VERIFIED** | `research/paper_penjelasan_id.md` |
| Literature review diperluas (≥ 2.000 kata, saran audit P1-6) | **NOT IMPLEMENTED** | `literature_review.md` masih versi v1; related work paper mencakup sumber yang terverifikasi |

### 2.8 Aplikasi

| Item | Status | Bukti |
|---|---|---|
| 7 halaman berjalan end-to-end | **VERIFIED** | AppTest terhadap API live: 0 exception di 7 halaman; screenshot dari Chrome headless; juga ter-render dari container Docker |
| Dashboard memakai forecast dari model nyata | **VERIFIED** | 16 forecast API = prediksi backtest tersimpan (selisih maks. 0,0005), lokal dan di Docker; mode future memakai model produksi |
| Experiment Tracking terisi di PostgreSQL | **VERIFIED** | Docker: "synced from v2: 40 new", lalu "0 new" setelah restart; `psql` menunjukkan 16 validasi + 24 test |

### 2.9 Engineering & MLOps

| Item | Status | Bukti |
|---|---|---|
| `.env.example`, `.gitignore`, `.dockerignore` | **VERIFIED** | Scan: tidak ada dataset, artefak, cache, atau `.env` yang ter-track; tidak ada secret; tidak ada path absolut |
| Unit, integration, dan API test; validasi data | **VERIFIED** | 77 test lulus (macOS, image Docker, dan Linux clean checkout); coverage 77%. LSTM 22% karena diuji di subprocess terpisah (isolasi OpenMP), sehingga tidak terekam coverage |
| Model versioning, experiment tracking | **VERIFIED** | `artifacts/models/<tag>/{backtest,production}` + manifest; SQL + MLflow |
| Docker benar-benar diuji | **VERIFIED** | `docs/DEPLOYMENT.md` (colima, build 3 m 35 s, 76 test di image, stack healthy) |
| GitHub Actions CI | **IMPLEMENTED BUT NOT VERIFIED** | Belum pernah berjalan di GitHub (tidak ada remote). Langkah lint + test disimulasikan pada clean checkout `git archive HEAD` di container `python:3.12`: ruff bersih, 77 lulus. Langkah docker build setara dengan build yang sudah diverifikasi |
| README profesional (semua bagian yang diminta, tanpa badge atau klaim yang belum terbukti) | **VERIFIED** | Overview s.d. references; diagram arsitektur mermaid; angka hanya dari berkas hasil; tanpa badge |
| Deployment cloud | **NOT IMPLEMENTED** (memang tidak diminta) | Butuh biaya dan persetujuan |

## 3. Hasil eksperimen (ringkas)

**Akurasi:** rata-rata 3 origin test, H = 28 (`experiments/results/RESULTS.md`).

| Model | WRMSSE [CI 95%] | RMSSE | WAPE | Declared worse |
|---|---|---|---|---|
| LSTM | 0,633 [0,595; 0,704] | 0,780 | 1,012 | (terendah) |
| Random Forest | 0,656 [0,630; 0,718] | 0,823 | 1,100 | tidak |
| LightGBM | 0,689 [0,642; 0,759] | 0,773 | 0,998 | tidak |
| XGBoost | 0,701 [0,650; 0,771] | 0,765 | 0,974 | tidak (**direkomendasikan**) |
| AutoARIMA | 0,719 [0,663; 0,788] | 0,765 | 1,006 | ya |
| Moving Average | 0,728 [0,671; 0,796] | 0,760 | 0,998 | ya |
| Seasonal Naive | 0,862 [0,825; 0,951] | 0,978 | 1,279 | ya |
| Naive | 0,939 [0,834; 1,079] | 0,953 | 1,406 | tidak (DM tidak signifikan) |

**Inventory:** asumsi biaya, 3 window test (`inventory_summary.csv`, `inventory_cost_at_matched_fill.csv`).

- Pada target SL, semua kebijakan model lebih murah 4,2–17,1% daripada baseline, tetapi fill rate-nya hanya
  0,850–0,912 (baseline 0,830).
- Pada fill rate yang disamakan, selisihnya −1,2% (RF + SS empiris) sampai +3,3% (Naive).
- Korelasi Spearman WRMSSE vs biaya pada matched fill = 0,24.

## 4. Penilaian kualitas (0–100)

| Area | v1 (audit) | **v2** | Alasan & bukti |
|---|---|---|---|
| Data readiness | 82 | **88** | + point-in-time, kalender, seleksi as-of, validasi data. − 1 tahun riwayat, demand tersensor, M5 terblokir |
| Machine Learning | 68 | **78** | + 8 model, tuning pada validasi, LSTM v2 benar-benar belajar, kalender adil. − LSTM hanya 1–2 epoch refit pada 4/5 origin, tanpa metode intermittent atau probabilistik |
| Model evaluation | 78 | **88** | + CI bootstrap, DM HAC/HLN/Holm, effect size, ablasi, aturan seleksi pre-registered, residual. − hanya 3 window test (daya uji terbatas) |
| Backend | 80 | **86** | + model nyata backtest/produksi, manifest, CORS dibatasi, sinkronisasi PostgreSQL teruji. − tanpa autentikasi; `created_at` = waktu sinkronisasi (ISSUE-024) |
| Frontend | 74 | **82** | + AppTest 7 halaman di suite, diuji live dan di Docker, screenshot nyata. − Streamlit (bukan produk siap pakai), coverage view inventory 71% |
| Inventory optimization | 62 | **72** | + SS fill-rate normal/empiris, matched-fill, sensitivitas, diagnostik lonjakan. − target 95% tidak tercapai, biaya asumsi |
| Software engineering | 70 | **84** | + 77 test, coverage 77%, ruff, riwayat git, CI tersimulasi di Linux, Docker. − CI belum berjalan di GitHub |
| Research quality | 60 | **78** | + paper ditulis ulang dengan angka v2, inferensi berlapis, temuan jujur (pembalikan agregat vs SKU). − satu dataset, efek kecil, literature review belum diperluas |
| Documentation | 83 | **90** | + README lengkap, DEPLOYMENT, DATASET_ASSESSMENT, log keputusan/isu, penjelasan ID. − dokumen historis (PROJECT_PLAN) masih menyebut rencana M5 |
| Deployment readiness | 30 | **72** | + Docker/compose/PostgreSQL terverifikasi, `.dockerignore`, image non-root. − tanpa remote/CI nyata, tanpa autentikasi, tanpa deployment cloud |
| **Rata-rata** | **≈ 69** | **≈ 81,8** | |

## 5. Masalah terbuka dan langkah berikutnya

1. **Fill rate di bawah target (ISSUE-013):** safety stock yang sadar lonjakan (memodelkan ukuran pesanan)
   atau forecast probabilistik.
2. **Metode intermittent:** tambahkan Croston/SBA/TSB sebagai baseline tambahan, karena 87% SKU lumpy.
3. **Lebih banyak window test** atau dataset kedua (M5 setelah akses Kaggle disetujui pengguna) untuk
   menaikkan daya uji.
4. **LSTM:** pelatihan lebih panjang dengan regularisasi, atau arsitektur lain, dievaluasi dengan protokol
   yang sama.
5. **Literature review:** perluas `research/literature_review.md`, hanya dengan sumber terverifikasi.
6. **Tindakan yang butuh persetujuan pengguna:**
   - membuat remote GitHub dan push, untuk menjalankan CI nyata;
   - merge `fix/v2-methodology` ke `main`;
   - akses Kaggle untuk M5;
   - deployment cloud (berbayar).

## 6. Cara memverifikasi ulang

```bash
make test && make lint                                      # 77 test, ruff
make evaluate inventory TAG=v2                              # meregenerasi experiments/results/ (≈ 2 menit)
make api & make dashboard                                   # http://127.0.0.1:8000/docs, http://127.0.0.1:8501
cp .env.example .env && docker compose up -d --build        # PostgreSQL + API + dashboard (lihat docs/DEPLOYMENT.md)
```

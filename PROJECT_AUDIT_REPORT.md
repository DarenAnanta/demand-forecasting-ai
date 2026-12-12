# PROJECT AUDIT REPORT — Demand Forecasting & Inventory Optimization AI

**Tanggal audit:** 2026-12-12
**Lingkup:** seluruh repositori `demand-forecasting-ai`. Audit didasarkan pada kode, data, artefak, dan pengujian langsung, bukan pada klaim dokumentasi.
**Batasan:** tidak ada kode yang diubah dan tidak ada training yang dijalankan. Uji live API memakai **salinan** database (`DATABASE_URL` diarahkan ke scratchpad), sehingga data proyek tidak berubah.

Label status:
- **VERIFIED** — diperiksa langsung dalam audit ini.
- **NOT VERIFIED** — tidak dapat diperiksa.
- **NOT MEASURED** — alat ukurnya tidak tersedia.
- **UNKNOWN** — informasinya tidak ditemukan.

---

## 1. Executive Summary

Proyek ini **berfungsi end-to-end secara lokal**:
- pipeline data;
- 8 model forecasting yang sudah dilatih pada 1.075 SKU × 3 origin;
- evaluasi dengan uji statistik;
- simulasi inventory;
- API FastAPI (14 endpoint) dan dashboard Streamlit (7 halaman);
- 51 test otomatis yang lulus.

Angka hasil eksperimen **terverifikasi**. Metrik di `experiments/results/` dihitung ulang secara independen dari file prediksi mentah dan cocok dengan selisih ≤ 4×10⁻⁶. Ke-22 DOI referensi terverifikasi ke Crossref/DataCite.

Namun audit menemukan **beberapa masalah yang belum tercatat sebelumnya**:

1. **Perbandingan model statistik vs ML belum sepenuhnya adil.** AutoARIMA dan moving average menaruh 13–14% unit forecast pada hari Sabtu, padahal toko selalu tutup. AutoARIMA juga menghasilkan forecast datar untuk 41,4% SKU. Model ML mendapat fitur kalender, sedangkan baseline tidak. Sebagian keunggulan ML kemungkinan berasal dari informasi hari tutup, bukan dari kemampuan model.
2. **Look-ahead kecil di data cleaning.** Penjualan sebelum origin dihapus karena pembatalan yang terjadi *sesudah* origin, sebanyak 0,016–0,064% unit historis per origin. Dampaknya kecil, tetapi melanggar prinsip "tanpa kebocoran".
3. **LSTM nyaris tidak belajar.** Validation RMSE hanya berubah sekitar 1% sepanjang epoch.
4. **Ada kesalahan fakta dan inkonsistensi di draft paper:**
   - klaim pesanan 80.995 unit;
   - angka di abstract tidak diberi label periode;
   - satu referensi tidak pernah dikutip.
5. **Deployment belum siap.** Docker belum pernah dijalankan, tidak ada `.dockerignore`, mode PostgreSQL akan membuat halaman Experiment Tracking kosong, belum ada commit Git, dan belum ada CI.

Dataset **Kaggle M5 tidak pernah diunduh** karena autentikasi gagal. Atas instruksi pengguna, proyek memakai **UCI Online Retail**.

## 2. Persentase Progres Keseluruhan

| Ukuran | Nilai | Dasar |
|---|---|---|
| **Cakupan implementasi** (fitur yang diminta ada dan berjalan lokal) | **≈ 88%** | 11 dari 12 tahap berjalan. Docker/PostgreSQL ditulis tetapi tidak diuji (−), horizon 7/14 dianalisis dari forecast 28 hari, bukan model terpisah (±). |
| **Kualitas siap publikasi/portofolio** (rata-rata skor bagian 10) | **≈ 70 / 100** | Diturunkan oleh deployment, kelemahan metodologis riset, dan kalibrasi inventory. |

## 3. Status Setiap Tahapan

| # | Tahap | Status audit | Bukti / catatan |
|---|---|---|---|
| 1 | Audit & planning | ✅ Selesai | `PROJECT_PLAN.md`. Bagian 1–3 masih berisi rencana era M5, sudah diberi banner. |
| 2 | Data acquisition | ✅ Selesai (dataset pengganti) | Zip cocok dengan checksum SHA-256 (VERIFIED). M5: **tidak diunduh**. |
| 3 | EDA | ✅ Selesai | 9 figur, `docs/EDA_FINDINGS.md`, notebook tereksekusi (0 error, VERIFIED). |
| 4 | Research design | ✅ Selesai | RQ1–RQ4 dan H1a–H1e di `research/methodology.md`. |
| 5 | Model development | ✅ Selesai, dengan catatan | 8 model dilatih (24 run di DB dan MLflow, VERIFIED). Ada catatan untuk LSTM dan fairness baseline. |
| 6 | Evaluation | ✅ Selesai, dengan catatan | Metrik dihitung ulang dan cocok (VERIFIED). Hanya 3 origin. |
| 7 | Inventory optimization | ⚠️ Berfungsi, kualitas kebijakan lemah | Fill rate 0,875–0,909 vs target 0,95. |
| 8 | Application | ✅ Selesai (lokal) | 14 endpoint dan 7 halaman diuji dalam audit ini. |
| 9 | Software engineering | ⚠️ Sebagian | 51 test lulus. Coverage NOT MEASURED, beberapa modul tanpa test, tanpa CI. |
| 10 | Docs & GitHub | ⚠️ Sebagian | Dokumentasi lengkap. **Belum ada commit**, Docker tidak diuji. |
| 11 | Paper | ⚠️ Draft dengan kesalahan | Lihat bagian 8. |
| 12 | Final validation | ✅ Dilakukan | `FINAL_REPORT.md` ada, tetapi tidak menangkap temuan baru audit ini. |

Tahapan yang **belum dimulai**: tidak ada. Tahapan yang **masih perlu dikerjakan ulang**: 7 (kalibrasi), 10 (deployment), dan 11 (koreksi paper).

## 4. Hasil Implementasi

**Fitur yang berfungsi (VERIFIED dalam audit ini):**
- Pipeline data → panel 1.075 SKU × 373 hari: lengkap, tanpa duplikat, tanpa nilai negatif.
- Kedelapan model dapat memprediksi lewat API dalam mode *backtest* dan *future*. LSTM berjalan lewat subprocess (~1 detik per request).
- Rekomendasi inventory per SKU dan endpoint risiko portofolio (108 SKU berisiko stockout tinggi dan 6 overstock untuk LightGBM future).
- Validasi input:
  - horizon 99 → 422;
  - model tak dikenal → 422;
  - JSON rusak → 422;
  - `service_level` 1,5 → 422;
  - `lead_time` −1 → 422;
  - SKU tak dikenal → 404.
- Dashboard menampilkan pesan yang jelas ketika API mati, bukan crash.
- Logging prediksi ke database dan experiment tracking MLflow (24 run).

**Prototype atau dummy:** tidak ditemukan fitur dummy. Penanda `NotImplementedError` (`src/models/tree_models.py:24`) adalah abstract method, dan `pass` di `db.py`/`api_client.py` adalah class dasar atau exception (VERIFIED).

**Belum lengkap atau belum diuji:**
- Docker dan PostgreSQL;
- test untuk `src/evaluation/report.py` (Wilcoxon/Friedman/Holm), `src/data/download.py`, `src/data/load.py`, `scripts/*`, dan frontend (AppTest hanya dijalankan manual, belum masuk test suite);
- `.dockerignore` tidak ada.

## 5. Hasil Eksperimen

Run `main`, periode uji 2011-11-11 – 2011-12-08, 1.075 SKU. **Semua angka di bawah dihitung ulang dari `artifacts/results/main/predictions_*.parquet` dan cocok dengan tabel hasil.**

| Model | MAE | RMSE | WAPE | RMSSE | WRMSSE (3 level) | Train (s) | Infer (s) |
|---|---|---|---|---|---|---|---|
| Naive | 20,06 | 67,63 | 1,590 | 1,079 | 1,300 | 0 | 0 |
| Seasonal Naive | 15,24 | 56,33 | 1,208 | 1,040 | 0,774 | 0 | 0 |
| Moving Average | 12,44 | 41,56 | 0,986 | 0,824 | 0,955 | 0 | 0 |
| AutoARIMA | 12,47 | 41,24 | 0,989 | 0,830 | 0,916 | – | 216,5 |
| Random Forest | 13,05 | 42,21 | 1,035 | 0,836 | 0,670 | 87,6 | 0,08 |
| XGBoost | 12,05 | 41,74 | 0,955 | 0,812 | 0,627 | 18,3 | 0,05 |
| LightGBM | 12,00 | 41,63 | 0,951 | **0,811** | **0,621** | 21,8 | 0,21 |
| LSTM | **11,92** | **39,58** | **0,945** | 0,824 | 0,626 | 186,9 | 0,04 |

**Model terbaik berdasarkan hasil nyata:**
- **Periode uji:** LightGBM (WRMSSE dan RMSSE terendah). LSTM unggul pada MAE, RMSE, dan WAPE.
- **Rata-rata 3 origin:** LSTM (WRMSSE 0,634). Namun mean rank per-SKU terbaik dipegang LightGBM (3,46).
- **Kesimpulan jujur:** XGBoost, LightGBM, dan LSTM setara secara praktis. Selisih per-SKU terhadap AutoARIMA signifikan tetapi kecil: median ΔRMSSE −0,0116 untuk LightGBM (gabungan 3 origin, p_holm ≈ 10⁻⁵⁷).

**Audit kebocoran data dan split:**

| Aspek | Hasil | Status |
|---|---|---|
| Split kronologis (rolling origin 2011-09-15 / 10-13 / 11-10, horizon 28) | `PanelData.truncate(o)` dipanggil sebelum `fit`/`predict` (`src/forecasting/backtest.py`) | ✅ VERIFIED (kode + test `test_backtest`) |
| Fitur lag/rolling/harga | Hanya `Y[:, :o+1]`. Fitur same-weekday ≤ o. Target training ≤ T−1 | ✅ VERIFIED (kode + 6 test leakage) |
| Seleksi SKU, kelas demand, tier volume | Hanya data ≤ origin pertama | ✅ VERIFIED |
| Bobot WRMSSE, skala RMSSE | Dari histori training | ✅ VERIFIED |
| σ inventory | RMSE pada origin sebelumnya (window berakhir tepat di origin) | ✅ VERIFIED |
| Early stopping LSTM | 28 hari terakhir histori training, bukan test | ✅ VERIFIED |
| Tuning pada test window | Run uji coba (100 SKU) memakai origin 344. Riwayat sesi menunjukkan **tidak ada perubahan model, fitur, atau konfigurasi** antara hasil run itu dan run utama; parameter di DB identik | ✅ VERIFIED (dari log sesi) |
| **Pencocokan pembatalan di cleaning** | Penjualan sebelum origin dihapus karena pembatalan **sesudah** origin: 1.665 / 1.330 / 519 unit (0,064% / 0,046% / 0,016% unit historis) | ❌ **Look-ahead kecil (temuan baru)** |

**Catatan kualitas model (temuan baru):**
- **AutoARIMA:** 41,4% SKU mendapat forecast datar, dan 13,1% unit forecast jatuh pada hari Sabtu (aktual 0%). Moving average 14,3%, LightGBM 0,0%, LSTM 1,5%. Baseline tidak diberi informasi hari tutup, sehingga perbandingan RQ1 bias ke arah model ML.
- **LSTM:** validation RMSE per origin hampir datar (contoh origin 344: 49,49 → 48,80 → berhenti di epoch 12). Model juga tidak dilatih ulang pada 28 hari terakhir setelah early stopping.
- **Mode *future*:** memakai model yang dilatih sampai 2011-11-10, tanpa refit ke 2011-12-08. Forecast untuk 24–31 Des tidak memperhitungkan penutupan Natal (contoh SKU 85123A: LightGBM ~75 unit/hari). Pada tahun sebelumnya toko tutup 24 Des – 3 Jan.

## 6. Status Dataset

| Aspek | Temuan (VERIFIED) |
|---|---|
| Kaggle M5 | **Tidak diunduh.** MCP Kaggle `Unauthenticated` (ISSUE-001). Tidak ada file M5 di disk. Diganti atas instruksi pengguna (D-008). |
| Dataset aktual | UCI Online Retail (DOI 10.24432/C5BW33, CC BY 4.0). Zip 23,7 MB, SHA-256 cocok dengan `configs/default.yaml`. |
| Struktur mentah | 541.909 baris × 8 kolom (InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country). |
| Missing values mentah | `Description` 1.454; `CustomerID` 135.080 (24,9%). Kolom lain lengkap. |
| Setelah cleaning | 518.076 baris. `Description` 0 kosong. `CustomerID` kosong 130.348 (25,2%): tidak dipakai untuk forecasting, hanya membatasi pencocokan pembatalan. Quantity ≤ 0: 0; harga ≤ 0: 0. |
| Panel | 1.075 SKU × 373 hari = 400.975 baris, grid lengkap, 0 duplikat. `price` kosong 232.422, **hanya** pada hari tanpa penjualan (disengaja; fitur memakai `nanmean`). |
| Karakter data | 58,0% SKU-hari nol (48,4% pada hari buka). Sabtu selalu nol. Kelas demand: 934 lumpy, 135 erratic, 6 intermittent, 0 smooth. |
| Kesiapan training | ✅ Siap dan sudah dipakai. Keterbatasan: histori hanya ~1 tahun, demand = penjualan (tersensor stockout), test window = puncak pra-Natal. |

## 7. Status Aplikasi

| Komponen | Status | Bukti audit |
|---|---|---|
| Backend API | ✅ Berfungsi lokal | 14 endpoint → 200. 8 model forecast. 8 kasus error → 422/404 dengan pesan yang jelas. Tidak ada error di log API. |
| Frontend | ✅ Berfungsi lokal | AppTest: 7 halaman, 0 exception, 0 error. API mati → pesan "Cannot reach the API…". |
| Database | ⚠️ SQLite saja | `artifacts/dfai.db`: 32 run (24 main + 8 dev_smoke), 33 prediction log. PostgreSQL **NOT VERIFIED**. |
| Integrasi model | ✅ | Forecast API = prediksi tersimpan (diverifikasi sesi sebelumnya; ulang dalam audit untuk 8 model mode future). |
| Inventory optimization | ✅ Berfungsi, ⚠️ kalibrasi | Formula diuji (7 test). Fill rate semua kebijakan di bawah target. |
| Testing | ⚠️ | 51 passed (46 fungsi test). Coverage **NOT MEASURED** (pytest-cov tidak terpasang). Tanpa test: `evaluation/report.py`, `data/download.py`, `data/load.py`, `scripts/`, frontend. |
| Error handling | ✅ | Handler KeyError→404, FileNotFoundError→503, validasi Pydantic, timeout worker torch. |
| Struktur kode | ✅ | Modular (`src/` data/features/models/forecasting/evaluation/inventory/storage), type hints, docstring, ~4.300 baris Python. |
| Deployment | ❌ Belum siap | Docker tidak terpasang, image tidak pernah dibangun, tidak ada `.dockerignore` (konteks build akan menyertakan `.venv` 1,5 GB dan data). Dengan PostgreSQL, tabel run kosong sehingga halaman Experiment Tracking kosong. Tanpa CI. Belum ada commit Git. |
| Keamanan credential | ✅ | Pemindaian pola secret: 0 temuan. Tidak ada `.env`. Data, artefak, dan `mlflow.db` di-ignore. Default `POSTGRES_PASSWORD=change-me` di compose. Risiko bila di-deploy: CORS `*`, tanpa autentikasi, tanpa rate limit. |

## 8. Status Penelitian

| Aspek | Temuan |
|---|---|
| Referensi | 26 entri bib, 22 dengan DOI. **Ke-22 DOI terverifikasi ulang** (Crossref/DataCite, judul cocok). 4 tanpa DOI (LightGBM NeurIPS, FPP3, Silver et al., scikit-learn) adalah buku/prosiding yang valid. |
| Research gap | Ada (`research_gap.md`, ~280 kata), tetapi tipis dan lebih berupa konteks daripada gap yang dibuktikan dengan tinjauan sistematis. |
| RQ & hipotesis | RQ1–RQ4 dan H1a–H1e jelas dan dapat diuji. |
| Metodologi & desain | Kuat pada evaluasi (rolling origin, scaled metrics, uji berpasangan). Lemah pada fairness baseline (hari tutup) dan jumlah origin (3). |
| Hasil | Angka paper cocok dengan file hasil untuk tabel 1–3, uji statistik, bias, horizon, kelas demand, dan versi library (VERIFIED). |
| **Kesalahan di draft paper** | (1) §4.1 menyebut pencocokan pembatalan "menghapus pesanan 80.995 dan 74.215 unit". Pesanan 80.995 (2011-12-09) sebenarnya terbuang oleh filter tanggal akhir. (2) Abstract memakai angka periode uji (66,7%, Δ −0,012 sampai −0,016), sedangkan §6.1 memakai angka gabungan (66,0%, Δ −0,0116), tanpa label. (3) Hyndman & Athanasopoulos (2021) ada di daftar pustaka tetapi tidak dikutip. (4) Tabel 3 tidak memuat baris Naive (−0,4% pada matched fill). |
| **Klaim lemah / belum berbukti** | Keunggulan ML vs statistik (H1a) belum mengontrol informasi hari tutup. Klaim LSTM "kompetitif" bertumpu pada model yang hampir tidak belajar. Hasil inventory hanya dari 2 window, tanpa interval kepercayaan, dengan biaya yang semuanya asumsi. Literature review (~720 kata) terlalu pendek untuk publikasi. Generalisasi: 1 dataset. |

## 9. Kendala dan Solusi

### 9a. Kendala yang benar-benar ditemukan

| # | Masalah | Penyebab | Dampak | Solusi yang sudah dicoba | Solusi direkomendasikan | Prioritas |
|---|---|---|---|---|---|---|
| K1 | Baseline tidak tahu hari tutup; ARIMA datar pada 41% SKU | Model univariat tanpa regresor kalender; AutoARIMA memilih model non-musiman | Perbandingan RQ1 bias ke ML; kesimpulan paper bisa berlebihan | Belum ada (temuan baru) | Terapkan kalender tutup ke semua model (nol-kan Sabtu/libur yang diketahui), atau ARIMA dengan regresor eksogen; ulang evaluasi baseline | **P0** |
| K2 | Look-ahead dari pembatalan pasca-origin | Cleaning global sekali untuk seluruh periode | Kecil (≤0,064% unit), tetapi melanggar prinsip | Belum ada (temuan baru) | Pencocokan pembatalan per origin (cancel date ≤ origin), atau dokumentasikan dan ukur dampaknya | P1 |
| K3 | Kesalahan fakta dan inkonsistensi paper | Penulisan draft tanpa cek silang otomatis | Kredibilitas paper | Belum ada | Koreksi 4 butir di bagian 8; tambahkan K1, K2, K4 sebagai keterbatasan | **P0** |
| K4 | LSTM nyaris tidak belajar | Loss didominasi lonjakan; learning rate/kapasitas/skala target; tanpa tuning | Klaim kinerja DL lemah | Early stopping saja | Transformasi target (log1p), loss Tweedie/Poisson, tuning dengan nested validation, refit penuh setelah early stopping | P1 |
| K5 | Fill rate semua kebijakan < target 95% | σ dari satu window RMSE + aproksimasi normal untuk demand lumpy | Rekomendasi stok kurang aman; klaim penghematan terbatas | Perbandingan matched-fill | Safety stock berbasis kuantil/empiris, σ dari beberapa window | P1 |
| K6 | Deployment belum teruji | Docker tidak terpasang di mesin dev | Proyek tidak bisa dijalankan orang lain dengan satu perintah | Konfigurasi ditulis | `.dockerignore`, uji build di mesin ber-Docker/CI, seed run ke PostgreSQL, ubah default CORS | **P0** (portofolio) |
| K7 | Belum ada commit Git dan CI | Menunggu persetujuan | Risiko kehilangan pekerjaan; tidak ada bukti CI | Dry-run `git add` diperiksa | Commit awal + GitHub Actions (pytest) | **P0** |
| K8 | Coverage tidak terukur; modul tanpa test | pytest-cov tidak terpasang; fokus pada jalur inti | Regresi tak terdeteksi pada uji statistik dan skrip | — | Tambah pytest-cov, test `report.py`, AppTest ke suite | P1 |
| K9 | M5 tidak tersedia | Autentikasi Kaggle | Hasil tidak dapat dibandingkan dengan benchmark M5 | Diganti UCI (D-008) | Replikasi M5 bila akses ada | P2 |
| K10 | Konflik OpenMP torch × LightGBM | Dua runtime libomp | Inferensi LSTM ~1 s/request (subprocess) | Isolasi proses ✅ | Pertahankan; atau ONNX untuk LSTM | Selesai |
| K11 | Warning deprecation starlette | Library pihak ketiga | Tidak ada | — | Pantau versi | P2 |

### 9b. Risiko potensial (belum terjadi)

| Risiko | Pemicu | Mitigasi |
|---|---|---|
| Hasil tidak menggeneralisasi | 1 dataset, 3 origin, test = puncak Natal | Tambah origin (mis. 6–8, step 14 hari), replikasi dataset lain |
| Reproduktibilitas lintas mesin | Determinisme model tidak diuji ulang (NOT VERIFIED); threading LightGBM/torch | Uji rerun dan bandingkan hash prediksi; tetapkan `num_threads`/`deterministic` |
| Build Docker gagal | Versi pin baru (numpy 2.5, torch 2.15) belum diuji di Linux | Build di CI |
| Forecast *future* menyesatkan | Model tidak di-refit ke data terakhir; penutupan Natal tidak dimodelkan | Refit untuk mode future; fitur penutupan musiman |
| Paparan keamanan saat deploy | CORS `*`, tanpa auth/rate limit, port compose 0.0.0.0 | Batasi origin, API key, reverse proxy |
| Tabel log prediksi tumbuh tanpa batas | Setiap request ditulis ke DB | Retensi/rotasi |

## 10. Penilaian Kualitas

| Area | Skor | Alasan & bukti |
|---|---|---|
| Data readiness | **82** | Checksum cocok, panel lengkap tanpa duplikat, seleksi tanpa look-ahead, missing value dipahami. −: look-ahead pembatalan (K2), bukan M5, histori ~1 tahun, demand tersensor. |
| Machine Learning | **68** | 8 model terlatih dan dapat dipakai, desain global-direct yang benar. −: tanpa tuning, LSTM hampir tidak belajar (K4), baseline tidak sadar hari tutup (K1), tanpa metode intermittent (Croston/TSB) dan probabilistik. |
| Model evaluation | **78** | Rolling origin, 7 metrik, RMSSE/WRMSSE, Friedman + Wilcoxon-Holm, bias; angka dihitung ulang dan cocok. −: hanya 3 origin, tanpa interval kepercayaan, fairness baseline. |
| Backend | **80** | 14 endpoint berjalan, validasi dan error handling teruji live, artefak model dilayani. −: tanpa auth, CORS `*`, PostgreSQL belum diuji, LSTM via subprocess. |
| Frontend | **74** | 7 halaman tanpa exception, degradasi aman saat API mati. −: tidak ada test frontend di suite, hanya Streamlit (bukan produk siap pakai). |
| Inventory optimization | **62** | Formula dan simulasi diuji, analisis matched-fill jujur. −: semua kebijakan gagal mencapai target fill rate, σ satu window, hanya 2 window, seluruh biaya asumsi. |
| Software engineering | **70** | Modular, typed, logging, konfigurasi via env, 51 test. −: coverage tidak terukur, beberapa modul tanpa test, tanpa CI/lint, belum ada commit. |
| Research quality | **60** | Referensi terverifikasi, pelaporan jujur termasuk hipotesis yang tidak didukung. −: kesalahan fakta di paper, fairness baseline, literature review tipis, 1 dataset, efek kecil. |
| Documentation | **83** | README, dokumen data/riset/log lengkap dan sebagian besar konsisten dengan kode. −: sisa rencana M5 di PROJECT_PLAN, temuan audit belum tercermin di FINAL_REPORT/paper. |
| Deployment readiness | **30** | Hanya berjalan lokal. Docker tidak pernah dibangun, tanpa `.dockerignore`, mode PostgreSQL membuat Experiments kosong, tanpa CI, tanpa commit. |

**Rata-rata: ≈ 69 / 100.**

## 11. Prioritas Tindakan Berikutnya

### P0 — Wajib segera

| # | Tindakan | Mengapa | File/modul | Hasil yang diharapkan | Kriteria keberhasilan | Dependensi |
|---|---|---|---|---|---|---|
| P0-1 | **Perbaikan metodologis + satu kali rerun:** (a) kalender tutup diterapkan ke semua model (atau varian "closure-aware" untuk baseline/ARIMA); (b) pencocokan pembatalan dibatasi per origin | Menjamin RQ1 adil dan pipeline benar-benar bebas look-ahead | `src/models/baselines.py`, `src/models/arima.py`, `src/data/clean.py`, `scripts/prepare_data.py`, `scripts/run_experiments.py`, `scripts/evaluate.py` | Tabel hasil baru dengan baseline yang adil | Forecast Sabtu = 0 untuk semua model; uji leakage baru lulus; rerun selesai (~30 menit, **perlu persetujuan**) | — |
| P0-2 | **Koreksi paper & laporan** | Kesalahan fakta merusak kredibilitas | `research/paper_draft.md`, `FINAL_REPORT.md`, `README.md` | Paper konsisten dengan data | 4 butir bagian 8 diperbaiki; keterbatasan K1/K2/K4 dibahas; angka diperbarui setelah P0-1 | P0-1 |
| P0-3 | **Commit awal + CI** | Melindungi pekerjaan; bukti kualitas untuk portofolio | `.github/workflows/test.yml`, `.gitignore` | Repo dengan riwayat dan badge CI | CI hijau (pytest) di GitHub; tidak ada data/artefak ter-commit (**perlu persetujuan**) | — |
| P0-4 | **Deployment teruji** | Syarat "bisa dijalankan orang lain" | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `src/storage/db.py`, `app/backend/settings.py` | Image terbangun dan compose berjalan | `docker compose up` → `/health` 200, dashboard terbuka, halaman Experiments terisi (seed run ke PostgreSQL), CORS default dibatasi | P0-3 (build di CI) |

### P1 — Penting untuk kualitas

| # | Tindakan | Mengapa | File/modul | Kriteria keberhasilan | Dependensi |
|---|---|---|---|---|---|
| P1-1 | Kalibrasi kebijakan inventory (safety stock berbasis kuantil/empiris, σ multi-window) | Fill rate < target | `src/inventory/policy.py`, `simulation.py`, `scripts/run_inventory.py` | Fill rate realisasi dalam ±2 poin dari target pada SL 0,95 | P0-1 |
| P1-2 | Perbaiki LSTM (log1p/Tweedie loss, tuning nested, refit penuh) | Klaim DL saat ini lemah | `src/models/lstm.py`, `configs/default.yaml` | Validation loss turun jelas; dibandingkan pada protokol yang sama | P0-1 |
| P1-3 | Tambah baseline intermittent (Croston/SBA/TSB) | 87% SKU lumpy; MA paling kuat di volume rendah | `src/models/baselines.py`, `registry.py` | Masuk tabel dan uji statistik | P0-1 |
| P1-4 | Coverage + test yang hilang (report.py, scripts, AppTest) | Uji statistik dan dashboard belum terlindungi | `tests/`, `requirements-dev.txt` | Coverage terukur ≥ 75% pada `src/` dan `app/backend` | P0-3 |
| P1-5 | Tambah origin (6–8) dan interval kepercayaan (bootstrap) | Generalisasi dan kekuatan statistik | `configs/default.yaml`, `scripts/evaluate.py` | CI 95% untuk WRMSSE per model | P0-1 (**perlu persetujuan**, training lebih lama) |
| P1-6 | Perluas literature review dan research gap | Syarat publikasi | `research/literature_review.md`, `research_gap.md` | Tinjauan terstruktur ≥ 2.000 kata dengan sumber terverifikasi | — |

### P2 — Pengembangan tambahan

- **Replikasi M5:** butuh akses Kaggle dan persetujuan pengguna.
- **Forecast probabilistik:** LightGBM kuantil atau DeepAR.
- **Mode future yang lebih realistis:** refit ke data terakhir dan fitur penutupan musiman.
- **Kesiapan produksi:** autentikasi API dan rate limiting; retensi log prediksi; frontend React.

### ⭐ 5 pekerjaan paling penting berikutnya

1. **P0-1:** fairness baseline (kalender tutup) + perbaikan look-ahead pembatalan, lalu satu rerun.
2. **P0-2:** koreksi draft paper dan laporan berdasarkan hasil P0-1.
3. **P0-3:** commit awal dan CI pytest.
4. **P0-4:** Docker/compose yang benar-benar teruji, termasuk `.dockerignore` dan perbaikan PostgreSQL.
5. **P1-1:** kalibrasi safety stock supaya fill rate mencapai target.

## 12. Rekomendasi Teknis

1. **Kalender tutup sebagai informasi bersama.** Simpan daftar hari tutup yang *diketahui di muka* (Sabtu, bank holiday, penutupan Natal dari tahun sebelumnya) di `src/data/calendar.py`. Terapkan sebagai post-processing ke semua model, sehingga perbandingan model hanya mengukur kemampuan prediksi.
2. **Cleaning yang sadar origin.** Jadikan `clean_transactions` menerima parameter `as_of`, atau pindahkan pencocokan pembatalan ke `PanelData.truncate` melalui panel pembatalan terpisah. Tambahkan test: hasil panel ≤ o tidak berubah ketika data > o dihapus.
3. **Test invarian leakage tingkat pipeline.** Jalankan pipeline pada data yang dipotong di origin dan bandingkan dengan panel penuh yang di-truncate. Keduanya harus identik.
4. **LSTM:** target `log1p` atau loss Poisson/Tweedie; embedding SKU; refit pada seluruh histori dengan jumlah epoch hasil early stopping.
5. **Inventory:** gunakan kuantil empiris dari error forecast multi-window (atau quantile regression) untuk safety stock. Laporkan interval kepercayaan bootstrap per-SKU untuk selisih biaya.
6. **Engineering:** tambahkan `ruff` + `pytest-cov` di CI; `.dockerignore`; skrip `scripts/sync_runs_to_db.py` untuk mengisi PostgreSQL dari run yang ada; ubah default `cors_origins` ke `http://localhost:8501`.
7. **Paper:** setiap angka dihasilkan otomatis dari `summary.json` (mis. template Jinja), supaya tidak ada lagi inkonsistensi manual.

---

### Lampiran — Perintah yang dijalankan dalam audit (non-destruktif)

- **Pemeriksaan data:** inspeksi file dan checksum (`shasum`); pembacaan Parquet dengan pandas untuk struktur dan missing values.
- **Pemeriksaan hasil dan riwayat:**
  - rekonstruksi pencocokan pembatalan dengan fungsi proyek;
  - hitung ulang metrik dari prediksi;
  - baca riwayat loss LSTM;
  - baca DB secara read-only (`mode=ro`);
  - cek timeline perubahan dari log sesi.
- **Pengujian aplikasi:**
  - `pytest` (51 passed);
  - API sementara di port 8011 dengan salinan DB, dihentikan setelah uji;
  - Streamlit AppTest untuk 7 halaman, termasuk skenario API mati.
- **Verifikasi referensi:** 22 DOI ke Crossref/DataCite, hanya DOI publik yang dikirim.
- **Pemeriksaan keamanan:** pemindaian pola secret.

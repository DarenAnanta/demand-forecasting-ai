# DECISION LOG

| ID | Tanggal | Keputusan | Alternatif | Alasan |
|---|---|---|---|---|
| D-001 | 2026-12-12 | Python 3.12 via `uv` di `.venv` | Python 3.9 sistem, conda | 3.9 usang; 3.12 punya wheel stabil untuk LightGBM/XGBoost/PyTorch; `uv` cepat & reprodusibel |
| D-002 | 2026-12-12 | Penyimpanan data antara dalam Parquet + downcast dtype | CSV, HDF5, database | Tetap berlaku untuk UCI (panel 1,5 juta baris); alasan awal ditulis untuk M5 |
| D-003 | 2026-12-12 | ~~Holdout akhir = d_1914–d_1941 dari M5~~ **[SUPERSEDED oleh D-008]** → holdout = 28 hari terakhir (2011-11-11 s.d. 2011-12-08), rolling-origin 3 cutoff (2011-09-15, 10-13, 11-10) | Random split, single split | Ground truth publik, sesuai horizon M5 (28 hari), tanpa leakage; rolling origin memberi estimasi yang lebih stabil |
| D-004 | 2026-12-12 | Backend FastAPI + Pydantic; frontend Streamlit memanggil API | React | Streamlit memungkinkan dashboard fungsional penuh dalam Python; pemisahan via API menjaga opsi migrasi ke React |
| D-005 | 2026-12-12 | SQLAlchemy dengan SQLite default, PostgreSQL via `DATABASE_URL` | PostgreSQL wajib | PostgreSQL/Docker tidak terpasang; desain tetap kompatibel PG |
| D-006 | 2026-12-12 | MLflow lokal dengan backend SQLite (`./mlflow.db`) | MLflow server, W&B | Tanpa biaya/akun eksternal, cukup untuk portofolio |
| D-007 | 2026-12-12 | ~~Model berat pada sampel M5~~ **[SUPERSEDED oleh D-008]** → dataset UCI cukup kecil sehingga **semua 8 model dijalankan pada seluruh 1.075 SKU** | Semua model di seluruh series | Keterbatasan 16 GB RAM / waktu CPU; dinyatakan sebagai keterbatasan, perbandingan adil dilakukan pada subset yang sama untuk semua model |
| D-008 | 2026-12-12 | **Dataset diganti dari M5 (Kaggle) ke UCI Online Retail (id 352)** | Menunggu re-autentikasi Kaggle | Instruksi pengguna setelah Kaggle MCP terblokir; UCI berlisensi CC BY 4.0 dan bisa diunduh tanpa akun. Konsekuensi: tidak ada hierarki store/kategori → WRMSSE diadaptasi (3 level), analisis "per store" diganti per kelas demand & tier volume; riwayat hanya 373 hari |
| D-009 | 2026-12-12 | Unit analisis = demand harian per SKU, agregat semua negara | SKU × negara | 91% baris UK, negara lain sangat jarang; persediaan peritel online dikelola terpusat |
| D-010 | 2026-12-12 | Pesanan yang dibatalkan dicocokkan & dihapus dari demand | Mengabaikan pembatalan; netting total | Pesanan batal tidak mengonsumsi stok; netting kasar membuat demand negatif. Pencocokan persis (customer, SKU, qty) menghapus outlier 80.995 & 74.215 unit |
| D-011 | 2026-12-12 | Seleksi 1.075 SKU dengan kriteria yang hanya memakai data ≤ origin pertama | Top-N berdasarkan seluruh periode | Menghindari look-ahead/survivorship bias |
| D-012 | 2026-12-12 | Model ML global dengan strategi **direct, horizon sebagai fitur**, fitur dihitung pada origin | Recursive; satu model per horizon | Tanpa akumulasi error rekursif, satu model untuk 28 horizon, leakage-safe by construction, mudah diuji |
| D-013 | 2026-12-12 | Objektif Tweedie (power 1,3) untuk XGBoost/LightGBM | MSE, Poisson | Demand hitung dengan banyak nol & ekor berat; praktik umum di M5 |
| D-014 | 2026-12-12 | AutoARIMA via statsforecast (m = 7), fallback seasonal naive | statsmodels SARIMAX orde tetap | Pemilihan orde otomatis yang cepat untuk 1.075 deret; fallback mencegah kegagalan diam-diam |
| D-015 | 2026-12-12 | LSTM global MIMO + penskalaan per window (DeepAR-style) + early stopping pada 28 hari terakhir data training | LSTM per SKU; seq2seq | Riwayat per SKU terlalu pendek untuk model lokal; early stopping tanpa menyentuh test window |
| D-016 | 2026-12-12 | **Isolasi proses untuk PyTorch** (subprocess di eksperimen, worker di API) | Satu proses | libomp torch dan libomp Homebrew (LightGBM/XGBoost) crash/deadlock dalam satu proses (ISSUE-005) |
| D-017 | 2026-12-12 | Metrik utama: WRMSSE (adaptasi) + RMSSE per SKU + WAPE; MAPE hanya y > 0 | MAPE sebagai metrik utama | MAPE tak terdefinisi pada nol (58% SKU-hari nol) |
| D-018 | 2026-12-12 | Uji Friedman + Wilcoxon signed-rank berpasangan per SKU dengan koreksi Holm | Hanya membandingkan rata-rata | Menghindari klaim "lebih baik" tanpa signifikansi |
| D-019 | 2026-12-12 | Kebijakan inventory (R, S) lost-sales, σ forecast = RMSE origin sebelumnya | (s, Q) continuous review; σ in-sample | Periodic review realistis untuk pemesanan mingguan; σ out-of-sample mencegah safety stock terlalu optimis |
| D-020 | 2026-12-12 | Hyperparameter tidak di-tuning ekstensif | Grid/Bayesian search pada test | Mencegah overfitting pada test window; keterbatasan dicatat |

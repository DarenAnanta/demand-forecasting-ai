# Methodology (v2)

## Tujuan penelitian
1. Membandingkan akurasi metode baseline, statistik, ML, dan DL untuk peramalan demand harian SKU di bawah
   protokol rolling-origin yang bebas leakage.
2. Mengidentifikasi model terbaik per karakteristik produk (kelas demand, tier volume).
3. Mengukur pengaruh horizon (7, 14, 28 hari) terhadap akurasi.
4. Menguji apakah kebijakan persediaan berbasis forecast lebih efisien daripada kebijakan baseline, dan apakah
   akurasi yang lebih baik berarti biaya persediaan yang lebih rendah.

## Research questions, hipotesis, dan hasil

| RQ | Hipotesis (H1) | Uji | Hasil v2 (lihat `experiments/results/`) |
|---|---|---|---|
| RQ1 | H1a: model ML/DL global memiliki error lebih rendah daripada AutoARIMA | DM (HAC lag 7, HLN, Holm) pada loss harian; bootstrap SKU berpasangan; Wilcoxon-Holm per SKU; Friedman | **Didukung sebagian.** WRMSSE: LSTM 0,633, RF 0,656, LightGBM 0,689, XGBoost 0,701 vs AutoARIMA 0,719. LSTM signifikan lebih baik daripada AutoARIMA pada DM (p_holm 0,015). Per SKU (RMSSE) hanya XGBoost yang lebih baik daripada AutoARIMA; LSTM dan RF lebih buruk. Efek per SKU kecil |
| RQ2 | H1b: peringkat model berbeda antar kelas demand dan tier volume | RMSSE rata-rata per kelompok; proporsi SKU-origin terbaik | **Didukung.** MA terbaik pada SKU intermittent (0,947) dan volume rendah (0,901); pada volume tinggi semua model non-naive hampir setara (0,692–0,703) |
| RQ3 | H1c: error meningkat dengan horizon | WRMSSE kumulatif H = 7, 14, 28; RMSSE per bucket | **Tidak didukung secara monoton.** Error terendah pada h 8–14 dan tertinggi pada h 15–28; siklus mingguan dan ramp pra-Natal lebih dominan. Peringkat model stabil |
| RQ4 | H1d: kebijakan berbasis forecast lebih murah daripada baseline MA-28; H1e: WRMSSE berkorelasi positif dengan biaya | Wilcoxon per SKU vs baseline; biaya pada fill rate yang disamakan; Spearman antar model | **H1d didukung pada target SL** (−4% s.d. −17%, sebagian besar signifikan), tetapi sebagian besar karena stok lebih tinggi; pada fill rate yang disamakan selisihnya −1,2% s.d. +3,3%. **H1e lemah** (ρ = 0,24, n = 8) |

## Variabel
- **Independen:** metode forecasting (8 level); horizon; kelas demand; tier volume; metode safety stock
  (normal, empiris); service level, lead time, dan multiplier biaya (analisis sensitivitas).
- **Dependen:** WRMSSE, RMSSE, MAE, RMSE, WAPE, MAPE (y > 0), sMAPE, bias; waktu training dan inferensi;
  biaya total, fill rate, unit hilang, laju hari stockout, nilai inventori rata-rata, porsi hari overstock.
- **Kontrol:** SKU, origin, horizon 28, dan kalender operasional sama untuk semua model; seed 42; fitur
  identik untuk model global.

## Dataset dan unit analisis
- UCI Online Retail (Chen, 2015). Setelah pembersihan didapat panel harian 3.786 SKU × 373 hari; 1.092 SKU
  dimodelkan (seleksi as-of 2011-07-21). Rincian ada di `DATA_PIPELINE.md` dan `DATA_AUDIT.md`.
- **Unit analisis:** deret demand harian per SKU, diagregasi atas semua negara karena persediaan dikelola
  terpusat. Demand diproksikan dengan penjualan bersih.
- **Point-in-time:** pada origin o, pembatalan yang terjadi setelah o tidak diketahui sehingga penjualannya
  tetap dihitung. Kalender operasional dan metadata SKU dihitung dari data ≤ o.

## Model

| Keluarga | Model | Implementasi |
|---|---|---|
| Baseline | Naive (nilai hari buka terakhir), Seasonal Naive (minggu lalu), Moving Average (56 hari buka, tuned) | `src/models/baselines.py` |
| Statistik | AutoARIMA per SKU pada deret hari buka (periode musiman = jumlah hari buka per minggu), fallback seasonal naive | statsforecast |
| ML | Random Forest, XGBoost (Tweedie), LightGBM (Tweedie); model global, strategi direct dengan `h` sebagai fitur; fitur lag, rolling, hari yang sama dalam minggu, recency, harga, dan kalender hari target | scikit-learn, xgboost, lightgbm |
| DL | LSTM global (window 56, MIMO 28 output), input log1p, output softplus, loss Tweedie (p = 1,3), hari tutup di-mask, early stopping lalu refit `best_epoch` | PyTorch |

Semua model memberi 0 pada hari tutup (D-021). Hyperparameter: `configs/tuned.yaml` (D-025).

## Metrik
Definisi lengkap ada di `src/evaluation/metrics.py`.
- MAE, RMSE (unit); WAPE = Σ|e| / Σy; bias = Σ(ŷ − y) / Σy.
- MAPE hanya pada y > 0, dengan coverage dilaporkan; sMAPE dengan 0/0 = 0.
- RMSSE = √(MSE_h / MSE naive-1 in-sample sejak penjualan pertama) (Hyndman & Koehler, 2006;
  Makridakis et al., 2022).
- **WRMSSE (adaptasi):** 3 level (total, kelas demand, SKU), bobot revenue 28 hari terakhir sebelum origin,
  rata-rata berbobot sama antar level. **Tidak dapat dibandingkan** dengan skor M5 resmi (12 level).

## Inferensi statistik (D-028)
- **Diebold–Mariano** (Diebold & Mariano, 1995):
  - diferensial loss harian pada 72 hari buka dari 3 window test;
  - variansi Newey–West lag 7 (Newey & West, 1987) dengan koreksi sampel kecil HLN (Harvey et al., 1997);
  - p-value dikoreksi Holm (Holm, 1979);
  - dua loss: error kuadrat terskala SKU berbobot revenue, dan error kuadrat terskala deret total.
- **Bootstrap SKU berpasangan** (Efron, 1979): 500 resample untuk CI 95% WRMSSE dan selisihnya.
- **Wilcoxon signed-rank** dengan koreksi Holm, plus effect size rank-biserial; **Friedman** pada RMSSE per
  SKU × window.
- **Ljung–Box** (Ljung & Box, 1978) pada residual agregat harian.
- **Aturan pemilihan model** ditetapkan sebelum run final (D-026; lihat `model_selection.json`).

## Kebijakan inventory (RQ4, D-027)
Periodic review (R, S) dengan lost sales: R = 7, L = 3, interval proteksi P = R + L = 10 hari. Target
`service_level` = **fill rate** β = 0,95.
- **Baseline `baseline_ma28`:** S = μ₂₈·P + SS_normal(σ₂₈·√P), dengan μ₂₈ dan σ₂₈ dari 28 hari terakhir
  (konstan selama window). Kebijakan ini tidak memakai model.
- **`<model>|normal`:** S_t = Σ forecast pada [t, t+P) + SS, dengan SS dari fungsi loss normal G(k) sehingga
  ekspektasi kekurangan per siklus = (1 − β) × demand siklus. σ adalah RMSE harian model pada window
  sebelumnya × √P.
- **`<model>|empirical`:** forecast yang sama; SS bebas distribusi dari error kumulatif P hari model pada
  window sebelumnya (menangkap bias, skew, dan autokorelasi).
- **Kontrol leakage:** hanya window yang berakhir ≤ origin yang dipakai untuk statistik error. Origin validasi
  menyediakan riwayat error untuk test pertama.
- **Biaya (asumsi, `configs/inventory.yaml`):**
  - holding 25%/tahun × biaya unit (60% harga);
  - ordering £15 per pesanan;
  - penalti 50% harga per unit hilang;
  - stok awal 7 hari demand rata-rata.
- **Analisis:**
  - perbandingan pada target SL;
  - kurva service level (0,80–0,99) dan biaya pada fill rate yang disamakan;
  - lead time 1/3/7 hari;
  - 27 skenario multiplier biaya (0,5/1/2 × holding, ordering, stockout);
  - Wilcoxon per SKU vs baseline;
  - Spearman antara akurasi dan hasil inventory.
- **Hasil simulasi bersifat relatif.** Angka-angka ini bukan biaya operasional peritel.

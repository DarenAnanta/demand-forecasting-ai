# Methodology

## Research objectives
1. Membandingkan akurasi metode baseline, statistik, ML, dan DL untuk peramalan demand harian SKU.
2. Mengidentifikasi model terbaik per karakteristik produk (kelas demand, tier volume).
3. Mengukur pengaruh horizon (1–7, 8–14, 15–28 hari) terhadap akurasi.
4. Menguji apakah forecast yang lebih akurat menghasilkan kebijakan persediaan yang lebih efisien dalam simulasi.

## Research questions & hipotesis

| RQ | Pertanyaan | Hipotesis (H1) | Uji |
|---|---|---|---|
| RQ1 | Bagaimana performa model statistik dibandingkan ML? | H1a: model ML global (LightGBM/XGBoost) memiliki RMSSE per-SKU lebih rendah daripada AutoARIMA | Wilcoxon signed-rank berpasangan per SKU (Holm), α = 0,05; Friedman untuk semua model |
| RQ2 | Model mana terbaik pada berbagai karakteristik produk? | H1b: peringkat model berbeda antara SKU lumpy dan erratic, dan antar tier volume | RMSSE rata-rata per kelompok; proporsi SKU di mana tiap model terbaik |
| RQ3 | Bagaimana pengaruh horizon? | H1c: error meningkat dengan horizon untuk semua model; model global lebih stabil daripada naive | WAPE per h, RMSSE per bucket |
| RQ4 | Apakah forecast menghasilkan rekomendasi inventory yang lebih efisien? | H1d: kebijakan berbasis forecast ML memiliki biaya total simulasi lebih rendah daripada baseline MA28 statis pada service level target yang sama; H1e: WRMSSE berkorelasi positif dengan biaya | Wilcoxon per SKU (biaya) vs baseline; Spearman ρ antar model |

## Variabel

- **Independen**: metode forecasting (8 level); horizon; kelas demand; tier volume; service level (simulasi).
- **Dependen**: MAE, RMSE, MAPE, sMAPE, WAPE, RMSSE, WRMSSE; waktu training & inferensi; biaya total, fill rate, stockout rate, inventori rata-rata, overstock.
- **Kontrol**: SKU sama, origin sama, horizon 28, fitur & data identik untuk model global, seed 42.

## Dataset & unit analisis
- UCI Online Retail (Chen, 2015), dibersihkan → panel harian 1.075 SKU × 373 hari.
- **Unit analisis**: deret demand harian per SKU (agregat seluruh negara, karena persediaan dikelola terpusat).

## Model
| Keluarga | Model | Implementasi |
|---|---|---|
| Baseline | Naive, Seasonal Naive (m = 7), Moving Average (28) | `src/models/baselines.py` |
| Statistik | AutoARIMA musiman (m = 7) per SKU, fallback seasonal naive | statsforecast |
| ML | Random Forest, XGBoost (Tweedie), LightGBM (Tweedie) — model global, strategi direct dengan `h` sebagai fitur | scikit-learn, xgboost, lightgbm |
| DL | LSTM global seq-to-vector (MIMO 28 output), penskalaan per window, early stopping pada 28 hari terakhir data training | PyTorch |

## Metrik
Definisi lengkap ada di `src/evaluation/metrics.py`. Ringkasnya:
- MAE, RMSE: skala unit.
- MAPE hanya pada y > 0 (coverage dilaporkan); sMAPE dengan 0/0 = 0.
- WAPE = Σ|e| / Σy.
- RMSSE = sqrt(MSE_h / MSE naive-1 in-sample sejak penjualan pertama) (Makridakis et al., 2022a).
- **WRMSSE (adaptasi)**: 3 level (total, kelas demand, SKU), bobot revenue 28 hari terakhir training, rata-rata level berbobot sama. Karena tidak ada hierarki toko/kategori, nilai ini **tidak dapat dibandingkan** dengan skor M5 resmi.

## Kebijakan inventory (RQ4)
Periodic review (R, S), lost sales, R = 7, L = 3 (asumsi).
- **Baseline**: S = μ₂₈·(R+L) + z·σ₂₈·√(R+L), dengan μ₂₈ dan σ₂₈ dari 28 hari terakhir penjualan (konstan).
- **Forecast-based**: S_t = Σ forecast selama (R+L) hari sejak t + z·σ̂·√(R+L), dengan σ̂ = RMSE model pada origin sebelumnya (out-of-sample).
- Biaya: holding 25%/tahun × biaya unit (60% harga), ordering £15/pesanan, penalti stockout 50% harga/unit hilang, stok awal = 7 hari rata-rata demand. Semua adalah **asumsi** (`configs/inventory.yaml`).

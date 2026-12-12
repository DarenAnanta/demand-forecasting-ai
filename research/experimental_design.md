# Experimental Design (v2)

Dokumen ini menjelaskan protokol eksperimen run final `v2`. Semua angka hasil ada di
`experiments/results/` (dibangkitkan skrip, bukan diketik manual). Keputusan desain dirujuk ke `DECISION_LOG.md`.

## 1. Split kronologis dan rolling origin (D-023)

```
hari:   0 ─────────── 232 ─── 260 ─── 288 ─── 316 ─── 344 ──── 372
      2010-12-01   07-21   08-18   09-15   10-13   11-10   2011-12-08
                   └─ validasi ─┘  └──────── test ────────┘
origin o: latih pada [0, o] (point-in-time) → forecast hari o+1 … o+28
```

| Peran | Origin | Tanggal | Dipakai untuk |
|---|---|---|---|
| Validasi | 232, 260 | 2011-07-21, 2011-08-18 | tuning hyperparameter, riwayat error awal untuk safety stock empiris |
| Test | 288, 316, 344 | 2011-09-15, 2011-10-13, 2011-11-10 | **semua hasil utama**, uji statistik, simulasi inventory |

- Tidak ada random split. Model dilatih ulang dari nol di setiap origin.
- `PanelData.truncate(o)` memotong data sebelum diberikan ke model. Penjualan yang baru dibatalkan setelah o
  dikembalikan (point-in-time, D-022).
- Window test tidak dipakai untuk keputusan apa pun (tuning, pemilihan fitur, aturan seleksi model).
- Horizon utama 28 hari. Analisis tambahan H ≤ 7 dan H ≤ 14 diambil dari forecast 28 hari yang sama
  (kumulatif), jadi tidak ada pelatihan ulang.

## 2. Populasi SKU dan kalender

- **SKU:** 1.092 SKU dipilih as-of 2011-07-21 dengan kriteria relatif (umur ≥ 140 hari, ≥ 50 hari aktif,
  penjualan terakhir ≤ 30 hari). Semua model dievaluasi pada SKU dan origin yang sama.
- **Kalender operasional** (D-021): dipelajari dari riwayat ≤ origin, yaitu tutup Sabtu, tutup pada libur bank
  UK, dan tutup akhir tahun 24 Des–2 Jan. Semua model memberi 0 pada hari tutup. Baseline dan AutoARIMA
  diestimasi hanya pada hari buka, sehingga informasi kalender diberikan secara adil ke semua model.

## 3. Tuning terkontrol (D-025)

- Random search berbenih (trial 0 = default), hanya pada 2 origin validasi, dengan kriteria rata-rata WRMSSE.
- Jumlah trial: MA 4, RF 5, XGBoost 10, LightGBM 10, LSTM 4. Log per trial ada di `experiments/tuning/*.csv`
  dan hasilnya di `configs/tuned.yaml`.

| Model | Terpilih | WRMSSE validasi (tuned vs default) |
|---|---|---|
| MA | window 56 | 0,694 vs 0,708 |
| RF | max_depth 20, max_features 0,5, min_samples_leaf 50 | 0,736 vs 0,775 |
| XGBoost | lr 0,02, max_depth 9, n_est 400, colsample 0,6, min_child_weight 5, Tweedie 1,3 | 0,727 vs 0,743 |
| LightGBM | num_leaves 31, lr 0,02, n_est 800, min_child_samples 50, colsample 0,6, Tweedie 1,5 | 0,722 vs 0,742 |
| LSTM | default (hidden 64, window 56, lr 0,001); tidak ada trial yang lebih baik | 0,6696 |

## 4. Run dan reprodusibilitas

```bash
make tune        # opsional: configs/tuned.yaml
make experiment  # run v2: 8 model × 5 origin (+ model produksi pada seluruh data)
make ablation    # run v2-ablation: 6 varian pada 3 origin test
make evaluate    # tabel, uji statistik, figur
make inventory   # simulasi inventory
```

- Seed 42. Konfigurasi, split, versi library, commit git, dan SHA-256 panel disimpan di
  `artifacts/models/v2/manifest.json` serta `artifacts/results/v2/config.json`.
- Prediksi mentah per (model, origin, SKU, h) disimpan di `artifacts/results/v2/predictions_*.parquet`.
- Reprodusibilitas dicek: WRMSSE validasi LightGBM dan LSTM pada run final sama dengan nilai saat tuning.
  Titik WRMSSE bootstrap juga sama dengan WRMSSE backtest (assert, toleransi 1e-6).
- Waktu diukur dengan `perf_counter` secara berurutan; LSTM dijalankan di subprocess terpisah, tidak paralel.
  Mac sempat masuk idle sleep selama run, tetapi waktu terukur tetap valid (ISSUE-023).

## 5. Analisis dan output

| Analisis | Output (`experiments/results/`) |
|---|---|
| Tabel utama 3 origin test + CI bootstrap | `table_main_test.csv`, `RESULTS.md` |
| Per origin (validasi dan test) | `runs_all_origins.csv`, `table_validation.csv` |
| Aturan pemilihan model (D-026) | `model_selection.json` |
| Diebold–Mariano berpasangan | `dm_tests_pairwise.csv` |
| Wilcoxon, Friedman | `wilcoxon_vs_arima.csv`, `wilcoxon_vs_lstm.csv`, `statistical_tests.json` |
| Horizon 7/14/28 dan bucket | `table_cumulative_horizon.csv`, `table_by_horizon_bucket.csv`, `wape_by_h.csv` |
| Kelas demand, tier volume, SKU terbaik | `table_by_demand_class.csv`, `table_by_volume_tier.csv`, `share_best_per_sku.csv` |
| Residual | `residual_analysis.csv`, `bias_by_weekday.csv` |
| Ablasi | `ablation_study.csv` |
| Inventory | `inventory_summary.*`, `inventory_by_window.csv`, `inventory_fill_by_window.csv`, `inventory_service_level_grid.csv`, `inventory_cost_at_matched_fill.csv`, `inventory_sensitivity_*.csv`, `inventory_wilcoxon_vs_baseline.csv` |

## 6. Studi ablasi

| Varian | Pertanyaan |
|---|---|
| `naive_nocal`, `ma_nocal`, `arima_nocal` | Berapa kontribusi informasi kalender (hari tutup) untuk model sederhana? |
| `lgbm_no_calendar` | Berapa kontribusi fitur kalender untuk model ML? |
| `lgbm_no_price` | Apakah fitur harga membantu? |
| `lgbm_no_same_weekday` | Apakah lag hari yang sama dalam minggu membantu? |

Varian dibandingkan dengan model penuhnya pada 3 origin test, memakai ΔWRMSSE dan uji DM (Holm).

## 7. Ancaman validitas

- **Internal:** seed tetap; data, SKU, dan origin identik untuk semua model; tidak ada keputusan yang memakai
  test set; aturan seleksi model ditetapkan sebelum run final.
- **Statistik:** hanya 3 window test × 28 hari, dengan 72 hari buka untuk uji DM, sehingga daya uji terbatas.
  Asumsi stasioneritas diferensial loss untuk uji DM hanya terpenuhi secara aproksimatif (ada ramp pra-Natal).
- **Eksternal:** satu peritel, satu musim (pra-Natal 2011). Hasil tidak digeneralisasi tanpa replikasi; M5
  [BLOCKED].
- **Konstruk:** demand diproksikan dengan penjualan bersih (stockout tidak teramati); WRMSSE diadaptasi 3 level;
  biaya inventory adalah asumsi.

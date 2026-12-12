# Experimental Design

## Split kronologis & rolling origin

```
hari:  0 ───────────────────────── 288 ──── 316 ──── 344 ──── 372
       2010-12-01           2011-09-15  10-13   11-10    12-08
origin 1: train [0, 288]  → evaluasi [289, 316]
origin 2: train [0, 316]  → evaluasi [317, 344]
origin 3: train [0, 344]  → evaluasi [345, 372]   ← test window akhir (28 hari)
```

- Tidak ada random split. Model dilatih ulang dari nol di setiap origin.
- Backtester memotong data (`PanelData.truncate`) sebelum diberikan ke model.
- Model global memakai origin latih setiap 7 hari ke belakang dari origin evaluasi; hanya target ≤ origin yang dipakai.
- Hyperparameter **tidak di-tuning ekstensif** (nilai wajar dari praktik M5, `configs/default.yaml`). Ini menghindari overfitting pada test window, tetapi membuat hasil ML/DL berpotensi suboptimal (keterbatasan).

## Skala eksperimen
1. **Dev subset**: 100 SKU acak, origin 3, semua model (uji pipeline) → run `dev_smoke`.
2. **Eksperimen utama**: seluruh 1.075 SKU × 3 origin × 8 model → run `main`. Semua model dievaluasi pada SKU dan origin yang sama.

## Prosedur
```bash
python scripts/run_experiments.py --tag main --save-models   # forecasts + runs (DB + MLflow)
python scripts/evaluate.py --tag main                         # tabel, uji statistik, figur
python scripts/run_inventory.py --tag main                    # simulasi inventory
```

## Analisis
| Analisis | Output |
|---|---|
| Tabel utama (test window) | `experiments/results/table_test_origin.csv` |
| Rata-rata ± sd tiga origin | `table_mean_over_origins.csv` |
| Per horizon | `table_by_horizon_bucket.csv`, `wape_by_h.csv`, `reports/figures/10_wape_by_horizon.png` |
| Per kelas demand / tier volume | `table_by_demand_class.csv`, `table_by_volume_tier.csv` |
| Uji signifikansi | `statistical_tests.json`, `wilcoxon_vs_*.csv` |
| Akurasi vs komputasi | `reports/figures/12_accuracy_vs_cost.png` |
| Inventory | `inventory_summary.csv/json`, `inventory_all.csv`, figur 15–16 |

## Kontrol validitas
- **Internal**: seed tetap, data identik, waktu diukur dengan proses berurutan (subprocess LSTM tidak berjalan paralel dengan model lain).
- **Eksternal**: satu dataset, satu musim. Hasil tidak digeneralisasi tanpa replikasi.
- **Konstruk**: demand = penjualan bersih. WRMSSE diadaptasi. Biaya inventory = asumsi.

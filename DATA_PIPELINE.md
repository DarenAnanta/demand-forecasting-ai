# DATA PIPELINE

Pipeline dapat diulang dari nol dengan:

```bash
python scripts/download_data.py     # unduh + verifikasi SHA-256 + ekstrak ke data/raw/online_retail/
python scripts/prepare_data.py      # raw -> interim -> processed (±3 detik)
python scripts/run_eda.py           # figur EDA + reports/eda_stats.json
```

## Alur

```
data/raw/online_retail/Online Retail.xlsx   (tidak pernah diubah)
        │  src/data/load.py      read_excel (ID sebagai string) → cache parquet
        ▼
data/interim/online_retail_raw.parquet
        │  src/data/clean.py     duplikat → kode produk → batas tanggal → pisah pembatalan
        │                        → hapus baris invalid → cocokkan pembatalan → Revenue, Date
        ▼
data/interim/transactions_clean.parquet  (518.076 baris)
        │  src/data/panel.py     agregasi SKU×hari, kalender lengkap, isi 0, harga rata-rata
        ▼
data/processed/panel_all.parquet         (3.786 SKU × 373 hari)
        │  select_skus()         kriteria hanya dari data ≤ origin pertama
        ▼
data/processed/panel.parquet             (1.075 SKU × 373 hari = 400.975 baris)
data/processed/sku_meta.parquet          (kelas demand, tier volume, statistik — data ≤ origin pertama)
data/processed/data_report.json          (laporan pembersihan & cakupan)
```

## Aturan pencocokan pembatalan

Satu baris pembatalan `C…` menghapus **satu** baris penjualan dengan `CustomerID`, `StockCode`, dan `|Quantity|` yang sama, dan tanggal penjualan ≤ tanggal pembatalan (dipilih yang paling akhir). Pembatalan parsial/retur yang tidak cocok persis tidak mengurangi penjualan, karena barang kemungkinan dibeli di luar jendela data atau sebagian dikembalikan setelah dikonsumsi. Alasan: pesanan yang dibatalkan tidak mengonsumsi stok, sehingga tidak boleh dihitung sebagai demand untuk keperluan inventory.

## Optimasi memori

- Panel penuh hanya ±1,5 juta baris; `float32`/`int16`/`category` → < 30 MB di RAM.
- Model memakai `PanelData` (array NumPy lebar `n_sku × n_hari`), sehingga fitur dihitung secara vektorisasi.
- Set training model global: ±1,1 juta baris × 44 fitur float32 ≈ 200 MB.

## Pencegahan leakage

1. `PanelData.truncate(origin)` dipanggil oleh backtester **sebelum** model melihat data.
2. Fitur dihitung hanya dari kolom ≤ origin (diuji di `tests/test_features.py`: nilai masa depan diubah → fitur tidak berubah).
3. Seleksi SKU dan metadata (kelas demand) hanya memakai data ≤ origin pertama.
4. σ error forecast untuk simulasi inventory diambil dari origin **sebelumnya**.

## Reproduksibilitas

- Seed global 42 (`configs/default.yaml`), checksum dataset diverifikasi.
- Semua path relatif terhadap root proyek (`src/utils/config.py`).

# DATA PIPELINE

Pipeline dapat diulang dari nol dengan:

```bash
python scripts/download_data.py     # unduh + verifikasi SHA-256 + ekstrak ke data/raw/online_retail/
python scripts/prepare_data.py      # raw -> interim -> processed, dengan validasi di tiap tahap (±5 detik)
python scripts/run_eda.py           # figur EDA + reports/eda_stats.json
```

## Alur

```
data/raw/online_retail/Online Retail.xlsx   (tidak pernah diubah)
        │  src/data/load.py      read_excel (ID sebagai string) → cache parquet
        ▼
data/interim/online_retail_raw.parquet
        │  src/data/validate.py  validate_raw (kolom, tipe, rentang tanggal)
        │  src/data/clean.py     duplikat → kode produk → batas tanggal → pisah pembatalan
        │                        → hapus baris invalid → cocokkan pembatalan (kronologis, dengan CancelDate)
        │  src/data/validate.py  validate_clean, validate_cancelled
        ▼
data/interim/transactions_clean.parquet  (518.076 baris; versi akhir)
        │  src/data/panel.py     agregasi SKU×hari, kalender lengkap, isi 0, harga rata-rata
        ▼
data/processed/panel_all.parquet         (3.786 SKU × 373 hari)
        │  split_origins()       5 origin: 2 validasi + 3 test (configs/default.yaml)
        │  asof_long()           panel "seperti diketahui" pada origin validasi pertama
        │  select_skus()         kriteria relatif terhadap cutoff itu (tanpa look-ahead)
        │  validate_panel()      kalender kontinu, tanpa duplikat, sales ≥ 0, harga valid
        ▼
data/processed/panel.parquet             (1.092 SKU × 373 hari)
data/processed/sku_meta.parquet          (kelas demand, tier volume, statistik — as-of cutoff)
data/processed/cancel_adjustments.parquet (penjualan yang dibatalkan + CancelDate → rekonstruksi point-in-time)
data/processed/data_report.json          (laporan pembersihan, origin, cakupan, kalender, SHA-256 panel)
```

## Aturan pencocokan pembatalan

Satu baris pembatalan `C…` menghapus **satu** baris penjualan dengan `CustomerID`, `StockCode`, dan `|Quantity|` yang sama, dan tanggal penjualan ≤ tanggal pembatalan (dipilih yang paling akhir). Pembatalan diproses kronologis sehingga hasilnya konsisten untuk setiap prefiks waktu. **v2 (point-in-time):** tanggal pembatalan disimpan; pada origin o, penjualan yang baru dibatalkan setelah o masih dihitung sebagai demand (itulah informasi yang tersedia saat itu). Besar koreksi: 3.531 / 1.867 / 1.556 / 1.239 / 496 unit pada lima origin (0,017–0,17% unit riwayat). Pembatalan parsial/retur yang tidak cocok persis tidak mengurangi penjualan, karena barang kemungkinan dibeli di luar jendela data atau sebagian dikembalikan setelah dikonsumsi. Alasan: pesanan yang dibatalkan tidak mengonsumsi stok, sehingga tidak boleh dihitung sebagai demand untuk keperluan inventory.

## Optimasi memori

- Panel penuh hanya ±1,5 juta baris; `float32`/`int16`/`category` → < 30 MB di RAM.
- Model memakai `PanelData` (array NumPy lebar `n_sku × n_hari`), sehingga fitur dihitung secara vektorisasi.
- Set training model global: ±1,1 juta baris × 44 fitur float32 ≈ 200 MB.

## Pencegahan leakage

1. `PanelData.truncate(origin)` dipanggil oleh backtester **sebelum** model melihat data; hasilnya point-in-time (pembatalan sesudah origin dibatalkan kembali), diuji termasuk truncate bertingkat.
2. Fitur dihitung hanya dari kolom ≤ origin (diuji di `tests/test_features.py`: nilai masa depan diubah → fitur tidak berubah).
3. Seleksi SKU dan metadata (kelas demand) hanya memakai data yang diketahui pada origin validasi pertama.
4. Kalender operasional dipelajari ulang pada tiap origin dari total penjualan toko ≤ origin.
5. Tuning hanya pada 2 origin validasi; 3 origin test tidak dipakai untuk pilihan apa pun.
6. Error forecast untuk safety stock inventory hanya dari window yang **selesai** ≤ origin.

## Reproduksibilitas

- Seed global 42 (`configs/default.yaml`), checksum dataset diverifikasi; SHA-256 panel dicatat di `data_report.json` dan di `config.json` tiap run (`src/utils/provenance.py`: commit git, versi library, platform).
- Semua path relatif terhadap root proyek (`src/utils/config.py`).

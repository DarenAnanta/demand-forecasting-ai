# DATA DICTIONARY

## Sumber

| Item | Nilai |
|---|---|
| Dataset | **Online Retail** — UCI Machine Learning Repository, id 352 |
| Pembuat | Daqing Chen (Chen, 2015), DOI [10.24432/C5BW33](https://doi.org/10.24432/C5BW33) |
| Lisensi | **CC BY 4.0** (boleh dipakai & dibagikan dengan atribusi) |
| URL unduhan | https://archive.ics.uci.edu/static/public/352/online+retail.zip |
| SHA-256 zip | `f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b` |
| Isi | `Online Retail.xlsx` — 541.909 baris × 8 kolom |
| Konteks | Peritel online asal UK (non-store) yang menjual hadiah/perlengkapan; banyak pelanggan adalah grosir. Periode 2010-12-01 s.d. 2011-12-09 |

> Catatan: dataset awalnya direncanakan M5 (Kaggle). Karena akses Kaggle MCP terblokir autentikasi, pengguna memutuskan beralih ke UCI Online Retail (lihat DECISION_LOG D-008).

## 1. Data mentah (`data/raw/online_retail/Online Retail.xlsx`)

| Kolom | Tipe (dibaca) | Deskripsi | Catatan kualitas |
|---|---|---|---|
| `InvoiceNo` | string | Nomor faktur 6 digit. Awalan `C` = pembatalan; `A` = penyesuaian bad debt | 9.288 baris `C`, 3 baris `A` |
| `StockCode` | string | Kode produk 5 digit (+ huruf varian, mis. `85123A`) | 33 kode non-produk (POST, DOT, M, BANK CHARGES, AMAZONFEE, gift_*, DCGS*) |
| `Description` | string | Nama produk | 1.454 kosong; beberapa sel berisi angka; teks penyesuaian stok ("damaged") |
| `Quantity` | int64 | Jumlah unit per baris | Min −80.995, maks 80.995; 10.624 baris ≤ 0 |
| `InvoiceDate` | datetime | Tanggal & jam transaksi | Tidak ada transaksi hari Sabtu; hari terakhir terpotong 12:50 |
| `UnitPrice` | float64 | Harga per unit (GBP) | 2.517 baris ≤ 0; 2 baris negatif (bad debt) |
| `CustomerID` | float64 | ID pelanggan 5 digit | 135.080 kosong (24,9%) |
| `Country` | string | Negara pelanggan | 38 negara; UK = 91,4% baris |

## 2. Transaksi bersih (`data/interim/transactions_clean.parquet`)

Kolom mentah + `Revenue = Quantity × UnitPrice` (GBP) + `Date` (tanggal tanpa jam). 518.076 baris.

## 3. Panel harian (`data/processed/panel_all.parquet`, `panel.parquet`)

Grain: **satu baris per StockCode × hari** (kalender lengkap, hari tanpa penjualan diisi 0).

| Kolom | Tipe | Deskripsi |
|---|---|---|
| `StockCode` | category | Kode SKU |
| `Date` | datetime64 | Hari (2010-12-01 … 2011-12-08, 373 hari) |
| `sales` | float32 | **Target**: unit terjual bersih per hari (setelah pembatalan yang cocok dihapus) |
| `revenue` | float32 | Revenue harian (GBP) |
| `n_orders` | int16 | Jumlah faktur unik yang memuat SKU |
| `price` | float32 | Harga rata-rata tertimbang = revenue/sales; NaN jika sales = 0 |

`panel_all` = 3.786 SKU merchandise; `panel` = 1.092 SKU terpilih untuk pemodelan (v2). `sales` adalah versi **akhir** (semua pembatalan yang cocok sudah diterapkan); versi point-in-time per origin direkonstruksi dengan `cancel_adjustments.parquet`.

## 3b. Penyesuaian point-in-time (`data/processed/cancel_adjustments.parquet`, v2)

Satu baris per (SKU, hari penjualan, hari pembatalan) untuk penjualan yang kemudian dibatalkan (1.720 baris, SKU terpilih). `PanelData.truncate(o)` menambahkan kembali `units`/`revenue` untuk baris dengan `CancelDate > o`, sehingga model pada origin o hanya "melihat" pembatalan yang sudah terjadi.

| Kolom | Tipe | Deskripsi |
|---|---|---|
| `StockCode` | str | SKU |
| `Date` | datetime64 | Hari penjualan asli |
| `CancelDate` | datetime64 | Hari pembatalan |
| `units` | int64 | Unit yang dibatalkan |
| `revenue` | float64 | Revenue yang dibatalkan (GBP) |

## 4. Metadata SKU (`data/processed/sku_meta.parquet`)

Dihitung **hanya dari data yang diketahui pada origin validasi pertama (2011-07-21)**, pada hari toko buka (v2; v1: 2011-09-15).

| Kolom | Deskripsi |
|---|---|
| `description` | Deskripsi yang paling sering muncul |
| `demand_class` | Klasifikasi Syntetos–Boylan–Croston (2005): smooth / erratic / intermittent / lumpy |
| `adi` | Average inter-demand interval (hari) |
| `cv2` | Kuadrat koefisien variasi ukuran demand non-nol |
| `mean_daily_sales` | Rata-rata unit per hari buka |
| `zero_share` | Proporsi hari buka tanpa penjualan |
| `median_price` | Median harga harian |
| `volume_tier` | Tersil `mean_daily_sales`: low / medium / high |

## 5. Fitur model (dibangun on-the-fly, `src/features/build.py`)

Semua fitur demand/harga dihitung dari data **≤ origin** dalam versi point-in-time (pembatalan yang terjadi setelah origin belum diterapkan); fitur kalender menjelaskan tanggal target (diketahui di muka). Grup fitur untuk ablasi: `FEATURE_GROUPS` (`lags`, `same_weekday`, `price`, `calendar`, `seasonal_calendar`).

| Grup | Fitur |
|---|---|
| Lag | `lag_1` … `lag_14` (nilai pada origin, origin−1, …) |
| Rolling | `mean_7/14/28/56/112`, `std_28`, `max_28`, `zero_share_28`, `nonzero_mean_56`, `trend_28_112` |
| Hari-sama | `sw_1..sw_4` (4 hari terakhir dengan weekday sama dengan target), `sw_mean` |
| Recency | `days_since_sale`, `age` |
| Harga | `price_28`, `price_ratio_112` |
| Kalender target | `dow`, `dom`, `month`, `weekofyear`, `is_holiday` (bank holiday UK), `is_closed` (kalender operasional yang dipelajari ≤ origin; v1: `is_saturday`), `days_to_xmas` |
| Horizon | `h` (1–28) |

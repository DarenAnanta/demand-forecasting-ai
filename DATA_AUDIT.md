# DATA AUDIT — UCI Online Retail

Dihasilkan dari `scripts/prepare_data.py` dan `scripts/run_eda.py` (angka di `data/processed/data_report.json` dan `reports/eda_stats.json`).

## 1. Ukuran & cakupan

| Item | Nilai |
|---|---|
| Baris mentah | 541.909 |
| Ukuran file | 23,7 MB (xlsx) |
| Periode | 2010-12-01 08:26 → 2011-12-09 12:50 |
| Faktur unik | 25.900 |
| StockCode unik | 4.070 (3.786 merchandise setelah pembersihan) |
| Pelanggan unik | 4.372 |
| Negara | 38 (UK 91,4% baris; 84,7% revenue bersih) |

## 2. Masalah kualitas yang ditemukan

| Masalah | Jumlah | Penanganan |
|---|---|---|
| Baris duplikat persis | 5.268 | Dihapus |
| Kode non-merchandise (POST, DOT, M, C2, D, S, BANK CHARGES, AMAZONFEE, CRUK, gift_*, DCGS*, B, PADS) | 2.989 | Dihapus (bukan permintaan produk) |
| Hari terakhir parsial (9 Des 2011, s.d. 12:50) | 1.617 | Dihapus; data dipakai s.d. 2011-12-08 |
| Baris pembatalan (`C…`) | 8.662 (setelah langkah sebelumnya) | Dipisah; dipakai untuk mencocokkan pesanan yang dibatalkan |
| Quantity ≤ 0 non-pembatalan / harga ≤ 0 / faktur `A` | 2.480 | Dihapus (penyesuaian stok, sampel gratis, bad debt) |
| Pesanan yang dibatalkan persis (CustomerID, StockCode, Quantity sama) | 2.817 | Dihapus — termasuk dua pesanan ekstrem 80.995 dan 74.215 unit |
| `CustomerID` kosong | 135.080 (24,9%) | Dibiarkan; tidak dipakai untuk demand harian. Pembatalan tanpa CustomerID tidak dapat dicocokkan |
| `Description` kosong | 1.454 | Tidak memengaruhi demand; deskripsi SKU diambil dari modus |
| **Baris bersih** | **518.076** | |

## 3. Karakteristik deret waktu

- **Hari tutup**: 69 hari tanpa transaksi = semua Sabtu + 23 Des 2010 – 3 Jan 2011 + semua bank holiday UK (22/25/29 Apr, 2/30 Mei, 29 Agu 2011). Bank holiday dimasukkan sebagai fitur kalender.
- **Zero sales**: 58,0% SKU-hari pada panel pemodelan bernilai nol (48,4% jika hanya hari buka).
- **Intermittent/lumpy**: menurut Syntetos–Boylan, dari 1.075 SKU terpilih: **934 lumpy, 135 erratic, 6 intermittent, 0 smooth**. Median ADI 2,19 hari, median CV² 2,04 — ukuran pesanan sangat bervariasi (pembeli grosir).
- **Ekor berat**: skewness demand harian positif = 19,5; kuantil 99% = 224 unit vs median 8.
- **Tren**: volume naik tajam Sep–Nov 2011 (musim pra-Natal); Nov 2011 = 739.661 unit vs Feb 2011 = 281.623.

## 4. Seleksi SKU untuk pemodelan (tanpa look-ahead)

Kriteria dihitung **hanya dengan data ≤ 2011-09-15** (origin backtest pertama):
1. Penjualan pertama sebelum 2011-03-01 (riwayat cukup panjang),
2. ≥ 60 hari dengan penjualan,
3. Masih terjual setelah 2011-08-15.

Hasil: **1.075 SKU** yang mencakup **67,8% unit** dan **68,1% revenue**. SKU baru (diluncurkan setelah Maret 2011) dan SKU yang jarang terjual dikecualikan — ini keterbatasan yang dicatat (cold-start tidak dievaluasi).

## 5. Implikasi untuk pemodelan

| Temuan | Implikasi |
|---|---|
| Hanya ±12 bulan data | Musiman tahunan tidak dapat dipelajari dari lebih dari satu siklus; jendela uji (Nov–Des) adalah puncak musim |
| Penutupan Sabtu & libur | Fitur `dow`, `is_saturday`, `is_holiday` wajib; seasonal naive mingguan menangkap pola ini |
| Demand lumpy & ekor berat | Metrik berbasis skala (RMSSE, WAPE) lebih tepat daripada MAPE; objektif Tweedie untuk boosting |
| Harga berkorelasi negatif dengan quantity per baris (Spearman −0,41) | Didominasi harga bertingkat (bulk), bukan elastisitas promosi — fitur harga ditafsirkan hati-hati |
| Tidak ada data stok | Demand = penjualan bersih (tidak bisa mendeteksi censoring akibat stockout) |

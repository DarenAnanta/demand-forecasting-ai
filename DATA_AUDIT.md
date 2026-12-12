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
| Pesanan yang dibatalkan persis (CustomerID, StockCode, Quantity sama) | 2.817 | Dihapus **point-in-time** (v2): penjualan hanya dihapus dari origin yang sudah melewati tanggal pembatalannya. Termasuk pesanan ekstrem 74.215 unit (2011-01-18, dibatalkan 16 menit kemudian). *Koreksi v1:* pesanan 80.995 unit terjadi 2011-12-09 dan sudah tersaring oleh batas tanggal akhir, bukan oleh pencocokan pembatalan |
| `CustomerID` kosong | 135.080 (24,9%) | Dibiarkan; tidak dipakai untuk demand harian. Pembatalan tanpa CustomerID tidak dapat dicocokkan |
| `Description` kosong | 1.454 | Tidak memengaruhi demand; deskripsi SKU diambil dari modus |
| **Baris bersih** | **518.076** | |

## 3. Karakteristik deret waktu

- **Hari tutup**: 69 hari tanpa transaksi = semua Sabtu + 23 Des 2010 – 3 Jan 2011 + semua bank holiday UK (22/25/29 Apr, 2/30 Mei, 29 Agu 2011). v2: aturan ini **dipelajari otomatis** dari riwayat ≤ origin (`OperatingCalendar`): Sabtu tutup, bank holiday tutup, tutup akhir tahun 24 Des – 2 Jan. Satu-satunya ketidakcocokan pada seluruh riwayat adalah Minggu Paskah 2011-04-24 (tutup, bukan bank holiday); pada 5 window evaluasi tidak ada ketidakcocokan.
- **Zero sales**: 58,0% SKU-hari pada panel pemodelan bernilai nol (48,4% jika hanya hari buka).
- **Intermittent/lumpy**: menurut Syntetos–Boylan, dari 1.092 SKU terpilih (v2, as-of 2011-07-21): **950 lumpy, 136 erratic, 6 intermittent, 0 smooth**. Median ADI 2,19 hari, median CV² 2,04 — ukuran pesanan sangat bervariasi (pembeli grosir).
- **Ekor berat**: skewness demand harian positif = 19,5; kuantil 99% = 224 unit vs median 8.
- **Tren**: volume naik tajam Sep–Nov 2011 (musim pra-Natal); Nov 2011 = 739.661 unit vs Feb 2011 = 281.623.

## 4. Seleksi SKU untuk pemodelan (tanpa look-ahead) — v2

Kriteria dihitung **hanya dengan data yang diketahui pada origin validasi pertama (2011-07-21)**, termasuk status pembatalan saat itu (`asof_long`), dan bersifat relatif terhadap cutoff:
1. penjualan pertama ≥ 140 hari sebelum cutoff,
2. ≥ 50 hari dengan penjualan s.d. cutoff,
3. penjualan terakhir ≤ 30 hari sebelum cutoff.

Hasil: **1.092 SKU** yang mencakup **66,5% unit** dan **67,6% revenue** (kelas demand dan tier volume juga dihitung as-of cutoff). SKU baru dan SKU yang jarang terjual dikecualikan — cold-start tidak dievaluasi (keterbatasan).

*(v1 memakai cutoff 2011-09-15 dengan kriteria tanggal absolut → 1.075 SKU; diganti karena origin validasi baru dimulai 2011-07-21.)*

## 5. Implikasi untuk pemodelan

| Temuan | Implikasi |
|---|---|
| Hanya ±12 bulan data | Musiman tahunan tidak dapat dipelajari dari lebih dari satu siklus; window test (15 Sep – 8 Des 2011) mencakup kenaikan pra-Natal |
| Penutupan Sabtu & libur | Kalender operasional dipelajari dari data; **semua** model memberi forecast 0 pada hari tutup dan baseline/AutoARIMA diestimasi dari hari buka (D-021). Model ML memakai fitur `is_closed`, `dow`, `is_holiday` |
| Demand lumpy & ekor berat | Metrik berbasis skala (RMSSE, WAPE) lebih tepat daripada MAPE; objektif Tweedie untuk boosting |
| Harga berkorelasi negatif dengan quantity per baris (Spearman −0,41) | Didominasi harga bertingkat (bulk), bukan elastisitas promosi — fitur harga ditafsirkan hati-hati |
| Tidak ada data stok | Demand = penjualan bersih (tidak bisa mendeteksi censoring akibat stockout) |

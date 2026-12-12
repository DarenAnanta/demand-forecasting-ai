# Penilaian Kesesuaian Dataset

Tanggal: 2026-12-12 · Status keputusan: **UCI Online Retail tetap dataset utama** (DECISION_LOG D-029)

## 1. Dataset utama: UCI Online Retail (id 352)

Sumber: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33 — lisensi CC BY 4.0. Berkas diunduh langsung dari UCI dan diverifikasi dengan SHA-256 (`configs/default.yaml`).

| Kriteria untuk demand forecasting + inventory | Penilaian | Bukti |
|---|---|---|
| Granularitas waktu harian per SKU | **Terpenuhi** | Timestamp per baris faktur; panel 373 hari × 3.786 SKU merchandise |
| Jumlah deret yang cukup untuk model global ML | **Terpenuhi** | 1.092 SKU terpilih (66,5% unit, 67,6% revenue) |
| Panjang riwayat | **Terbatas** | 373 hari: musiman mingguan teramati ±53 kali, musiman tahunan hanya 1 siklus → tidak dapat dipelajari |
| Harga | **Sebagian** | Harga per baris tersedia → fitur harga; variasi harga terutama harga bertingkat (bulk), bukan promosi |
| Promosi, stok, lead time, biaya | **Tidak tersedia** | Semua parameter inventory adalah asumsi yang dapat dikonfigurasi (`configs/inventory.yaml`) |
| Demand vs penjualan | **Aproksimasi** | Tidak ada data stockout → penjualan bersih dipakai sebagai proxy demand (censoring tidak dapat dikoreksi) |
| Hierarki | **Terbatas** | Tidak ada toko/kategori → WRMSSE diadaptasi ke 3 level (total, kelas demand, SKU) |
| Kualitas data | **Perlu pembersihan berat, dapat ditangani** | Duplikat, kode non-produk, pembatalan (dicocokkan point-in-time), hari terakhir parsial (DATA_AUDIT.md) |
| Karakter demand | **Menantang dan relevan** | 950 lumpy, 136 erratic, 6 intermittent, 0 smooth; 58% SKU-hari bernilai nol |
| Kalender operasional | **Teramati** | Tutup Sabtu, libur bank UK, tutup akhir tahun — dipelajari otomatis dari data |

**Kesimpulan.** Dataset layak untuk pertanyaan penelitian proyek ini — perbandingan metode forecasting pada demand SKU harian yang lumpy dan dampaknya pada kebijakan persediaan yang **disimulasikan** — dengan keterbatasan yang dinyatakan eksplisit: satu peritel, satu tahun, tanpa data stok/biaya/promosi. Klaim tentang biaya operasional nyata **tidak** dapat dibuat; hasil inventory adalah perbandingan relatif di bawah asumsi yang diuji sensitivitasnya.

## 2. Dataset tambahan: M5 Forecasting (Walmart) — [BLOCKED]

M5 (Makridakis, Spiliotis & Assimakopoulos, 2022) akan memperkuat generalisasi (≈ 5,4 tahun, 30.490 deret, hierarki 12 level, harga dan event). Status:

- Akses melalui Kaggle MCP gagal (`Unauthenticated`, ISSUE-001/ISSUE-008).
- Mengunduh data kompetisi memerlukan akun Kaggle pengguna dan persetujuan aturan kompetisi — **tindakan akun eksternal yang memerlukan persetujuan pengguna**.
- Sesuai instruksi, dataset utama **tidak** diganti. Bila akses disetujui, M5 dapat dijalankan sebagai eksperimen tambahan dengan pipeline yang sama (loader baru di `src/data/`, protokol origin yang sama), dan hasilnya dilaporkan terpisah.

## 3. Konsekuensi untuk klaim penelitian

1. Hasil berlaku untuk satu peritel online grosir/eceran di UK pada 2011; generalisasi ke ritel lain harus diuji (M5 adalah kandidat).
2. Window test (15 Sep – 8 Des 2011) mencakup kenaikan pra-Natal; peringkat model bisa berbeda pada periode lain.
3. Simulasi inventory memakai demand historis sebagai demand yang "benar" dan biaya asumsi; angka biaya absolut tidak bermakna di luar perbandingan relatif.

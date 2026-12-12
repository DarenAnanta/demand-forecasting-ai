# EDA FINDINGS

> Diperbarui untuk run v2 (2026-12-13): statistik SKU terpilih dihitung ulang dengan `scripts/run_eda.py` pada panel point-in-time dan seleksi 1.092 SKU. Statistik tingkat transaksi tidak berubah.

Script: `scripts/run_eda.py` · Notebook: `notebooks/01_eda.ipynb` · Angka: `reports/eda_stats.json` · Figur: `reports/figures/01–09`.

## 1. Tren penjualan harian — `01_daily_trend.png`
Volume harian stabil di kisaran 10–17 ribu unit per hari buka pada Jan–Agu 2011, lalu naik tajam mulai September hingga ±28 ribu unit (rata-rata 28 hari) pada akhir November. Revenue bulanan November 2011 (£1,44 juta) hampir 3× Februari (£0,50 juta).
**Interpretasi:** ada komponen tren/musiman pra-Natal yang kuat. Karena data hanya mencakup satu Desember parsial (2010), model tidak bisa belajar musiman tahunan secara andal. Jendela uji (11 Nov – 8 Des 2011) adalah periode puncak, yang membuat evaluasi menantang dan bias bagi metode yang hanya memakai level historis (moving average, naive).

## 2. Pola mingguan dan bulanan — `02_weekly_monthly.png`
Rata-rata unit per hari buka: Kamis tertinggi (22.432), Jumat 15.975, Minggu terendah (9.170); Sabtu selalu tutup. Koefisien variasi antar-hari = 0,26.
**Interpretasi:** musiman mingguan jelas dan deterministik (Sabtu = 0). Fitur hari dalam minggu dan baseline seasonal naive 7 hari diperlukan.

## 3. Dekomposisi musiman — `03_stl_decomposition.png`
STL (periode 7) pada total harian: kekuatan musiman mingguan F_s = 0,69, kekuatan tren F_t = 0,53.
**Interpretasi:** pola mingguan adalah sinyal terkuat di level agregat, diikuti tren naik di Q4. Residual besar di sekitar libur Natal 2010.

## 4. Distribusi penjualan — `04_distributions.png`
Kuantitas per baris order: median 4, P90 24, P99 100, P99.9 432. Demand harian SKU (jika > 0): median 7, P99 220, skewness 19,9. 58,5% SKU-hari bernilai nol (49,1% pada hari buka).
**Interpretasi:** distribusi sangat miring ke kanan dan banyak nol. Loss kuadrat murni akan didominasi pesanan grosir besar, sehingga dipakai objektif Tweedie untuk XGBoost/LightGBM serta metrik yang diskalakan (RMSSE, WAPE).

## 5. Produk terlaris — `05_top_products.png`
Berdasarkan unit: POPCORN HOLDER (22197), WORLD WAR 2 GLIDERS (84077), JUMBO BAG RED RETROSPOT (85099B). Berdasarkan revenue: REGENCY CAKESTAND 3 TIER (22423), WHITE HANGING HEART T-LIGHT HOLDER (85123A), PARTY BUNTING (47566). 80% revenue berasal dari 835 dari 3.786 SKU (22%).
**Interpretasi:** konsentrasi gaya Pareto. Pemilihan 1.092 SKU (v2) mencakup 67,6% revenue. Bobot WRMSSE berbasis revenue membuat SKU bernilai tinggi lebih berpengaruh pada skor.

## 6. Perbedaan antar-wilayah (analog "store" pada M5) — `06_country.png`
UK menyumbang 84,7% revenue bersih. Nilai faktur rata-rata jauh lebih tinggi untuk Belanda (£3.048), Australia (£2.587), dan Jepang (£1.964) dibanding UK (£467).
**Interpretasi:** pelanggan luar negeri cenderung grosir besar dan jarang, menambah lumpiness. Dataset tidak punya hierarki toko/kategori seperti M5, jadi analisis per karakteristik produk (kelas demand, tier volume) menggantikan analisis per store.

## 7. Hubungan harga dan penjualan — `07_price_demand.png`
Slope log-log harga terhadap unit per SKU: median −1,96, negatif pada 98,4% dari 1.065 SKU yang harganya bervariasi. Korelasi Spearman harga–kuantitas per baris = −0,41.
**Interpretasi:** penurunan harga bersamaan dengan volume tinggi mencerminkan **harga bertingkat (diskon kuantitas)**: harga rata-rata turun karena pembelian besar, bukan sebaliknya. Ini bukan bukti elastisitas harga kausal. Fitur harga di model dihitung dari periode sebelum origin (`price_28`, `price_ratio_112`).

## 8. Heatmap permintaan — `08_demand_heatmap.png`
Baris Sabtu selalu kosong; intensitas meningkat dari minggu ke minggu mulai September, dengan pekan-pekan November paling gelap.
**Interpretasi:** menegaskan kombinasi pola mingguan dan tren Q4.

## 9. Kalender dan hari libur
Seluruh 9 bank holiday UK dalam data memiliki penjualan nol (toko tutup), demikian juga 24–31 Des 2010. Hari setelah libur rata-rata 11.707 unit vs 17.514 pada hari buka biasa.
**Interpretasi:** penutupan libur diketahui di muka, sehingga `is_holiday` aman dipakai sebagai fitur. Tidak ada bank holiday di jendela uji.

## 10. Intermittent demand — `09_intermittency.png`
950 dari 1.092 SKU lumpy, 136 erratic, 6 intermittent, 0 smooth (ADI median 2,15; CV² median 1,92).
**Interpretasi:** hampir semua SKU memiliki ukuran pesanan sangat bervariasi. Metode untuk demand halus (ARIMA dengan asumsi Gaussian) diperkirakan kesulitan. Karena kelas *intermittent* hanya berisi 6 SKU, analisis RQ2 berfokus pada **lumpy vs erratic** dan **tier volume**.

# Literature Review

> Semua referensi ada di `bibliography.bib` dan DOI-nya sudah diverifikasi via Crossref/DataCite (12 Des 2026). Ringkasan di bawah adalah parafrase; angka spesifik dari paper hanya dikutip bila tercantum di abstrak atau tabel utama yang diperiksa.

## 1. Retail demand forecasting

**Fildes, Ma & Kolassa (2022)** meninjau riset dan praktik peramalan ritel. Mereka menekankan bahwa peramalan ritel bersifat hierarkis (SKU × lokasi × waktu), dipengaruhi promosi dan kalender, dan banyak SKU memiliki demand intermittent. Mereka juga menegaskan bahwa evaluasi harus mempertimbangkan dampak keputusan, bukan hanya akurasi statistik.

**Petropoulos et al. (2022)** — ensiklopedia "Forecasting: theory and practice" — menjadi rujukan umum untuk metode benchmark, evaluasi, dan peramalan untuk persediaan.

## 2. Kompetisi M dan perbandingan statistik vs ML

**Makridakis, Spiliotis & Assimakopoulos (2018)** menunjukkan bahwa pada data M3 bulanan, banyak metode ML saat itu tidak mengungguli metode statistik sederhana, dan mereka mendorong evaluasi yang lebih adil (benchmark, out-of-sample, biaya komputasi).

**Makridakis et al. (2022a, 2022b)** — kompetisi M5 (42.840 deret penjualan harian Walmart, horizon 28 hari) — menjadi kerangka utama proyek ini. Temuan pokok M5 Accuracy: metode ML, khususnya model global LightGBM yang dilatih lintas banyak deret, mendominasi papan atas dan mengungguli benchmark statistik. Kombinasi model dan pemakaian variabel eksogen (kalender, harga) juga membantu. M5 memperkenalkan **WRMSSE** (RMSSE berbobot dolar di 12 level hierarki), yang diadaptasi di proyek ini.

**Spiliotis et al. (2022)** membandingkan metode statistik dan ML untuk peramalan demand harian SKU (data ritel Yunani). Hasilnya: ML (khususnya model boosting global) dapat lebih akurat, tetapi keunggulannya bergantung pada karakteristik deret dan metrik yang dipakai.

**Januschowski et al. (2022)** menjelaskan mengapa model berbasis pohon (gradient boosting) sukses di kompetisi peramalan: robust, menerima fitur heterogen, dan efektif sebagai model global. Mereka juga mencatat bahwa keunggulan ini tidak berlaku universal.

## 3. Model deep learning

**Hochreiter & Schmidhuber (1997)** memperkenalkan LSTM. **Hewamalage, Bergmeir & Bandara (2021)** mengevaluasi RNN untuk peramalan dan menyimpulkan bahwa RNN global kompetitif bila dataset cukup besar dan homogen, tetapi butuh preprocessing yang tepat (normalisasi per deret, deseasonalisasi) serta tuning yang mahal. **Salinas et al. (2020)** — DeepAR — memperkenalkan RNN autoregresif probabilistik global dengan penskalaan per deret, yang menginspirasi penskalaan `1 + mean(window)` pada LSTM di proyek ini.

## 4. Model statistik dan ML klasik

- **AutoARIMA** (Hyndman & Khandakar, 2008): pemilihan orde ARIMA otomatis berbasis AICc, benchmark statistik standar.
- **Random Forest** (Breiman, 2001), **XGBoost** (Chen & Guestrin, 2016), **LightGBM** (Ke et al., 2017): ensemble pohon. LightGBM memakai histogram dan leaf-wise growth, sehingga cepat untuk data besar.
- **Benchmark** naive, seasonal naive, moving average: Hyndman & Athanasopoulos (2021).

## 5. Intermittent demand

**Croston (1972)** memisahkan ukuran demand dan interval antar-demand. **Syntetos, Boylan & Croston (2005)** mengklasifikasikan pola demand berdasarkan ADI (batas 1,32) dan CV² (batas 0,49) menjadi smooth, erratic, intermittent, dan lumpy. Klasifikasi ini dipakai untuk RQ2. **Kolassa (2016)** menunjukkan bahwa untuk data hitung ritel, ukuran akurasi titik bisa menyesatkan dan evaluasi distribusi prediktif lebih informatif; ini menjadi keterbatasan proyek (hanya forecast titik + σ empiris).

## 6. Evaluasi forecast

**Hyndman & Koehler (2006)** mengkritik MAPE (tak terdefinisi pada nol, asimetris) dan mengusulkan error berskala (MASE), yang menjadi dasar RMSSE M5. **Tashman (2000)** meninjau evaluasi out-of-sample dan merekomendasikan rolling-origin. **Bergmeir & Benítez (2012)** membahas validasi silang untuk deret waktu. Proyek ini memakai origin bergulir kronologis tanpa pengacakan.

## 7. Hubungan forecast dan inventory

**Goltsos et al. (2022)** — "Inventory–forecasting: Mind the gap" — menunjukkan bahwa riset peramalan dan riset persediaan sering berjalan terpisah: akurasi forecast dievaluasi tanpa mengukur dampaknya pada biaya/layanan persediaan, dan sebaliknya model persediaan sering mengasumsikan distribusi demand yang diketahui. Mereka mendorong evaluasi terintegrasi. **Silver, Pyke & Thomas (2017)** menjadi rujukan formula kebijakan (R, S), safety stock, reorder point, dan EOQ.

## 8. Dataset Online Retail

**Chen, Sain & Guo (2012)** memperkenalkan dataset ini untuk segmentasi pelanggan RFM; dataset dipublikasikan di UCI (Chen, 2015). Literatur yang dirujuk di sini tidak memuat benchmark peramalan SKU harian standar untuk dataset ini, sehingga hasil proyek tidak dibandingkan langsung dengan angka publikasi lain.

## Sintesis

1. Model boosting global dengan fitur lag/kalender adalah praktik terbaik saat ini untuk peramalan ritel harian berskala besar (M5), tetapi keunggulannya bergantung pada data dan metrik.
2. Data ritel B2B/grosir dengan demand lumpy dan riwayat pendek (±1 tahun) kurang terwakili dibanding data supermarket seperti M5.
3. Keterkaitan antara peringkat akurasi dan kinerja persediaan jarang diuji secara empiris pada model ML modern.

# Penjelasan Makalah (Bahasa Indonesia)

Dokumen ini menjelaskan isi `research/paper_draft.md` (bahasa Inggris) dengan bahasa yang lebih santai, untuk
presentasi, sidang, atau wawancara portofolio. Semua angka sama dengan makalah dan berasal dari
`experiments/results/`. Bila ada perbedaan, yang berlaku adalah berkas hasil tersebut.

## 1. Apa yang diteliti?

Sebuah toko online grosir di Inggris (dataset UCI Online Retail) menjual ±1.000 produk (SKU) setiap hari.
Penelitian ini menjawab dua pertanyaan besar:

1. Model peramalan mana yang paling akurat: model sederhana, statistik (AutoARIMA), machine learning
   (Random Forest, XGBoost, LightGBM), atau deep learning (LSTM)?
2. Apakah forecast yang lebih akurat benar-benar membuat keputusan stok lebih murah?

Pertanyaan ini dirinci menjadi empat RQ:

- **RQ1:** perbandingan keluarga model;
- **RQ2:** model terbaik per jenis produk;
- **RQ3:** pengaruh horizon 7/14/28 hari;
- **RQ4:** dampaknya ke persediaan.

## 2. Mengapa penting dan apa celahnya?

- Kompetisi M5 (data Walmart) menunjukkan model ML global unggul, tetapi datanya berasal dari supermarket
  dengan riwayat 5 tahun. Data grosir dengan riwayat ±1 tahun dan pesanan besar yang tidak teratur jarang
  diteliti (**G1**).
- Banyak penelitian berhenti pada akurasi, tanpa menguji dampaknya ke biaya stok (**G2**).
- Banyak klaim "ML lebih baik" bertumpu pada satu split dan tanpa uji statistik yang tepat. Sering pula
  perbandingannya tidak adil: misalnya hanya model ML yang tahu kalender libur, atau ada kebocoran data
  (**G3**).

Penelitian ini **tidak** membuat algoritma baru. Kontribusinya adalah perbandingan yang adil, bebas leakage,
dan dapat direproduksi, lengkap dengan uji statistik, ablasi, dan simulasi persediaan.

## 3. Data dan cara membersihkannya

- Data mentah berisi 541.909 baris invoice (Des 2010–Des 2011). Setelah pembersihan tersisa 518.076 baris
  penjualan.
- Dari situ dipilih **1.092 SKU**. Seleksi hanya memakai data sampai 21 Juli 2011, supaya pemilihan tidak
  "mengintip" masa depan.
- Permintaannya sangat **lumpy** (950 dari 1.092 SKU): pada hari buka, 49% hari-SKU bernilai nol, lalu
  sesekali melonjak karena pesanan grosir.
- **Point-in-time.** Kalau sebuah pesanan dibatalkan pada tanggal X, pada origin sebelum X pesanan itu
  tetap dianggap penjualan, karena saat itu pembatalan belum diketahui. Versi pertama proyek (v1) melanggar
  hal ini, dan sudah diperbaiki.
- **Kalender operasional.** Toko tutup pada hari Sabtu, libur bank, dan 24 Des–2 Jan. Aturan ini dipelajari
  dari data, dan **semua** model meramalkan 0 pada hari tutup, bukan hanya model ML.

## 4. Desain eksperimen (singkat)

- **5 titik waktu (origin):**
  - 2 origin validasi (Juli dan Agustus 2011), hanya untuk tuning;
  - 3 origin **test** (15 Sep, 13 Okt, 10 Nov 2011), untuk semua hasil utama.
- Setelah tiap origin, model meramalkan **28 hari** ke depan. Model dilatih ulang di setiap origin dengan data
  sampai origin itu saja.
- **Tuning** dilakukan dengan random search kecil pada validasi. Data test tidak pernah dipakai untuk memilih
  apa pun.
- **Metrik utama** adalah WRMSSE (versi adaptasi 3 level), yaitu error terskala yang diberi bobot omzet.
  Angkanya tidak bisa dibandingkan dengan skor M5 resmi.
- **Uji statistik:**
  - Diebold–Mariano: apakah dua model benar-benar berbeda akurasinya;
  - bootstrap: selang kepercayaan;
  - Wilcoxon: perbandingan per SKU;
  - Friedman.
- **Aturan memilih model** ditulis sebelum hasil test dilihat:
  1. mulai dari WRMSSE terendah;
  2. model dianggap "lebih buruk" hanya kalau CI bootstrap dan uji DM sama-sama signifikan;
  3. dari kelompok yang tersisa, pilih model dengan peringkat terbaik di beberapa metrik.

## 5. Hasil utama dan cara membacanya

### Akurasi (RQ1)

| Model | WRMSSE (lebih kecil = lebih baik) |
|---|---|
| LSTM | 0,633 |
| Random Forest | 0,656 |
| LightGBM | 0,689 |
| XGBoost | 0,701 |
| AutoARIMA | 0,719 |
| Moving Average | 0,728 |
| Seasonal Naive | 0,862 |
| Naive | 0,939 |

Cara membacanya:

- LSTM punya WRMSSE terendah, tetapi **keempat model ML/DL tidak berbeda signifikan** satu sama lain.
- LSTM signifikan lebih baik daripada AutoARIMA dan Moving Average, tetapi hanya untuk error **agregat
  berbobot omzet**.
- **Per SKU, hasilnya terbalik.** LSTM sedikit lebih buruk (signifikan, efek kecil) daripada XGBoost, Moving
  Average, LightGBM, dan AutoARIMA. Keunggulan LSTM datang dari ketepatan pada total dan produk beromzet besar,
  bukan pada SKU biasa.
- Berdasarkan aturan yang ditetapkan di awal, model yang **direkomendasikan adalah XGBoost**. Ia termasuk
  kelompok teratas, punya peringkat terbaik di RMSSE/WAPE/MAE/bias, dan trainingnya ±12× lebih cepat daripada
  LSTM.
- Naive tidak bisa dinyatakan "lebih buruk" karena uji DM-nya tidak signifikan. Ini menunjukkan bahwa
  3 window test memberi daya uji yang terbatas.

### Jenis produk (RQ2)

Untuk SKU intermittent dan bervolume rendah, **Moving Average sederhana sama baik atau lebih baik** daripada
semua model ML/DL. Pada SKU bervolume tinggi, semua model non-naive hampir setara.

### Horizon (RQ3)

Error tidak selalu naik seiring horizon. Error terendah ada pada hari ke-8–14 dan tertinggi pada hari ke-15–28,
karena pengaruh siklus mingguan dan lonjakan menjelang Natal. Peringkat model relatif stabil.

### Ablasi

Menghapus informasi kalender (hari tutup) memperburuk semua model:

| Model | Kenaikan WRMSSE |
|---|---|
| Naive | +0,245 |
| Moving Average | +0,176 |
| AutoARIMA | +0,160 |
| LightGBM | +0,083 |

Efek ini lebih besar daripada selisih antar keluarga model. Artinya, perlakuan kalender yang tidak adil bisa
membuat ML terlihat jauh lebih unggul daripada kenyataannya. Fitur harga dan lag hari yang sama tidak membantu
LightGBM.

### Persediaan (RQ4, simulasi dengan biaya asumsi)

- Dengan target fill rate 95%, semua kebijakan berbasis model **lebih murah 4–17%** daripada baseline MA-28.
  Namun **tidak ada yang mencapai 95%**: fill rate aktualnya 0,85–0,91, sedangkan baseline 0,83. Penghematan
  ini terutama karena kebijakan tersebut menyimpan stok lebih banyak.
- Kalau dibandingkan pada fill rate yang sama (*matched fill*), selisihnya tinggal −1,2% sampai +3,3%. Model
  pohon (RF, LightGBM, XGBoost) dengan safety stock empiris sekitar 1% lebih murah, sedangkan LSTM dan Naive
  lebih mahal.
- **Akurasi hampir tidak menjelaskan biaya:** korelasi Spearman = 0,24 (8 model).
- **Mengapa target 95% meleset?** 54–65% unit yang hilang terjadi pada hari ketika permintaan **satu hari saja**
  melebihi seluruh stok target. Ini lonjakan grosir yang tidak bisa ditutup safety stock biasa. Tanpa hari-hari
  itu, fill rate menjadi 0,93–0,96.
- Biaya simulasi **bukan biaya nyata perusahaan**. Semua parameter biaya dan lead time adalah asumsi (lihat
  `configs/inventory.yaml`).

## 6. Kesimpulan untuk dibawa pulang

1. Pada data grosir yang lumpy dengan riwayat 1 tahun, **pilihan model penting tetapi efeknya kecil**, dan
   pemenangnya bergantung pada metrik (agregat vs per SKU).
2. **Informasi kalender dan protokol yang adil** lebih berpengaruh daripada pilihan algoritma.
3. **Akurasi yang lebih baik belum tentu membuat stok lebih murah.** Untuk kasus ini, hambatan utamanya adalah
   lonjakan pesanan besar, sehingga langkah berikutnya adalah forecast probabilistik dan safety stock yang
   memodelkan ukuran pesanan.

## 7. Keterbatasan (harus disebut jujur saat presentasi)

- Satu perusahaan, 373 hari, dan periode test hanya menjelang Natal 2011.
- Tiga window test membuat daya uji statistik terbatas.
- Demand diproksikan dengan penjualan; stockout di data asli tidak terlihat.
- WRMSSE adalah versi adaptasi.
- Tuning hanya dengan grid kecil. LSTM hanya dilatih 1–2 epoch pada 4 dari 5 origin.
- Biaya persediaan adalah asumsi.
- Replikasi pada M5 belum bisa dilakukan karena akses Kaggle tidak tersedia.

## 8. Pertanyaan yang mungkin muncul (dan jawabannya)

**"Kenapa tidak memilih LSTM, padahal WRMSSE-nya paling kecil?"**
Selisihnya dengan RF/LightGBM/XGBoost tidak signifikan. Per SKU, LSTM justru lebih buruk, dan biayanya
±12× lebih mahal. Aturan pemilihan sudah ditetapkan sebelum melihat hasil test, jadi kami tidak memilih model
berdasarkan hasil yang kebetulan bagus.

**"Kenapa WAPE sekitar 1?"**
Error dihitung per SKU per hari, dan setengah hari-SKU bernilai nol dengan lonjakan sesekali. Untuk data
seperti ini WAPE harian memang besar. Karena itu metrik utamanya adalah WRMSSE dan RMSSE yang terskala.

**"Apakah hasil inventory berarti perusahaan bisa hemat 10%?"**
Tidak. Itu hasil simulasi dengan biaya asumsi, dan sebagian besar "penghematan" berasal dari menyimpan stok
lebih banyak. Pada fill rate yang sama, selisihnya hanya sekitar ±3%.

**"Bagaimana memastikan tidak ada kebocoran data?"**
- Data dipotong di setiap origin dan direkonstruksi point-in-time (termasuk pembatalan).
- Seleksi SKU dan kalender dipelajari dari data sebelum origin.
- Statistik error untuk safety stock hanya dari window yang sudah selesai.
- Semua ini diuji dengan unit test di `tests/`.

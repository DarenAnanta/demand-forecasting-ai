# DEMO GUIDE: Demand Forecasting & Inventory Optimization AI

Panduan menjalankan dan mendemonstrasikan aplikasi di MacBook (Apple Silicon), dari persiapan sampai aplikasi
dimatikan. Semua angka contoh di bawah diambil dari output aplikasi yang dijalankan pada **2026-12-13** di atas
artefak eksperimen final `v2` (bukan data dummy).

> **Ringkas:** `make demo`, lalu buka **http://127.0.0.1:8501**. Untuk berhenti: `make demo-stop`.

---

## 1. Apa yang dijalankan

| Komponen | Teknologi | Fungsi | URL lokal |
|---|---|---|---|
| Backend | FastAPI (`app/backend`) | Memuat model terlatih dan hasil eksperimen v2, melayani forecast dan inventory | http://127.0.0.1:8000/docs |
| Frontend | Streamlit (`app/frontend`), 7 halaman | Dashboard yang hanya mengambil data lewat API | http://127.0.0.1:8501 |
| Database | SQLite (mode demo) atau PostgreSQL (mode Docker) | Riwayat run eksperimen (40 run v2) dan log setiap permintaan forecast/inventory | – |
| LSTM | Subproses PyTorch terpisah | Inference LSTM, dipisah agar OpenMP PyTorch tidak bentrok dengan XGBoost/LightGBM | – |

**Sumber data yang dipakai aplikasi (semuanya hanya dibaca):**

- `data/processed/`: panel harian 1.092 SKU × 373 hari (UCI Online Retail);
- `artifacts/models/v2/`: model terlatih, yaitu `backtest/` (dilatih pada origin test terakhir) dan
  `production/` (dilatih ulang pada seluruh data);
- `artifacts/results/v2/`: prediksi rolling-origin tersimpan untuk 8 model × 5 origin;
- `experiments/results/`: tabel evaluasi, uji statistik, dan simulasi inventory final.

### Keamanan data demo

`make demo` menulis hanya ke `artifacts/demo/`, yang berisi database demo terpisah `dfai_demo.db` dan log. Data
penelitian, hasil eksperimen, dan model tidak pernah ditulis. Ini sudah diverifikasi: checksum SHA-256 dari 92 berkas di
`data/processed`, `experiments/results`, `artifacts/results/v2*`, `artifacts/models/v2`, dan `configs` identik
sebelum dan sesudah seluruh pengujian. Semua port hanya dibuka di `127.0.0.1`, sehingga tidak bisa diakses dari
jaringan dan tidak ada deployment publik.

---

## 2. Persiapan (sekali saja)

Lingkungan di MacBook ini **sudah siap**: `.venv` (Python 3.12.13), data terproses, dan artefak `v2` sudah ada.
Cek dengan:

```bash
cd ~/Projects/demand-forecasting-ai
scripts/demo.sh check
```

Semua baris harus `OK`. Jika ada yang `FAIL`, jalankan perintah yang disebutkan di baris tersebut:

| FAIL pada | Perintah | Catatan |
|---|---|---|
| venv | `brew install libomp uv && make setup` | sekali saja |
| `data/processed/*` | `make data` | unduh UCI (checksum diverifikasi) lalu preprocessing |
| model/hasil v2 | `make experiment ablation evaluate inventory` | ±1–2 jam di M4; jalankan dengan `caffeinate -i` agar Mac tidak tidur |

> Jangan menjalankan ulang `make experiment/evaluate/inventory` hanya untuk demo. Hasil final sudah ada, dan menjalankan
> ulang akan menimpa `experiments/results/`.

---

## 3. Menjalankan aplikasi

### Opsi A (direkomendasikan): lokal dengan venv

Opsi ini paling ringan untuk MacBook Air: tanpa VM, start ±3 detik, dan memakai memori ±0,7–0,8 GB setelah semua halaman dipakai.

```bash
make demo          # = scripts/demo.sh start
```

Script ini memeriksa prasyarat, menjalankan API lalu menunggu sampai sehat, menjalankan dashboard, lalu mencetak URL:

```
  Dashboard : http://127.0.0.1:8501
  API docs  : http://127.0.0.1:8000/docs
  Logs      : artifacts/demo/api.log, artifacts/demo/dashboard.log
```

Status dan cara berhenti:

```bash
make demo-status   # proses yang berjalan + /health
make demo-stop     # hentikan API dan dashboard yang dijalankan oleh make demo
```

Jika port 8000/8501 sedang dipakai, script akan berhenti dan menampilkan proses pemakainya. Pilih port lain:

```bash
API_PORT=8100 UI_PORT=8601 make demo        # dashboard: http://127.0.0.1:8601
API_PORT=8100 UI_PORT=8601 make demo-stop   # gunakan port yang sama saat menghentikan
```

### Opsi B: Docker Compose (PostgreSQL, mirip produksi)

Gunakan opsi ini bila ingin menunjukkan stack 3 kontainer: PostgreSQL 16, API, dan dashboard. Prasyarat: colima dan
Docker sudah terpasang (keduanya gratis dan lokal).

```bash
colima start                    # VM Docker (beberapa puluh detik)
docker compose up -d --build    # build ±8 detik bila cache ada; ±3,5 menit dari nol
docker compose ps               # db & api harus "healthy"
# Dashboard http://127.0.0.1:8501 · API http://127.0.0.1:8000/docs
docker compose down             # hentikan (data PostgreSQL tetap di volume pgdata)
colima stop                     # matikan VM agar RAM kembali
```

Port dapat diganti dengan `API_PORT=8200 UI_PORT=8701 docker compose up -d`. Saat start, API menyalin 40 run v2 ke
PostgreSQL. Langkah ini idempoten, jadi restart menampilkan `0 new`. Password database default adalah `change-me`,
yang cukup untuk demo lokal. Untuk mengubahnya: `cp .env.example .env`, isi `POSTGRES_PASSWORD`, dan jangan commit
`.env`.

### Opsi C: manual (dua terminal)

```bash
make api          # terminal 1 → http://127.0.0.1:8000/docs
make dashboard    # terminal 2 → http://127.0.0.1:8501
```

Opsi ini memakai database default `artifacts/dfai.db`, bukan database demo.

### Tambahan: MLflow UI

```bash
make mlflow       # http://127.0.0.1:5001
```

Port 5000 di macOS dipakai AirPlay Receiver, jadi MLflow memakai 5001.

---

## 4. Penjelasan setiap halaman

Navigasi ada di sidebar kiri. Semua tabel dapat diurutkan dengan klik judul kolom, dan semua grafik menampilkan nilai
saat kursor diarahkan ke titik/batang.

### 4.1 Overview

**Fungsi:** ringkasan seluruh proyek dalam satu layar.

**Yang ditampilkan:**

| Bagian | Isi (nilai aktual) | Cara membaca |
|---|---|---|
| KPI | 1.092 SKU, 68% pendapatan, 373 hari, *Lowest test WRMSSE* = **LSTM**, *Recommended model* = **XGBoost** | LSTM paling akurat secara agregat, tetapi rekomendasi mengikuti aturan seleksi yang ditetapkan sebelum run final (lihat 4.4) |
| Grafik penjualan harian | Unit total per hari, rata-rata 28 hari, dan garis putus-putus 3 origin test | Lonjakan menjelang Natal dan hari tutup (Sabtu, libur bank, 24 Des–2 Jan) terlihat jelas |
| Kalender operasional | "closed on Sat, UK bank holidays, year-end shutdown 24 Dec–02 Jan" | Semua model memprediksi 0 pada hari tutup |
| Tabel akurasi | 8 model, rata-rata 3 window test | WRMSSE lebih kecil = lebih baik |
| Tabel inventory | 17 kebijakan (biaya **asumsi**) | Lihat 4.5 sebelum menafsirkan penghematan |
| Profil permintaan | 950 lumpy, 136 erratic, 6 intermittent, 0 smooth | Permintaan sangat tidak teratur, dan ini konteks penting untuk semua hasil |

**Input:** tidak ada.

### 4.2 Data Explorer

**Fungsi:** menjelajahi data historis per SKU.

**Input:**

1. **Search SKU or description**: misalnya `heart` atau `85123A`.
2. **Demand class**: smooth / erratic / intermittent / lumpy (klasifikasi Syntetos–Boylan).
3. **Volume tier**: high / medium / low (tertil rata-rata unit harian).
4. **Sort by**: rata-rata penjualan, proporsi hari nol, harga, atau SKU.
5. **SKU to inspect** dan slider **Date range**.

**Output:** unit dalam rentang, persentase hari dengan penjualan, rata-rata harian, harga median, grafik harian dan
rata-rata 7 hari, rata-rata per hari dalam minggu (Sabtu = 0 karena toko tutup), dan sebaran harga vs unit.

**Contoh:** SKU `84077` (World War 2 Gliders) memiliki 54.662 unit, penjualan pada 63% hari, rata-rata 146,55/hari, dan
harga median £0,29. Ada lonjakan ±4.800 unit dalam satu hari pada akhir Oktober, yaitu pembelian grosir.

**Catatan:** harga rendah pada hari bervolume tinggi mencerminkan harga grosir bertingkat, bukan promosi.

### 4.3 Demand Forecasting

**Fungsi:** menghasilkan forecast secara langsung dari model terlatih, lalu membandingkannya dengan nilai aktual.

**Input:**

| Input | Pilihan | Keterangan |
|---|---|---|
| Product | 1.092 SKU | Default: SKU dengan volume tertinggi (`84077`) |
| Model | 8 model | Default: **XGBoost** (model yang direkomendasikan) |
| Horizon | 7 / 14 / 21 / 28 hari | |
| Mode | `backtest` / `future` | Lihat di bawah |

- **backtest**: forecast window test terakhir dari origin **2011-11-10**, dengan model yang dilatih hanya dengan data
  sampai origin itu. Nilai aktual tersedia, sehingga MAE, RMSE, dan WAPE dihitung.
- **future**: forecast 28 hari setelah hari terakhir data (origin 2011-12-08, yaitu 2011-12-09 s.d. 2012-01-05) dengan
  model yang dilatih ulang pada seluruh data. Tidak ada nilai aktual karena datanya memang belum ada. Forecast bernilai
  0 pada Sabtu dan selama libur akhir tahun.

**Output:**

- grafik riwayat 84 hari, nilai aktual, dan forecast (garis titik-titik), dengan garis vertikal di origin;
- metrik: total forecast, total aktual, MAE, RMSE, WAPE;
- caption berisi ID permintaan yang disimpan di database;
- bagian **All models on this SKU**: prediksi tersimpan semua model pada origin mana pun (validasi atau test), plus
  tabel MAE per model untuk SKU itu.

**Contoh (terverifikasi):**

| SKU | Model | Mode | Forecast total | Aktual | MAE |
|---|---|---|---|---|---|
| 84077 | XGBoost | backtest 28 hari | 5.089 | 4.192 | 78,89 |
| 84077 | LightGBM | backtest 28 hari | 4.184 | 4.192 | 78,50 |
| 85123A | XGBoost | backtest 28 hari | 3.669 | 3.829 | 77,10 |

**Bukti forecast nyata:** untuk 3 SKU × 8 model, hasil API sama dengan prediksi backtest tersimpan dari eksperimen
(selisih maksimum 0,0005 unit, hanya pembulatan float32).

**Waktu respons:** < 0,5 detik untuk semua model, kecuali LSTM (±1 detik karena dijalankan di subproses).

### 4.4 Model Evaluation

**Fungsi:** hasil ilmiah utama, yaitu perbandingan 8 model pada 3 window test.

**Bagian-bagian halaman:**

1. **Kotak hijau.** Lowest WRMSSE = LSTM. *Not significantly worse* = XGBoost, LightGBM, LSTM, Random Forest, Naive.
   *Recommended* = **XGBoost**. Expander **Model-selection rule** berisi aturan yang ditetapkan sebelum run final:
   - model dinyatakan lebih buruk hanya jika CI bootstrap selisih tidak memuat 0 **dan** uji DM (Holm) signifikan;
   - di dalam kelompok teratas, model dipilih berdasarkan rata-rata peringkat RMSSE, WAPE, MAE, dan |bias|;
   - jika seri, dipilih model dengan waktu komputasi lebih kecil.
2. **Main comparison.** WRMSSE dan CI 95%, WRMSSE per origin, RMSSE, WAPE, MAE, RMSE, MAPE (hanya hari y > 0, dengan
   coverage), bias, dan waktu latih. Kolom `Sig. worse` = yes untuk AutoARIMA, Moving Average, dan Seasonal Naive.
3. **Grafik.** Dropdown **Metric** mengganti metrik. Grafik kanan menunjukkan metrik per origin; garis putus-putus
   memisahkan validasi dan test.
4. **Horizon analysis.** WRMSSE untuk H = 7/14/28. RF terbaik pada H = 7 (0,625), LSTM pada H = 14 dan 28.
5. **Accuracy by product characteristics.** RMSSE per kelas permintaan dan tier volume. Moving Average terbaik untuk
   SKU intermittent (0,947) dan volume rendah (0,901).
6. **Statistical tests.** Diebold–Mariano berpasangan, Friedman, dan Wilcoxon vs AutoARIMA (dengan arah dan
   rank-biserial).
7. **Residual analysis.** Bias, porsi error dari 1% lonjakan terbesar (80–88%), Ljung–Box, dan bias per hari.
8. **Ablation study.** Menghapus informasi kalender memperburuk semua model (ΔWRMSSE +0,083 sampai +0,245, signifikan).
   Menghapus harga atau lag hari yang sama tidak berpengaruh signifikan.
9. **Feature importance LightGBM** dan expander **Validation windows** (hanya untuk tuning).

**Cara membaca:** semua metrik error makin kecil makin baik. WAPE ≈ 1 wajar karena error dihitung pada level harian per
SKU yang mayoritas bernilai nol dengan lonjakan besar. WRMSSE adalah versi adaptasi 3 level dan **tidak dapat
dibandingkan** dengan skor resmi M5.

### 4.5 Inventory Optimization

**Fungsi:** mengubah forecast menjadi keputusan stok. Peringatan kuning di atas halaman wajib dibaca: dataset **tidak
punya** data stok, biaya, atau lead time, jadi semua parameter adalah **asumsi**.

**Expander "Simulation assumptions and rules":** tabel seluruh parameter dari `configs/inventory.yaml` beserta artinya,
ditambah aturan simulasi:

| Parameter | Nilai default (asumsi) |
|---|---|
| Lead time L / review period R | 3 hari / 7 hari |
| Target fill rate | 0,95 |
| Unit cost | 60% harga jual |
| Holding cost | 25% unit cost per tahun |
| Ordering cost | £15 per order per SKU |
| Stockout penalty | 50% harga per unit hilang (lost sales, tanpa backorder) |
| Stok awal | 7 hari × rata-rata permintaan terkini |
| Batas overstock | > 21 hari cover |

Kebijakan yang disimulasikan:

- (R, S) periodic review dengan lost sales;
- **S = forecast R + L hari + safety stock**, dengan safety stock *normal* (dari RMSE harian model) atau *empirical*
  (dari error kumulatif R + L hari model), keduanya hanya dari window yang selesai sebelum origin;
- **Baseline** tanpa model: S = rata-rata 28 hari × (R + L) + safety stock normal.

**Tab 1 – Single SKU.** Input: produk, model forecast, metode safety stock, mode, dan semua asumsi (dapat diedit).
Output:

| Metrik | Arti |
|---|---|
| Forecast demand (28d) | Total forecast 28 hari |
| Safety stock | Penyangga ketidakpastian selama R + L hari |
| Reorder point (L) | Referensi continuous review (μ·L + z·σ·√L). Kebijakan yang disimulasikan memesan sampai S, jadi ROP bisa lebih kecil dari safety stock |
| Order-up-to level | S, target posisi stok setelah memesan |
| Recommended order now | S − stok saat ini |
| EOQ | Referensi klasik saja |
| Stockout risk in lead time | Peluang stok habis sebelum pesanan datang |
| Days of cover | Berapa hari stok saat ini cukup |
| Overstock flag | YES jika cover > 21 hari |

Grafik **Projected stock (no new order)** = stok saat ini dikurangi forecast kumulatif. Nilai negatif berarti
kekurangan bila tidak memesan. Pada mode backtest ada juga **Simulation on actual demand**: baseline vs kebijakan
forecast dijalankan pada permintaan aktual window test terakhir, lengkap dengan biaya, fill rate, dan unit hilang.

Contoh (`84077`, XGBoost, empirical, backtest, default):

| Metrik | Nilai |
|---|---|
| Forecast | 5.089 |
| Safety stock | 4.609 |
| ROP | 1.869 |
| S | 6.067 |
| Stok saat ini | 2.060 |
| Order sekarang | 4.007 |
| Risiko stockout | 3% |
| Cover | 11,3 hari |

Safety stock empiris besar karena riwayat error SKU ini memuat lonjakan grosir ±4.800 unit.

Contoh mengubah asumsi:

| Ubah | Efek |
|---|---|
| Current inventory = 0 | Risiko stockout naik, order = S |
| Lead time 3 → 7 | S naik |
| Target fill rate 0,95 → 0,99 | Safety stock naik |

Perubahan input di tab ini **hanya** memengaruhi tampilan Single SKU, tidak mengubah hasil penelitian.

**Tab 2 – Portfolio risk.** Kebijakan untuk seluruh 1.092 SKU sekaligus (±5–6 detik pada pemanggilan pertama).
Ringkasan: jumlah SKU berisiko tinggi (> 50%), SKU overstock, dan nilai order yang direkomendasikan (pada harga pokok).
Tabel bisa diurutkan berdasarkan risiko, days of cover, nilai order, atau forecast.

**Tab 3 – Policy comparison.** Hasil simulasi final yang sudah dihitung sebelumnya (`scripts/run_inventory.py`), untuk
1.092 SKU × 3 window test dengan asumsi default:

- tabel 17 kebijakan berisi biaya, fill rate, hari stockout, unit hilang, dan persentase biaya vs baseline;
- grafik **Cost vs achieved fill rate** untuk target 0,80–0,99, dengan pilihan metode SS;
- **Total cost at matched achieved fill rate**, yaitu perbandingan yang adil;
- sensitivitas lead time, 27 skenario biaya, uji Wilcoxon, dan Spearman akurasi vs biaya.

**Cara membaca dengan jujur (penting saat ditanya):**

1. Pada target 95%, semua kebijakan model 4–17% lebih murah daripada baseline. Namun fill rate yang tercapai hanya
   **0,85–0,91** (baseline 0,83), jadi **tidak ada yang mencapai 95%**. Penyebabnya: 54–65% unit hilang terjadi pada
   hari ketika permintaan satu hari melebihi seluruh order-up-to level (lonjakan grosir, ISSUE-013).
2. Sebagian besar "penghematan" berasal dari fill rate yang lebih tinggi, yaitu stok lebih banyak sehingga penalti
   stockout lebih kecil. Pada **fill rate yang disamakan**, selisihnya tinggal −1,2% (Random Forest + empirical)
   sampai +3,3% (Naive + normal). Jadi penghematan biaya **tidak boleh** diklaim sebagai peningkatan efisiensi yang
   terbukti.
3. Akurasi dan biaya inventory hanya berhubungan lemah (Spearman ρ = 0,24, 8 model, bersifat deskriptif).

### 4.6 Experiment Tracking

**Fungsi:** bukti reprodusibilitas dan pelacakan eksperimen.

**Input:** *Run group* (default `v2`), *Split* (all/test/validation), dan *Inspect run*.

**Output:**

- tabel 40 run (8 model × 5 origin: 16 validasi + 24 test) dengan metrik dan waktu latih/inferensi;
- parameter dan metrik JSON untuk run yang dipilih;
- **Reproducibility record**: git commit `145b50bf2fd8`, seed 42, SHA-256 panel `49bdf869e6a1`, dan versi library;
- **Recent API predictions**: setiap forecast/inventory yang Anda jalankan selama demo muncul di sini.

**Catatan:** `created_at` adalah waktu baris disalin ke database saat API start, bukan waktu eksperimen. Waktu
eksperimen ada di reproducibility record. AutoARIMA menunjukkan `train_time_s` = 0 karena model ini di-fit saat
prediksi (waktunya masuk ke `infer_time_s`).

### 4.7 About / Research

**Fungsi:** dokumentasi penelitian di dalam aplikasi.

**Isi:**

- masalah dan metode;
- statistik pembersihan data (541.909 baris mentah → 518.076 baris penjualan bersih);
- origin validasi dan test;
- kalender operasional;
- asumsi inventory (JSON);
- **5 keterbatasan**;
- **34 referensi** dari `research/bibliography.bib` beserta DOI.

---

## 5. Skenario demonstrasi (±15 menit)

| # | Halaman | Langkah | Pesan yang disampaikan |
|---|---|---|---|
| 1 | Overview (1 menit) | Tunjukkan KPI dan grafik harian | Dataset nyata (UCI Online Retail, 1.092 SKU). Permintaan sangat lumpy, ada kalender tutup, dan lonjakan Natal. LSTM paling akurat secara agregat, tetapi XGBoost yang direkomendasikan |
| 2 | Data Explorer (2 menit) | Ketik `heart` → pilih `85123A`. Ganti Demand class = `lumpy` → pilih `84077` | Sebagian besar SKU punya banyak hari nol dan lonjakan grosir, dan inilah yang membuat forecasting sulit |
| 3 | Demand Forecasting (3 menit) | Default (`84077`, XGBoost, backtest, 28). Ganti model ke **LSTM** lalu **AutoARIMA**: metrik berubah. Mode **future**: forecast 9 Des 2011–5 Jan 2012, bernilai 0 pada Sabtu dan 24 Des–2 Jan. Scroll ke **All models on this SKU** | Forecast dihasilkan langsung oleh model terlatih dan identik dengan backtest penelitian. Per SKU, peringkat model bisa berbeda dari peringkat agregat |
| 4 | Model Evaluation (4 menit) | Kotak hijau → buka **Model-selection rule** → tabel utama (CI, `Sig. worse`) → ganti Metric ke RMSSE (Moving Average terendah) → Ablation | LSTM terendah tetapi tidak signifikan lebih baik dari RF/LightGBM/XGBoost. Metrik berbeda memberi pemenang berbeda. Informasi kalender lebih berpengaruh daripada pilihan model |
| 5 | Inventory Optimization (4 menit) | Buka expander asumsi. Di **Single SKU**: set Current inventory = 0, lalu fill rate 0,99 (risiko dan SS naik). Di **Policy comparison**: tabel → grafik cost vs fill → tabel *matched fill rate* | Semua biaya adalah asumsi. Tidak ada kebijakan yang mencapai fill rate 95%. Penghematan pada fill rate yang disamakan hanya sekitar ±1–3% |
| 6 | Experiment Tracking (1 menit) | Tunjukkan 40 run, reproducibility record, dan log prediksi yang baru saja dibuat | Eksperimen terlacak dan dapat direproduksi |
| 7 | About (30 detik) | Tunjukkan keterbatasan dan referensi | Keterbatasan dinyatakan terbuka |

**Opsional (1 menit):** buka http://127.0.0.1:8000/docs → `POST /api/v1/forecast` → *Try it out* dengan body
`{"sku": "85123A", "model": "xgboost", "horizon": 28, "mode": "backtest"}` untuk menunjukkan API yang bisa dipakai
sistem lain.

---

## 6. Contoh penggunaan API (terminal)

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/api/v1/forecast -H 'Content-Type: application/json' \
     -d '{"sku":"85123A","model":"xgboost","horizon":28,"mode":"backtest"}'
curl -s -X POST http://127.0.0.1:8000/api/v1/inventory/optimize -H 'Content-Type: application/json' \
     -d '{"sku":"85123A","model":"xgboost","mode":"backtest","ss_method":"empirical","lead_time_days":3,"service_level":0.95}'
curl -s "http://127.0.0.1:8000/api/v1/inventory/risk?model=xgboost&mode=future&limit=10"
```

Input yang tidak valid ditolak dengan pesan yang jelas:

| Input | Respons |
|---|---|
| SKU tidak dikenal | 404 |
| Horizon > 28 | 422 |
| Model tidak dikenal | 422 |
| Fill rate ≥ 1 | 422 |

---

## 7. Menghentikan aplikasi

| Cara menjalankan | Cara menghentikan |
|---|---|
| `make demo` | `make demo-stop` (dengan `API_PORT`/`UI_PORT` yang sama jika port diganti) |
| Docker | `docker compose down`, lalu `colima stop` |
| Manual (`make api` / `make dashboard`) | `Ctrl+C` di masing-masing terminal |
| MLflow | `Ctrl+C` |

Database demo (`artifacts/demo/dfai_demo.db`) boleh dihapus kapan saja untuk mengosongkan log prediksi demo. Saat API
dijalankan lagi, 40 run eksperimen otomatis disalin ulang.

---

## 8. Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| `Port 8000 is already in use` saat `make demo` | API/dashboard lain masih berjalan, misalnya dari `make api` atau Docker | Hentikan proses yang ditampilkan, `docker compose down`, atau pakai `API_PORT=8100 UI_PORT=8601 make demo` |
| Dashboard: "Cannot reach the API at …" | API belum/tidak berjalan, atau `API_URL` salah | `make demo-status`; lihat `artifacts/demo/api.log`; jalankan ulang `make demo-stop && make demo` |
| `make demo` gagal di prasyarat | Data/artefak belum ada | Jalankan perintah yang disebut di baris FAIL (bagian 2) |
| `Library not loaded: libomp.dylib` | OpenMP belum terpasang (XGBoost/LightGBM) | `brew install libomp` |
| LSTM: "torch worker failed" atau timeout | Subproses PyTorch gagal | Lihat `artifacts/demo/api.log`. Model lain tetap berfungsi |
| Portfolio risk lambat pertama kali | Menghitung 1.092 SKU | Normal (±5–6 detik), lalu tersimpan di cache API |
| Docker: `Cannot connect to the Docker daemon` | colima belum berjalan | `colima start` |
| Docker: api tidak pernah `healthy` | Data/artefak belum ada (di-mount dari host) | `docker compose logs api`; pastikan `scripts/demo.sh check` lulus |
| `make mlflow` gagal di port 5000 | AirPlay Receiver memakai port 5000 | Target sudah memakai 5001; atau matikan AirPlay Receiver di System Settings |
| Perubahan kode tidak terlihat | Streamlit menyimpan cache | Tekan **R** di browser atau *Clear cache* (menu ⋮); restart dengan `make demo-stop && make demo` |
| Mac tidur saat demo panjang | Idle sleep | Jalankan `caffeinate -d` di terminal lain selama demo |

---

## 9. Bukti pengujian (2026-12-13)

| Pengujian | Hasil |
|---|---|
| `pytest` (unit, leakage, integrasi, API, dashboard) | **77 passed** |
| `ruff check` | bersih |
| API end-to-end (semua endpoint, 3 SKU × 8 model backtest, 8 model future, horizon 7/14/21, inventory 2 mode × 2 metode SS, portfolio risk, input tidak valid) | **88/88** lulus pada mode lokal dan **88/88** pada Docker + PostgreSQL |
| Forecast API vs prediksi backtest tersimpan | identik (selisih maks. 0,0005) |
| Mode future: 0 pada Sabtu dan 24 Des–2 Jan, tidak negatif | 8/8 model |
| Dashboard: 7 halaman + 36 interaksi widget (AppTest terhadap API live) | **43/43** lokal, **43/43** terhadap API Docker |
| Render di Chrome headless (7 halaman) | lokal dan kontainer Docker: semua halaman tampil, tanpa error |
| Checksum 92 berkas penelitian sebelum/sesudah | identik |
| Memori | lokal: API ≈ 0,6 GB setelah forecast + portfolio risk, dashboard ≈ 0,1–0,2 GB; Docker: api ≈ 1,1 GB, dashboard ≈ 0,18 GB, db ≈ 0,06 GB (+ VM colima) |

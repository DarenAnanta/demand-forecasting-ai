# Research Gap

## Gap yang diidentifikasi

| # | Gap | Bukti dari literatur |
|---|---|---|
| G1 | Perbandingan statistik vs ML vs DL sebagian besar dilakukan pada data supermarket (M5, Walmart) dengan riwayat panjang (5+ tahun). Data **e-commerce grosir dengan demand lumpy dan riwayat ±1 tahun** jarang dievaluasi | M5 memakai 1.941 hari (Makridakis et al., 2022a); Spiliotis et al. (2022) memakai data supermarket |
| G2 | Akurasi forecast jarang diterjemahkan ke metrik keputusan persediaan; korelasi antara peringkat akurasi dan biaya persediaan jarang diuji | Goltsos et al. (2022); Fildes et al. (2022) |
| G3 | Keunggulan ML sering dilaporkan pada satu split dan satu metrik, tanpa uji signifikansi berpasangan per SKU dan tanpa analisis per karakteristik demand | Makridakis et al. (2018); Hyndman & Koehler (2006) |

## Kontribusi yang realistis (dapat dibuktikan eksperimen)

Proyek ini **tidak mengklaim algoritma baru**. Kontribusinya bersifat empiris dan rekayasa:

1. **Benchmark yang dapat direproduksi** untuk 8 metode (3 baseline, AutoARIMA, RF, XGBoost, LightGBM, LSTM) pada 1.075 SKU dataset UCI Online Retail dengan rolling-origin (3 origin × 28 hari), metrik berskala, dan uji Friedman/Wilcoxon per SKU → menjawab G1 dan G3.
2. **Analisis per karakteristik demand** (lumpy vs erratic, tier volume) dan per horizon → G3.
3. **Evaluasi terintegrasi forecast → inventory**: setiap model diuji dalam simulasi (R, S) dengan σ out-of-sample, dibandingkan dengan kebijakan baseline, plus korelasi peringkat akurasi vs biaya → G2.
4. **Artefak perangkat lunak** (pipeline, API, dashboard, tests) yang memungkinkan replikasi.

## Batas kontribusi

- Hasil berlaku untuk satu peritel dan satu periode (pra-Natal 2011). Generalisasi memerlukan dataset lain.
- Biaya persediaan disimulasikan dengan asumsi, sehingga kesimpulan bersifat relatif (perbandingan antar-kebijakan), bukan nilai absolut.

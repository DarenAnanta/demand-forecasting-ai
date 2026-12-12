# Research Gap (v2)

## Gap yang diidentifikasi

| # | Gap | Bukti dari literatur |
|---|---|---|
| G1 | Perbandingan statistik vs ML vs DL sebagian besar dilakukan pada data supermarket dengan riwayat panjang. Data **e-commerce grosir dengan demand lumpy, riwayat ±1 tahun, dan hari tutup reguler** jarang dievaluasi | M5 memakai 1.941 hari data Walmart (Makridakis et al., 2022); Spiliotis et al. (2022) memakai data supermarket |
| G2 | Akurasi forecast jarang diterjemahkan ke metrik keputusan persediaan, dan hubungan peringkat akurasi dengan biaya persediaan jarang diuji | Goltsos et al. (2022); Fildes et al. (2022); Kourentzes et al. (2020) |
| G3 | Keunggulan ML sering dilaporkan dari satu split dan satu metrik, tanpa uji signifikansi yang sesuai, tanpa perlakuan setara (misalnya informasi kalender hanya diberikan ke model ML), dan tanpa kontrol leakage point-in-time | Makridakis et al. (2018); Hyndman & Koehler (2006); Diebold & Mariano (1995) |

## Kontribusi (yang dibuktikan dengan eksperimen)

Proyek ini **tidak mengklaim algoritma baru**. Kontribusinya bersifat empiris, metodologis, dan rekayasa:

1. **Benchmark yang dapat direproduksi** untuk 8 metode pada 1.092 SKU UCI Online Retail dengan rolling
   origin (2 validasi + 3 test × 28 hari), tuning hanya pada validasi, kalender operasional untuk semua model,
   dan data point-in-time. Menjawab G1 dan G3.
2. **Inferensi berlapis:**
   - CI bootstrap SKU, uji DM (HAC/HLN/Holm), dan Wilcoxon dengan effect size;
   - aturan pemilihan model yang ditetapkan sebelum run final;
   - bukti bahwa kesimpulan bergantung pada level agregasi: LSTM terbaik pada WRMSSE, tetapi lebih buruk per
     SKU.

   Menjawab G3.
3. **Studi ablasi:** informasi kalender (hari tutup) memberi perbaikan terbesar untuk semua model
   (ΔWRMSSE +0,08 s.d. +0,25), lebih besar daripada selisih antar keluarga model. Menjawab G3.
4. **Evaluasi forecast → inventory terintegrasi:**
   - safety stock fill-rate normal vs empiris dari error out-of-sample;
   - perbandingan pada target SL dan pada fill rate yang disamakan;
   - analisis sensitivitas;
   - uji korelasi akurasi vs biaya.

   Menjawab G2.
5. **Artefak perangkat lunak:** pipeline, API, dashboard, tests, dan Docker yang memungkinkan replikasi.

## Batas kontribusi
- Satu peritel dan satu periode test (pra-Natal 2011). Generalisasi memerlukan dataset lain; replikasi M5
  [BLOCKED].
- Tiga window test memberi daya uji terbatas.
- Biaya persediaan disimulasikan dengan asumsi, sehingga kesimpulan RQ4 bersifat relatif.

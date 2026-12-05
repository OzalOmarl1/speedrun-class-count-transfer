# K3 kalibrasyon teşhisi — sonuç (2026-10-19T04:36:06)

Ön-kayıtlı eşikler: rakip/K3-KAL-TESHIS.md §B (E_ORAN 1.10, E_NORMAL 1.15, E_DEGISMEZ %1, E_PAYLASIM 256 MB).

| T | varyant | rc | S (s) | epoch ms/adım | tek/çift | ms/adım ÷ ref | ayrılan tepe / başta MB | WDDM paylaşım min→maks MB | SM MHz min–maks | güç W min–maks | kısma nedeni |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T01 | TES_T01_c_w1_b1024_t2_e3_birak | 0 | 16.6 | [125, 124, 124] | 1.00 | 1.00 | 2754 / 2156 | –→– | ––– | ––– | – |
| T02 | TES_T02_c_w2_b1024_t2_e3_kontrol | 0 | 80.1 | [332, 1149, 331] | 3.48 | 2.25 | 6000 / 3012 | 68→444 | 2625–2640 | 30–62 | 0x0000000000000400 |
| T03 | TES_T03_c_w2_b1024_t2_e3_birak | 0 | 43.7 | [328, 327, 328] | 1.00 | 1.00 | 3850 / 3012 | 68→68 | 2625–2640 | 52–64 | 0x0000000000000400 |
| T04 | TES_T04_c_w2_b1024_t2_e3_cudnn0 | 0 | 55.7 | [338, 564, 336] | 1.68 | 1.37 | 6174 / 4734 | 68→594 | 2625–2640 | 44–61 | 0x0000000000000400 |
| T05 | TES_T05_t_w1.5_b1024_t0_e2_birak | 0 | 41.9 | [239, 239] | – | 1.00 | 4926 / 3616 | 68→68 | 2625–2640 | 52–63 | 0x0000000000000400 |
| T06 | TES_T06_t_w2_b1024_t0_e3_birak | 0 | 86.2 | [329, 328, 328] | 1.00 | 1.00 | 5520 / 4322 | 68→68 | 2625–2625 | 59–67 | 0x0000000000000400 |
| T07 | TES_T07_t_w1_b1024_t0_e3_birak | 0 | 32.6 | [125, 124, 124] | 1.00 | 1.00 | 4542 / 3346 | –→– | ––– | ––– | – |
| T08 | TES_T08_ab95_e6_birak | 0 | 70.9 | [273, 272, 273, 269, 268, 268] | 0.99 | 1.13 | 3972 / 2554 | 68→68 | 2625–2640 | 58–64 | 0x0000000000000400 |
| T09 | TES_T09_c_w1.5_b2048_t2_e3_birak | 0 | 35.1 | [543, 542, 541] | 1.00 | – | 5012 / 2500 | 68→68 | 2625–2640 | 54–67 | 0x0000000000000400 |
| T10 | TES_T10_c_w2_b2048_t2_e3_birak | 0 | 80.6 | [1263, 1253, 1254] | 1.00 | – | 6196 / 3052 | 644→644 | 2625–2640 | 41–72 | 0x0000000000000400 |

## Ön-kayıtlı kararlar
- **Kontrol yeniden üretildi (T02 tek/çift ≥ 2):** EVET — parite cezası tekrarlandı
- **M1a ısınma tutma (T03: tek/çift ≤ 1.10 ve ms/adım ≤ 1.15×329):** DOĞRULANDI — --isinma-birak CIFAR w2 b1024 cezasını kaldırıyor
- **M2 cudnn.benchmark (T04 tek/çift ≤ 1.10):** desen SÜRDÜ → cudnn sebep değil
- **M1 WDDM taşması (T02 süreç Shared Usage artışı > 256 MB):** VAR (maks 444 MB)
- **Tiny w1.5 normal hıza döndü (T05: ms/adım ≤ 1.15×238):** EVET
- **Tiny w2 normal hıza döndü (T06: ms/adım ≤ 1.15×329):** EVET
- **Normal hücre değişmezliği (T01: |S/16.56 − 1| ≤ %1):** EVET (S=16.57)
- **Normal hücre değişmezliği (T07: |S/33.13 − 1| ≤ %1):** HAYIR (S=32.65) → --isinma-birak normal hücrede de süreyi değiştiriyor: kalibrasyonun TAMAMI yeniden
- **ab95 tek-epoch cezası kalktı (T08 epoch 3,5 ≤ 1.10×11.5 s):** EVET → B0_ab95 süresi köprü yapıntısıyla şişmiş; B0_ab95 yeniden koşulmalı
- **b2048 w1.5 bellek-uygun (T09: ms/adım ≤ 595):** EVET (uzayda kalabilir)
- **b2048 w2 bellek-uygun (T10: ms/adım ≤ 822):** HAYIR → seçenek (ii): hücre uzaydan İKİ TARAFTA çıkar


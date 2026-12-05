# Replikasyon Kapısı — YEŞİL
*2026-10-18 20:00* · metrik `test_acc` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.9401 – 0.9401 |
| Kaynak | Jordan 2024, arXiv:2404.00498v2, Tablo 4 (airbench94, TTA, n=10000, ort. 94.01%, std 0.128 pt); repo KellerJordan/cifar10-airbench@4c1b6d1e |
| Tolerans (mutlak) | ±0.0026 → kabul aralığı [0.9375, 0.9427] |
| Bizim baseline (rep94_c10) | **0.9399 ± 0.00139** (n=27 seed: 0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 2, 20, 21, 22, 23, 24, 3, 4, 5, 6, 7, 8, 9, 900, 901) |
| Seed değerleri | 0.9396, 0.9408, 0.9386, 0.9421, 0.9396, 0.9385, 0.9393, 0.9397, 0.9383, 0.9402, 0.9408, 0.9404, 0.9379, 0.942, 0.9401, 0.9417, 0.9383, 0.9399, 0.9392, 0.9365, 0.9409, 0.9415, 0.9395, 0.9411, 0.9417, 0.9391, 0.941 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).

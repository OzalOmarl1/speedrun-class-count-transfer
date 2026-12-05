# Replikasyon Kapısı — YEŞİL
*2026-10-18 20:33* · metrik `test_acc` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.9401 – 0.9401 |
| Kaynak | airbench94_muon.py docstring @4c1b6d1e: 94.01% (n=200, std yok; tolerans airbench94 Tablo 4 std 0.128 pt'den, K3-PLAN §1) |
| Tolerans (mutlak) | ±0.0026 → kabul aralığı [0.9375, 0.9427] |
| Bizim baseline (rep94muon_c10) | **0.9401 ± 0.00118** (n=12 seed: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 900, 901) |
| Seed değerleri | 0.9391, 0.9405, 0.9403, 0.9398, 0.9395, 0.9419, 0.9385, 0.9395, 0.9423, 0.941, 0.9388, 0.9398 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).

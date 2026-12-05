# Beklenti Kapısı — kuyruk `k3-rep94` aşama 2 → **GEÇTİ**
*2026-10-18 19:22* · metrik `test_acc` (max) · beklenti: `k3-rep94.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| rep94_c10 | 2 | 0.94 | 0.9391, 0.941 | 90.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | rep94_c10: seed'ler farklı |
| 🟢 OK | aralik | rep94_c10: ort 0.94 ∈ [0.9349, 0.9453] (Jordan 2024 Tablo 4: 94.01±0.128 (n=1e4); 2 seed için SARI bandı (±0.52 pt ≈ 4σ) — kısaltma YOK, gevşetme yalnız n=2 gürültüsü için) |
| 🟢 OK | ikincil_aralik | rep94_c10/s900 egitim_sure_sn=59.55 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | rep94_c10/s901 egitim_sure_sn=59.76 ∈ [1,600] |

# Beklenti Kapısı — kuyruk `k3-rep94muon` aşama 2 → **GEÇTİ**
*2026-10-18 20:08* · metrik `test_acc` (max) · beklenti: `k3-rep94muon.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| rep94muon_c10 | 2 | 0.9393 | 0.9388, 0.9398 | 231.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | rep94muon_c10: seed'ler farklı |
| 🟢 OK | aralik | rep94muon_c10: ort 0.9393 ∈ [0.9349, 0.9453] (airbench94_muon.py docstring @4c1b6d1e: 94.01% (n=200, std yok) → rep94 toleransı (Jordan 2024 Tablo 4 std 0.128 pt); 2 seed için SARI bandı ±0.52 pt (K3-PLAN §1 ikincil satır) — kısaltma YOK) |
| 🟢 OK | ikincil_aralik | rep94muon_c10/s900 egitim_sure_sn=19.66 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | rep94muon_c10/s901 egitim_sure_sn=19.69 ∈ [1,600] |

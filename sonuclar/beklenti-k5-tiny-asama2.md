# Beklenti Kapısı — kuyruk `k5-tiny` aşama 2 → **GEÇTİ**
*2026-10-26 22:04* · metrik `egitim_sure_sn` (min) · beklenti: `k5-tiny.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| R_FINAL_tiny_T94h | 1 | 107.4 | 107.4 | 140.7 |
| B2_akt_FINAL_tiny_T94h | 1 | 107.7 | 107.7 | 146.7 |
| B0_FINAL_tiny_T94h | 1 | 106.5 | 106.5 | 147.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | ikincil_aralik | R_FINAL_tiny_T94h/s2000 egitim_sure_sn=107.4 ∈ [101.71,112.416] |
| 🟢 OK | ikincil_aralik | B2_akt_FINAL_tiny_T94h/s2000 egitim_sure_sn=107.7 ∈ [101.71,112.416] |
| 🟢 OK | ikincil_aralik | B0_FINAL_tiny_T94h/s2005 egitim_sure_sn=106.5 ∈ [101.71,112.416] |
| 🟢 OK | ikincil_aralik | R_FINAL_tiny_T94h/s2000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B2_akt_FINAL_tiny_T94h/s2000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_tiny_T94h/s2005 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |

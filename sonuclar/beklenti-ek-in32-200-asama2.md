# Beklenti Kapısı — kuyruk `ek-in32-200` aşama 2 → **GEÇTİ**
*2026-10-28 13:23* · metrik `egitim_sure_sn` (min) · beklenti: `ek-in32-200.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| R_FINAL_in32_200_T94h | 1 | 123.5 | 123.5 | 159.7 |
| B2_akt_FINAL_in32_200_T94h | 1 | 124.1 | 124.1 | 167.2 |
| B0_FINAL_in32_200_T94h | 1 | 122.4 | 122.4 | 156.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | ikincil_aralik | R_FINAL_in32_200_T94h/s2000 egitim_sure_sn=123.5 ∈ [113.787,125.764] |
| 🟢 OK | ikincil_aralik | B2_akt_FINAL_in32_200_T94h/s2000 egitim_sure_sn=124.1 ∈ [113.787,125.764] |
| 🟢 OK | ikincil_aralik | B0_FINAL_in32_200_T94h/s2005 egitim_sure_sn=122.4 ∈ [113.787,125.764] |
| 🟢 OK | ikincil_aralik | R_FINAL_in32_200_T94h/s2000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B2_akt_FINAL_in32_200_T94h/s2000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_in32_200_T94h/s2005 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |

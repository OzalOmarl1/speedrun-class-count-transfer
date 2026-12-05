# Beklenti Kapısı — kuyruk `k5-in32` aşama 2 → **GEÇTİ**
*2026-10-27 02:51* · metrik `egitim_sure_sn` (min) · beklenti: `k5-in32.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| R_FINAL_in32_T94h | 1 | 143.7 | 143.7 | 187.9 |
| B2_akt_FINAL_in32_T94h | 1 | 145.4 | 145.4 | 186.8 |
| B0_FINAL_in32_T94h | 1 | 144 | 144 | 187.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | ikincil_aralik | R_FINAL_in32_T94h/s2000 egitim_sure_sn=143.7 ∈ [136.961,151.378] |
| 🟢 OK | ikincil_aralik | B2_akt_FINAL_in32_T94h/s2000 egitim_sure_sn=145.4 ∈ [136.961,151.378] |
| 🟢 OK | ikincil_aralik | B0_FINAL_in32_T94h/s2005 egitim_sure_sn=144 ∈ [136.961,151.378] |
| 🟢 OK | ikincil_aralik | R_FINAL_in32_T94h/s2000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B2_akt_FINAL_in32_T94h/s2000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_in32_T94h/s2005 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |

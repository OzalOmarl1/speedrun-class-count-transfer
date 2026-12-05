# Beklenti Kapısı — kuyruk `ek-in32-200-kal` aşama 2 → **GEÇTİ**
*2026-10-27 21:03* · metrik `saglik_ok` (max) · beklenti: `ek-in32-200-kal.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| EKKAL_in32_200_w1_b512_t2_e3 | 1 | 1 | 1 | 76.2 |
| EKKAL_in32_200_w0.75_b512_t2_e3 | 1 | 1 | 1 | 65.6 |
| EKKAL_in32_200_w0.75_b1024_t2_e3 | 1 | 1 | 1 | 67.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | EKKAL_in32_200_w1_b512_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): saglik_ok = (TTA val doğruluğu > 0.02) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı) |
| 🟢 OK | aralik | EKKAL_in32_200_w0.75_b512_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): saglik_ok = (TTA val doğruluğu > 0.02) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı) |
| 🟢 OK | aralik | EKKAL_in32_200_w0.75_b1024_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): saglik_ok = (TTA val doğruluğu > 0.02) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı) |
| 🟢 OK | ikincil_aralik | EKKAL_in32_200_w1_b512_t2_e3/s0 egitim_sure_sn=34.91 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_200_w0.75_b512_t2_e3/s0 egitim_sure_sn=25.93 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_200_w0.75_b1024_t2_e3/s0 egitim_sure_sn=28.42 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_200_w1_b512_t2_e3/s0 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_200_w0.75_b512_t2_e3/s0 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_200_w0.75_b1024_t2_e3/s0 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |

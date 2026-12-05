# Beklenti Kapısı — kuyruk `ek-in32-100n500-kal` aşama 2 → **GEÇTİ**
*2026-10-27 20:54* · metrik `saglik_ok` (max) · beklenti: `ek-in32-100n500-kal.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| EKKAL_in32_100n500_w1_b512_t2_e3 | 1 | 1 | 1 | 55.7 |
| EKKAL_in32_100n500_w0.75_b512_t2_e3 | 1 | 1 | 1 | 46.8 |
| EKKAL_in32_100n500_w0.75_b1024_t2_e3 | 1 | 1 | 1 | 46.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | EKKAL_in32_100n500_w1_b512_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): saglik_ok = (TTA val doğruluğu > 0.02) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı) |
| 🟢 OK | aralik | EKKAL_in32_100n500_w0.75_b512_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): saglik_ok = (TTA val doğruluğu > 0.02) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı) |
| 🟢 OK | aralik | EKKAL_in32_100n500_w0.75_b1024_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): saglik_ok = (TTA val doğruluğu > 0.02) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı) |
| 🟢 OK | ikincil_aralik | EKKAL_in32_100n500_w1_b512_t2_e3/s0 egitim_sure_sn=17.35 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_100n500_w0.75_b512_t2_e3/s0 egitim_sure_sn=12.93 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_100n500_w0.75_b1024_t2_e3/s0 egitim_sure_sn=13.75 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_100n500_w1_b512_t2_e3/s0 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_100n500_w0.75_b512_t2_e3/s0 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | EKKAL_in32_100n500_w0.75_b1024_t2_e3/s0 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |

# Beklenti Kapısı — kuyruk `k3-kal2-hedef` aşama 1 → **GEÇTİ**
*2026-10-19 05:56* · metrik `saglik_ok` (max) · beklenti: `k3-kal2-hedef.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL2_tiny_w1_b1024_t2_e3 | 1 | 1 | 1 | 69.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL2_tiny_w1_b1024_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | ikincil_aralik | KAL2_tiny_w1_b1024_t2_e3/s0 egitim_sure_sn=33.61 ∈ [1,600] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

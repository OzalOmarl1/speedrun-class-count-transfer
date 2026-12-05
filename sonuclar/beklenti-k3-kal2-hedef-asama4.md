# Beklenti Kapısı — kuyruk `k3-kal2-hedef` aşama 4 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-19 07:33* · metrik `saglik_ok` (max) · beklenti: `k3-kal2-hedef.beklenti.json` · 11 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL2_in32_w0.75_b512_t2_e3 | 1 | 1 | 1 | 76.4 |
| KAL2_in32_w1_b512_t2_e3 | 1 | 1 | 1 | 76.6 |
| KAL2_in32_w1.5_b512_t2_e3 | 1 | 1 | 1 | 136.7 |
| KAL2_in32_w2_b512_t2_e3 | 1 | 1 | 1 | 177.9 |
| KAL2_in32_w0.75_b1024_t2_e3 | 1 | 1 | 1 | 76.3 |
| KAL2_in32_w1_b1024_t2_e3 | 1 | 1 | 1 | 87.0 |
| KAL2_in32_w1.5_b1024_t2_e3 | 1 | 1 | 1 | 147.2 |
| KAL2_in32_w2_b1024_t2_e3 | 1 | 1 | 1 | 326.2 |
| KAL2_in32_w0.75_b2048_t2_e3 | 1 | 1 | 1 | 97.4 |
| KAL2_in32_w1_b2048_t2_e3 | 1 | 1 | 1 | 437.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🔴 İHLAL | mekanik | 1 koşum rc≠0: 20261019-071745_KAL2_in32_w1.5_b2048_t2_e3_s0(rc=98) |
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL2_in32_w0.75_b512_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | aralik | KAL2_in32_w1_b512_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | aralik | KAL2_in32_w1.5_b512_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | aralik | KAL2_in32_w2_b512_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | aralik | KAL2_in32_w0.75_b1024_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | aralik | KAL2_in32_w1_b1024_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | aralik | KAL2_in32_w1.5_b1024_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | aralik | KAL2_in32_w2_b1024_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | aralik | KAL2_in32_w0.75_b2048_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | aralik | KAL2_in32_w1_b2048_t2_e3: ort 1 ∈ [1.0, 1.0] (mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)) |
| 🟢 OK | ikincil_aralik | KAL2_in32_w0.75_b512_t2_e3/s0 egitim_sure_sn=30.6 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | KAL2_in32_w1_b512_t2_e3/s0 egitim_sure_sn=41.31 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | KAL2_in32_w1.5_b512_t2_e3/s0 egitim_sure_sn=75.44 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | KAL2_in32_w2_b512_t2_e3/s0 egitim_sure_sn=104.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | KAL2_in32_w0.75_b1024_t2_e3/s0 egitim_sure_sn=33.7 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | KAL2_in32_w1_b1024_t2_e3/s0 egitim_sure_sn=44.67 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | KAL2_in32_w1.5_b1024_t2_e3/s0 egitim_sure_sn=85.57 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | KAL2_in32_w2_b1024_t2_e3/s0 egitim_sure_sn=119.1 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | KAL2_in32_w0.75_b2048_t2_e3/s0 egitim_sure_sn=47.66 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | KAL2_in32_w1_b2048_t2_e3/s0 egitim_sure_sn=352.4 ∈ [1,600] |
| 🟡 UYARI | min_kosum | 10 başarılı koşum (en az 11) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).

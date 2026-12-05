# Beklenti Kapısı — kuyruk `k3-kal-teshis` aşama 2 → **GEÇTİ**
*2026-10-19 04:23* · metrik `val_acc` (max) · beklenti: `k3-kal-teshis.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| TES_T02_c_w2_b1024_t2_e3_kontrol | 1 | 0.597 | 0.597 | 127.4 |
| TES_T03_c_w2_b1024_t2_e3_birak | 1 | 0.5982 | 0.5982 | 97.0 |
| TES_T04_c_w2_b1024_t2_e3_cudnn0 | 1 | 0.601 | 0.601 | 86.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | TES_T02_c_w2_b1024_t2_e3_kontrol: ort 0.597 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISA teşhis koşumu (3–6 epoch) — yalnız süre/bellek ölçümü) |
| 🟢 OK | aralik | TES_T03_c_w2_b1024_t2_e3_birak: ort 0.5982 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISA teşhis koşumu (3–6 epoch) — yalnız süre/bellek ölçümü) |
| 🟢 OK | aralik | TES_T04_c_w2_b1024_t2_e3_cudnn0: ort 0.601 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISA teşhis koşumu (3–6 epoch) — yalnız süre/bellek ölçümü) |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |

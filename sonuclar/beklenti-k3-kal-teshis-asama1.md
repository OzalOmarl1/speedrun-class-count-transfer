# Beklenti Kapısı — kuyruk `k3-kal-teshis` aşama 1 → **GEÇTİ**
*2026-10-19 04:18* · metrik `val_acc` (max) · beklenti: `k3-kal-teshis.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| TES_T01_c_w1_b1024_t2_e3_birak | 1 | 0.5146 | 0.5146 | 50.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | TES_T01_c_w1_b1024_t2_e3_birak: ort 0.5146 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISA teşhis koşumu (3–6 epoch) — yalnız süre/bellek ölçümü) |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

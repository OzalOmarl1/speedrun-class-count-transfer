# Beklenti Kapısı — kuyruk `k3-kal` aşama 4 → **GEÇTİ**
*2026-10-19 00:52* · metrik `val_acc` (max) · beklenti: `k3-kal.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL_w2_b2048_t2_e3 | 1 | 0.464 | 0.464 | 377.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL_w2_b2048_t2_e3: ort 0.464 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |

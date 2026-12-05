# Beklenti Kapısı — kuyruk `k3-kal` aşama 1 → **GEÇTİ**
*2026-10-18 23:28* · metrik `val_acc` (max) · beklenti: `k3-kal.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL_w1_b1024_t2_e3 | 1 | 0.5146 | 0.5146 | 51.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL_w1_b1024_t2_e3: ort 0.5146 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

# Beklenti Kapısı — kuyruk `k3-kal2` aşama 1 → **GEÇTİ**
*2026-10-19 04:55* · metrik `val_acc` (max) · beklenti: `k3-kal2.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL2_w1_b1024_t2_e3 | 1 | 0.5108 | 0.5108 | 45.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL2_w1_b1024_t2_e3: ort 0.5108 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

# Beklenti Kapısı — kuyruk `k3-kal-hedef` aşama 1 → **GEÇTİ**
*2026-10-19 00:54* · metrik `val_acc` (max) · beklenti: `k3-kal-hedef.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL_tiny_w1_b1024_t2_e3 | 1 | 0.3084 | 0.3084 | 74.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL_tiny_w1_b1024_t2_e3: ort 0.3084 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

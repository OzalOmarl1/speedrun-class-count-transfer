# Beklenti Kapısı — kuyruk `k3-kal2` aşama 3 → **GEÇTİ**
*2026-10-19 05:54* · metrik `val_acc` (max) · beklenti: `k3-kal2.beklenti.json` · 23 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL2_w2_b1024_t1_e3 | 1 | 0.6 | 0.6 | 85.5 |
| KAL2_w1.5_b1024_t1_e3 | 1 | 0.5618 | 0.5618 | 76.7 |
| KAL2_w1_b1024_t1_e3 | 1 | 0.5084 | 0.5084 | 47.7 |
| KAL2_w0.75_b1024_t1_e3 | 1 | 0.4424 | 0.4424 | 46.3 |
| KAL2_w2_b1024_t0_e3 | 1 | 0.5892 | 0.5892 | 87.1 |
| KAL2_w1.5_b1024_t0_e3 | 1 | 0.5544 | 0.5544 | 68.0 |
| KAL2_w1_b1024_t0_e3 | 1 | 0.4964 | 0.4964 | 46.3 |
| KAL2_w0.75_b1024_t0_e3 | 1 | 0.4382 | 0.4382 | 47.7 |
| KAL2_w1.5_b2048_t2_e3 | 1 | 0.4564 | 0.4564 | 77.0 |
| KAL2_w1_b2048_t2_e3 | 1 | 0.4016 | 0.4016 | 46.8 |
| KAL2_w0.75_b2048_t2_e3 | 1 | 0.3648 | 0.3648 | 47.9 |
| KAL2_w2_b512_t2_e3 | 1 | 0.6338 | 0.6338 | 86.4 |
| KAL2_w1.5_b512_t2_e3 | 1 | 0.6022 | 0.6022 | 67.7 |
| KAL2_w1_b512_t2_e3 | 1 | 0.5428 | 0.5428 | 47.0 |
| KAL2_w0.75_b512_t2_e3 | 1 | 0.5076 | 0.5076 | 46.6 |
| KAL2_w2_b1024_t2_e9.9 | 1 | 0.7434 | 0.7434 | 188.2 |
| KAL2_w1.5_b1024_t2_e9.9 | 1 | 0.7372 | 0.7372 | 146.9 |
| KAL2_w1_b1024_t2_e9.9 | 1 | 0.6928 | 0.6928 | 86.6 |
| KAL2_w0.75_b1024_t2_e9.9 | 1 | 0.6638 | 0.6638 | 77.0 |
| KAL2_w2_b1024_t2_e3 | 1 | 0.597 | 0.597 | 96.3 |
| KAL2_w1.5_b1024_t2_e3 | 1 | 0.5638 | 0.5638 | 77.8 |
| KAL2_w1_b1024_t2_e3 | 1 | 0.5146 | 0.5146 | 46.7 |
| KAL2_w0.75_b1024_t2_e3 | 1 | 0.4624 | 0.4624 | 47.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL2_w2_b1024_t1_e3: ort 0.6 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b1024_t1_e3: ort 0.5618 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b1024_t1_e3: ort 0.5084 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b1024_t1_e3: ort 0.4424 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w2_b1024_t0_e3: ort 0.5892 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b1024_t0_e3: ort 0.5544 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b1024_t0_e3: ort 0.4964 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b1024_t0_e3: ort 0.4382 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b2048_t2_e3: ort 0.4564 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b2048_t2_e3: ort 0.4016 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b2048_t2_e3: ort 0.3648 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w2_b512_t2_e3: ort 0.6338 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b512_t2_e3: ort 0.6022 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b512_t2_e3: ort 0.5428 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b512_t2_e3: ort 0.5076 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w2_b1024_t2_e9.9: ort 0.7434 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b1024_t2_e9.9: ort 0.7372 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b1024_t2_e9.9: ort 0.6928 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b1024_t2_e9.9: ort 0.6638 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w2_b1024_t2_e3: ort 0.597 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b1024_t2_e3: ort 0.5638 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b1024_t2_e3: ort 0.5146 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b1024_t2_e3: ort 0.4624 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | min_kosum | 23 başarılı koşum (en az 23) |

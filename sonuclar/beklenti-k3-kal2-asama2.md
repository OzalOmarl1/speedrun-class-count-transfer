# Beklenti Kapısı — kuyruk `k3-kal2` aşama 2 → **GEÇTİ**
*2026-10-19 05:25* · metrik `val_acc` (max) · beklenti: `k3-kal2.beklenti.json` · 23 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL2_w0.75_b1024_t2_e3 | 1 | 0.4462 | 0.4462 | 46.9 |
| KAL2_w1.5_b1024_t2_e3 | 1 | 0.5638 | 0.5638 | 76.6 |
| KAL2_w2_b1024_t2_e3 | 1 | 0.6012 | 0.6012 | 87.7 |
| KAL2_w0.75_b1024_t2_e9.9 | 1 | 0.6614 | 0.6614 | 76.8 |
| KAL2_w1_b1024_t2_e9.9 | 1 | 0.6954 | 0.6954 | 87.3 |
| KAL2_w1_b1024_t2_e9.9_c12 | 1 | 0.6462 | 0.6462 | 87.6 |
| KAL2_w1.5_b1024_t2_e9.9 | 1 | 0.7372 | 0.7372 | 146.4 |
| KAL2_w2_b1024_t2_e9.9 | 1 | 0.7434 | 0.7434 | 187.5 |
| KAL2_w0.75_b512_t2_e3 | 1 | 0.4962 | 0.4962 | 47.5 |
| KAL2_w1_b512_t2_e3 | 1 | 0.5428 | 0.5428 | 46.4 |
| KAL2_w1.5_b512_t2_e3 | 1 | 0.6 | 0.6 | 67.9 |
| KAL2_w2_b512_t2_e3 | 1 | 0.6276 | 0.6276 | 86.5 |
| KAL2_w0.75_b2048_t2_e3 | 1 | 0.3496 | 0.3496 | 47.3 |
| KAL2_w1_b2048_t2_e3 | 1 | 0.4016 | 0.4016 | 46.9 |
| KAL2_w1.5_b2048_t2_e3 | 1 | 0.4628 | 0.4628 | 77.2 |
| KAL2_w0.75_b1024_t0_e3 | 1 | 0.436 | 0.436 | 47.9 |
| KAL2_w1_b1024_t0_e3 | 1 | 0.4964 | 0.4964 | 46.5 |
| KAL2_w1.5_b1024_t0_e3 | 1 | 0.554 | 0.554 | 77.3 |
| KAL2_w2_b1024_t0_e3 | 1 | 0.583 | 0.583 | 87.7 |
| KAL2_w0.75_b1024_t1_e3 | 1 | 0.4426 | 0.4426 | 47.0 |
| KAL2_w1_b1024_t1_e3 | 1 | 0.5084 | 0.5084 | 46.7 |
| KAL2_w1.5_b1024_t1_e3 | 1 | 0.5628 | 0.5628 | 77.1 |
| KAL2_w2_b1024_t1_e3 | 1 | 0.5948 | 0.5948 | 87.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL2_w0.75_b1024_t2_e3: ort 0.4462 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b1024_t2_e3: ort 0.5638 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w2_b1024_t2_e3: ort 0.6012 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b1024_t2_e9.9: ort 0.6614 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b1024_t2_e9.9: ort 0.6954 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b1024_t2_e9.9_c12: ort 0.6462 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b1024_t2_e9.9: ort 0.7372 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w2_b1024_t2_e9.9: ort 0.7434 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b512_t2_e3: ort 0.4962 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b512_t2_e3: ort 0.5428 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b512_t2_e3: ort 0.6 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w2_b512_t2_e3: ort 0.6276 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b2048_t2_e3: ort 0.3496 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b2048_t2_e3: ort 0.4016 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b2048_t2_e3: ort 0.4628 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b1024_t0_e3: ort 0.436 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b1024_t0_e3: ort 0.4964 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b1024_t0_e3: ort 0.554 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w2_b1024_t0_e3: ort 0.583 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w0.75_b1024_t1_e3: ort 0.4426 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1_b1024_t1_e3: ort 0.5084 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w1.5_b1024_t1_e3: ort 0.5628 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL2_w2_b1024_t1_e3: ort 0.5948 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | min_kosum | 23 başarılı koşum (en az 23) |

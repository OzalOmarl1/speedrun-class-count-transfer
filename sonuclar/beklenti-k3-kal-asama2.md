# Beklenti Kapısı — kuyruk `k3-kal` aşama 2 → **GEÇTİ**
*2026-10-19 00:04* · metrik `val_acc` (max) · beklenti: `k3-kal.beklenti.json` · 23 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL_w0.75_b1024_t2_e3 | 1 | 0.4464 | 0.4464 | 46.9 |
| KAL_w1.5_b1024_t2_e3 | 1 | 0.5638 | 0.5638 | 76.7 |
| KAL_w2_b1024_t2_e3 | 1 | 0.6012 | 0.6012 | 126.7 |
| KAL_w0.75_b1024_t2_e9.9 | 1 | 0.6606 | 0.6606 | 77.1 |
| KAL_w1_b1024_t2_e9.9 | 1 | 0.6928 | 0.6928 | 86.6 |
| KAL_w1_b1024_t2_e9.9_c12 | 1 | 0.6462 | 0.6462 | 87.4 |
| KAL_w1.5_b1024_t2_e9.9 | 1 | 0.7372 | 0.7372 | 147.1 |
| KAL_w2_b1024_t2_e9.9 | 1 | 0.7434 | 0.7434 | 367.6 |
| KAL_w0.75_b512_t2_e3 | 1 | 0.5 | 0.5 | 45.1 |
| KAL_w1_b512_t2_e3 | 1 | 0.5448 | 0.5448 | 46.3 |
| KAL_w1.5_b512_t2_e3 | 1 | 0.6022 | 0.6022 | 67.1 |
| KAL_w2_b512_t2_e3 | 1 | 0.6338 | 0.6338 | 86.5 |
| KAL_w0.75_b2048_t2_e3 | 1 | 0.353 | 0.353 | 47.5 |
| KAL_w1_b2048_t2_e3 | 1 | 0.4016 | 0.4016 | 46.8 |
| KAL_w1.5_b2048_t2_e3 | 1 | 0.4564 | 0.4564 | 157.4 |
| KAL_w0.75_b1024_t0_e3 | 1 | 0.4412 | 0.4412 | 45.9 |
| KAL_w1_b1024_t0_e3 | 1 | 0.4964 | 0.4964 | 47.3 |
| KAL_w1.5_b1024_t0_e3 | 1 | 0.5544 | 0.5544 | 67.1 |
| KAL_w2_b1024_t0_e3 | 1 | 0.583 | 0.583 | 126.9 |
| KAL_w0.75_b1024_t1_e3 | 1 | 0.4484 | 0.4484 | 47.4 |
| KAL_w1_b1024_t1_e3 | 1 | 0.5084 | 0.5084 | 46.5 |
| KAL_w1.5_b1024_t1_e3 | 1 | 0.5628 | 0.5628 | 76.7 |
| KAL_w2_b1024_t1_e3 | 1 | 0.5922 | 0.5922 | 127.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL_w0.75_b1024_t2_e3: ort 0.4464 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b1024_t2_e3: ort 0.5638 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w2_b1024_t2_e3: ort 0.6012 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b1024_t2_e9.9: ort 0.6606 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b1024_t2_e9.9: ort 0.6928 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b1024_t2_e9.9_c12: ort 0.6462 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b1024_t2_e9.9: ort 0.7372 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w2_b1024_t2_e9.9: ort 0.7434 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b512_t2_e3: ort 0.5 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b512_t2_e3: ort 0.5448 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b512_t2_e3: ort 0.6022 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w2_b512_t2_e3: ort 0.6338 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b2048_t2_e3: ort 0.353 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b2048_t2_e3: ort 0.4016 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b2048_t2_e3: ort 0.4564 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b1024_t0_e3: ort 0.4412 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b1024_t0_e3: ort 0.4964 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b1024_t0_e3: ort 0.5544 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w2_b1024_t0_e3: ort 0.583 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b1024_t1_e3: ort 0.4484 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b1024_t1_e3: ort 0.5084 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b1024_t1_e3: ort 0.5628 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w2_b1024_t1_e3: ort 0.5922 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | min_kosum | 23 başarılı koşum (en az 23) |

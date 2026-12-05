# Beklenti Kapısı — kuyruk `k3-kal` aşama 3 → **GEÇTİ**
*2026-10-19 00:39* · metrik `val_acc` (max) · beklenti: `k3-kal.beklenti.json` · 23 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL_w2_b1024_t1_e3 | 1 | 0.5922 | 0.5922 | 125.8 |
| KAL_w1.5_b1024_t1_e3 | 1 | 0.5618 | 0.5618 | 66.7 |
| KAL_w1_b1024_t1_e3 | 1 | 0.5084 | 0.5084 | 47.6 |
| KAL_w0.75_b1024_t1_e3 | 1 | 0.4502 | 0.4502 | 46.3 |
| KAL_w2_b1024_t0_e3 | 1 | 0.583 | 0.583 | 127.7 |
| KAL_w1.5_b1024_t0_e3 | 1 | 0.554 | 0.554 | 66.2 |
| KAL_w1_b1024_t0_e3 | 1 | 0.4964 | 0.4964 | 47.4 |
| KAL_w0.75_b1024_t0_e3 | 1 | 0.4412 | 0.4412 | 47.0 |
| KAL_w1.5_b2048_t2_e3 | 1 | 0.4628 | 0.4628 | 157.1 |
| KAL_w1_b2048_t2_e3 | 1 | 0.4016 | 0.4016 | 46.7 |
| KAL_w0.75_b2048_t2_e3 | 1 | 0.3684 | 0.3684 | 46.2 |
| KAL_w2_b512_t2_e3 | 1 | 0.6322 | 0.6322 | 87.7 |
| KAL_w1.5_b512_t2_e3 | 1 | 0.6014 | 0.6014 | 66.8 |
| KAL_w1_b512_t2_e3 | 1 | 0.5412 | 0.5412 | 46.5 |
| KAL_w0.75_b512_t2_e3 | 1 | 0.5 | 0.5 | 46.9 |
| KAL_w2_b1024_t2_e9.9 | 1 | 0.7434 | 0.7434 | 366.9 |
| KAL_w1.5_b1024_t2_e9.9 | 1 | 0.7372 | 0.7372 | 146.4 |
| KAL_w1_b1024_t2_e9.9 | 1 | 0.6928 | 0.6928 | 87.3 |
| KAL_w0.75_b1024_t2_e9.9 | 1 | 0.6568 | 0.6568 | 76.6 |
| KAL_w2_b1024_t2_e3 | 1 | 0.597 | 0.597 | 127.7 |
| KAL_w1.5_b1024_t2_e3 | 1 | 0.5642 | 0.5642 | 76.0 |
| KAL_w1_b1024_t2_e3 | 1 | 0.5146 | 0.5146 | 46.9 |
| KAL_w0.75_b1024_t2_e3 | 1 | 0.4524 | 0.4524 | 47.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL_w2_b1024_t1_e3: ort 0.5922 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b1024_t1_e3: ort 0.5618 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b1024_t1_e3: ort 0.5084 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b1024_t1_e3: ort 0.4502 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w2_b1024_t0_e3: ort 0.583 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b1024_t0_e3: ort 0.554 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b1024_t0_e3: ort 0.4964 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b1024_t0_e3: ort 0.4412 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b2048_t2_e3: ort 0.4628 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b2048_t2_e3: ort 0.4016 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b2048_t2_e3: ort 0.3684 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w2_b512_t2_e3: ort 0.6322 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b512_t2_e3: ort 0.6014 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b512_t2_e3: ort 0.5412 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b512_t2_e3: ort 0.5 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w2_b1024_t2_e9.9: ort 0.7434 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b1024_t2_e9.9: ort 0.7372 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b1024_t2_e9.9: ort 0.6928 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b1024_t2_e9.9: ort 0.6568 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w2_b1024_t2_e3: ort 0.597 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1.5_b1024_t2_e3: ort 0.5642 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w1_b1024_t2_e3: ort 0.5146 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_w0.75_b1024_t2_e3: ort 0.4524 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) — yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ) |
| 🟢 OK | min_kosum | 23 başarılı koşum (en az 23) |

# Beklenti Kapısı — kuyruk `k3-kal-hedef` aşama 3 → **GEÇTİ**
*2026-10-19 02:05* · metrik `val_acc` (max) · beklenti: `k3-kal-hedef.beklenti.json` · 12 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL_tiny_w2_b1024_t2_e3 | 1 | 0.386 | 0.386 | 206.5 |
| KAL_tiny_w1.5_b1024_t2_e3 | 1 | 0.3574 | 0.3574 | 380.5 |
| KAL_tiny_w1_b1024_t2_e3 | 1 | 0.3113 | 0.3113 | 72.7 |
| KAL_tiny_w0.75_b1024_t2_e3 | 1 | 0.2693 | 0.2693 | 56.7 |
| KAL_tiny_w2_b1024_t1_e3 | 1 | 0.3853 | 0.3853 | 197.0 |
| KAL_tiny_w1.5_b1024_t1_e3 | 1 | 0.3539 | 0.3539 | 361.8 |
| KAL_tiny_w1_b1024_t1_e3 | 1 | 0.305 | 0.305 | 72.1 |
| KAL_tiny_w0.75_b1024_t1_e3 | 1 | 0.2685 | 0.2685 | 57.1 |
| KAL_tiny_w2_b1024_t0_e3 | 1 | 0.3754 | 0.3754 | 196.9 |
| KAL_tiny_w1.5_b1024_t0_e3 | 1 | 0.3472 | 0.3472 | 356.4 |
| KAL_tiny_w1_b1024_t0_e3 | 1 | 0.3012 | 0.3012 | 66.8 |
| KAL_tiny_w0.75_b1024_t0_e3 | 1 | 0.2631 | 0.2631 | 57.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL_tiny_w2_b1024_t2_e3: ort 0.386 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1.5_b1024_t2_e3: ort 0.3574 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1_b1024_t2_e3: ort 0.3113 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w0.75_b1024_t2_e3: ort 0.2693 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w2_b1024_t1_e3: ort 0.3853 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1.5_b1024_t1_e3: ort 0.3539 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1_b1024_t1_e3: ort 0.305 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w0.75_b1024_t1_e3: ort 0.2685 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w2_b1024_t0_e3: ort 0.3754 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1.5_b1024_t0_e3: ort 0.3472 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1_b1024_t0_e3: ort 0.3012 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w0.75_b1024_t0_e3: ort 0.2631 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | min_kosum | 12 başarılı koşum (en az 12) |

# Beklenti Kapısı — kuyruk `k3-kal-hedef` aşama 2 → **GEÇTİ**
*2026-10-19 01:29* · metrik `val_acc` (max) · beklenti: `k3-kal-hedef.beklenti.json` · 11 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| KAL_tiny_w0.75_b1024_t0_e3 | 1 | 0.2651 | 0.2651 | 55.5 |
| KAL_tiny_w1_b1024_t0_e3 | 1 | 0.3012 | 0.3012 | 67.8 |
| KAL_tiny_w1.5_b1024_t0_e3 | 1 | 0.3541 | 0.3541 | 409.1 |
| KAL_tiny_w2_b1024_t0_e3 | 1 | 0.3754 | 0.3754 | 203.4 |
| KAL_tiny_w0.75_b1024_t1_e3 | 1 | 0.2738 | 0.2738 | 56.5 |
| KAL_tiny_w1_b1024_t1_e3 | 1 | 0.305 | 0.305 | 67.3 |
| KAL_tiny_w1.5_b1024_t1_e3 | 1 | 0.3568 | 0.3568 | 376.6 |
| KAL_tiny_w2_b1024_t1_e3 | 1 | 0.3853 | 0.3853 | 197.4 |
| KAL_tiny_w0.75_b1024_t2_e3 | 1 | 0.2701 | 0.2701 | 66.2 |
| KAL_tiny_w1.5_b1024_t2_e3 | 1 | 0.3574 | 0.3574 | 394.3 |
| KAL_tiny_w2_b1024_t2_e3 | 1 | 0.386 | 0.386 | 210.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | KAL_tiny_w0.75_b1024_t0_e3: ort 0.2651 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1_b1024_t0_e3: ort 0.3012 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1.5_b1024_t0_e3: ort 0.3541 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w2_b1024_t0_e3: ort 0.3754 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w0.75_b1024_t1_e3: ort 0.2738 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1_b1024_t1_e3: ort 0.305 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1.5_b1024_t1_e3: ort 0.3568 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w2_b1024_t1_e3: ort 0.3853 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w0.75_b1024_t2_e3: ort 0.2701 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w1.5_b1024_t2_e3: ort 0.3574 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | aralik | KAL_tiny_w2_b1024_t2_e3: ort 0.386 ∈ [0.02, 1.0] (mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — yalnız süre ölçümü, bilimsel bant UYGULANMAZ) |
| 🟢 OK | min_kosum | 11 başarılı koşum (en az 11) |

# Beklenti Kapısı — kuyruk `k5-cifar100-betimsel` aşama 3 → **GEÇTİ**
*2026-10-27 10:52* · metrik `test_acc` (max) · beklenti: `k5-cifar100-betimsel.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_FINAL_cifar100_ab96_T96 | 1 | 0.786 | 0.786 | 716.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1000 test_acc=0.786 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1000 test_acc=0.786 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1000 egitim_sure_sn=642.2 ∈ [606.642,670.499] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

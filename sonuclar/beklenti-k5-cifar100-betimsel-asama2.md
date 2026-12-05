# Beklenti Kapısı — kuyruk `k5-cifar100-betimsel` aşama 2 → **GEÇTİ**
*2026-10-27 10:40* · metrik `test_acc` (max) · beklenti: `k5-cifar100-betimsel.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_FINAL_cifar100_ab95_T95 | 1 | 0.7517 | 0.7517 | 228.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1000 test_acc=0.7517 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1000 test_acc=0.7517 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1000 egitim_sure_sn=176.8 ∈ [166.193,183.687] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

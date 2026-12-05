# Beklenti Kapısı — kuyruk `k5-cifar100-devam` aşama 4 → **GEÇTİ**
*2026-10-26 00:20* · metrik `test_acc` (max) · beklenti: `k5-cifar100-devam.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| R_FINAL_cifar100_g2 | 1 | 0.7525 | 0.7525 | 136.4 |
| B0_FINAL_cifar100_g2 | 1 | 0.7337 | 0.7337 | 137.3 |
| B2_FINAL_cifar100_g2 | 1 | 0.7493 | 0.7493 | 135.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g2/s1000 test_acc=0.7525 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g2/s1000 test_acc=0.7337 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g2/s1000 test_acc=0.7493 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g2/s1000 test_acc=0.7525 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g2/s1000 test_acc=0.7337 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g2/s1000 test_acc=0.7493 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g2/s1000 test_acc=0.7525 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g2/s1000 test_acc=0.7337 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g2/s1000 test_acc=0.7493 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g2/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g2/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g2/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g2/s1000 egitim_sure_sn=105.5 ∈ [99.598,110.082] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g2/s1000 egitim_sure_sn=104.6 ∈ [99.598,110.082] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g2/s1000 egitim_sure_sn=105.9 ∈ [99.598,110.082] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |

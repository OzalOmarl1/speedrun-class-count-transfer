# Beklenti Kapısı — kuyruk `k5-cifar100-devam` aşama 3 → **GEÇTİ**
*2026-10-26 00:13* · metrik `test_acc` (max) · beklenti: `k5-cifar100-devam.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| R_FINAL_cifar100_g05 | 1 | 0.6781 | 0.6781 | 52.0 |
| B0_FINAL_cifar100_g05 | 1 | 0.6181 | 0.6181 | 56.9 |
| B2_FINAL_cifar100_g05 | 1 | 0.6663 | 0.6663 | 56.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g05/s1000 test_acc=0.6781 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g05/s1000 test_acc=0.6181 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g05/s1000 test_acc=0.6663 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g05/s1000 test_acc=0.6781 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g05/s1000 test_acc=0.6181 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g05/s1000 test_acc=0.6663 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g05/s1000 test_acc=0.6781 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g05/s1000 test_acc=0.6181 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g05/s1000 test_acc=0.6663 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g05/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g05/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g05/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g05/s1000 egitim_sure_sn=26.04 ∈ [24.899,27.521] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g05/s1000 egitim_sure_sn=25.97 ∈ [24.899,27.521] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g05/s1000 egitim_sure_sn=26.23 ∈ [24.899,27.521] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |

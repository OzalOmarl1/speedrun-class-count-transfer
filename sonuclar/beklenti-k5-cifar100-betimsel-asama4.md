# Beklenti Kapısı — kuyruk `k5-cifar100-betimsel` aşama 4 → **GEÇTİ (uyarılı)**
*2026-10-27 11:56* · metrik `test_acc` (max) · beklenti: `k5-cifar100-betimsel.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_FINAL_cifar100_ab96_T96 | 4 | 0.7873 | 0.7873, 0.7858, 0.7891, 0.7871 | 716.2 |
| B0_FINAL_cifar100_ab95_T95 | 4 | 0.7553 | 0.7585, 0.7525, 0.7541, 0.7561 | 226.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1001 test_acc=0.7873 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1001 test_acc=0.7585 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1002 test_acc=0.7525 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1002 test_acc=0.7858 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1003 test_acc=0.7891 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1003 test_acc=0.7541 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1004 test_acc=0.7561 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1004 test_acc=0.7871 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1001 test_acc=0.7873 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1001 test_acc=0.7585 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1002 test_acc=0.7525 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1002 test_acc=0.7858 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1003 test_acc=0.7891 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1003 test_acc=0.7541 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1004 test_acc=0.7561 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1004 test_acc=0.7871 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1001 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1001 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1002 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1002 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1003 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1003 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab95_T95/s1004 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_ab96_T96/s1004 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | farkli_seedler_farkli | B0_FINAL_cifar100_ab96_T96: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | B0_FINAL_cifar100_ab95_T95: seed'ler farklı |
| 🟡 UYARI | min_kosum | 8 başarılı koşum (en az 10) |

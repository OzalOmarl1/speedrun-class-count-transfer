# Beklenti Kapısı — kuyruk `k5-cifar100` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-26 00:08* · metrik `test_acc` (max) · beklenti: `k5-cifar100.beklenti.json` · 7 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| R_FINAL_cifar100_g1 | 1 | 0.7272 | 0.7272 | 78.1 |
| B0_FINAL_cifar100_g1 | 1 | 0.7043 | 0.7043 | 86.2 |
| B2_FINAL_cifar100_g1 | 1 | 0.7272 | 0.7272 | 87.5 |
| B1_FINAL_cifar100_g1 | 1 | 0.4833 | 0.4833 | 176.2 |
| R_FINAL_cifar100_g1_eksi_headlr | 1 | 0.7161 | 0.7161 | 77.2 |
| R_FINAL_cifar100_g1_eksi_batch | 1 | 0.7189 | 0.7189 | 86.7 |
| R_FINAL_cifar100_g1_eksi_lr | 1 | 0.7299 | 0.7299 | 86.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1/s1000 test_acc=0.7272 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g1/s1000 test_acc=0.7043 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g1/s1000 test_acc=0.7272 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | B1_FINAL_cifar100_g1/s1000 test_acc=0.4833 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_headlr/s1000 test_acc=0.7161 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_batch/s1000 test_acc=0.7189 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_lr/s1000 test_acc=0.7299 ∈ [0.05,1.0] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1/s1000 test_acc=0.7272 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g1/s1000 test_acc=0.7043 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g1/s1000 test_acc=0.7272 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | B1_FINAL_cifar100_g1/s1000 test_acc=0.4833 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_headlr/s1000 test_acc=0.7161 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_batch/s1000 test_acc=0.7189 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_lr/s1000 test_acc=0.7299 ∈ [0.0,0.816] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1/s1000 test_acc=0.7272 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g1/s1000 test_acc=0.7043 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g1/s1000 test_acc=0.7272 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | B1_FINAL_cifar100_g1/s1000 test_acc=0.4833 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_headlr/s1000 test_acc=0.7161 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_batch/s1000 test_acc=0.7189 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_lr/s1000 test_acc=0.7299 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g1/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g1/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | B1_FINAL_cifar100_g1/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_headlr/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_batch/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_lr/s1000 sure_gecerli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1/s1000 egitim_sure_sn=52.87 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | B0_FINAL_cifar100_g1/s1000 egitim_sure_sn=53.74 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | B2_FINAL_cifar100_g1/s1000 egitim_sure_sn=53.05 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | B1_FINAL_cifar100_g1/s1000 egitim_sure_sn=52.2 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_headlr/s1000 egitim_sure_sn=52.64 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_batch/s1000 egitim_sure_sn=52.2 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | R_FINAL_cifar100_g1_eksi_lr/s1000 egitim_sure_sn=52.57 ∈ [49.799,55.041] |
| 🔴 İHLAL | kollar_farkli | plasebo kol: [('R_FINAL_cifar100_g1', 'B2_FINAL_cifar100_g1')] |
| 🟢 OK | min_kosum | 7 başarılı koşum (en az 7) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).

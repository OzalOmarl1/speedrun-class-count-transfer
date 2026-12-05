# Beklenti Kapısı — kuyruk `mek-head` aşama 2 → **GEÇTİ**
*2026-10-27 15:56* · metrik `val_acc` (max) · beklenti: `mek-head.beklenti.json` · 7 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| MEK_B0_c10 | 1 | 0.9382 | 0.9382 | 92.9 |
| MEK_B0_c100 | 1 | 0.695 | 0.695 | 86.5 |
| MEK_RC_c100 | 1 | 0.7214 | 0.7214 | 86.5 |
| MEK_B0_tiny | 1 | 0.4383 | 0.4383 | 147.3 |
| MEK_RC_tiny | 1 | 0.4993 | 0.4993 | 147.2 |
| MEK_B0_tinyES | 1 | 0.3727 | 0.3727 | 97.4 |
| MEK_RC_tinyES | 1 | 0.4573 | 0.4573 | 96.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | MEK_B0_c10: ort 0.9382 ∈ [0.925, 0.955] (replikasyon rep94 CIFAR-10 test 0.9399±0.0014 (n=27, 50k train; sonuclar/replikasyon_rep94.md); burada 45k train / 5k val split, 426 adım → ±1.5 pp pay) |
| 🟢 OK | aralik | MEK_B0_c100: ort 0.695 ∈ [0.689, 0.709] (K4 tarama koşumları (aynı seed, aynı köprü/protokol, kancasız): B0_ab94 s100 = 0.6990 (20261019-130827_B0_ab94_s100); ±1 pp (aynı-seed tekrar ≈0.13 pp, ON-KAYIT §10)) |
| 🟢 OK | aralik | MEK_RC_c100: ort 0.7214 ∈ [0.711, 0.731] (K4 tarama koşumları (aynı seed, aynı köprü/protokol, kancasız): H05_hl10 s100 = 0.7214 (20261019-131838_H05_hl10_s100); ±1 pp) |
| 🟢 OK | aralik | MEK_B0_tiny: ort 0.4383 ∈ [0.4, 0.49] (K5 B0_FINAL_tiny_T94h test 0.4437±0.0034 (n=40, 9.9 ep ≈ 862 adım; sonuclar/leaderboard.csv); val split ≠ test → ±4 pp pay) |
| 🟢 OK | aralik | MEK_RC_tiny: ort 0.4993 ∈ [0.42, 0.53] (alt: B0 tiny aralığı (head-lr zarar vermez beklentisi ayrıca yon_vs ile); üst: tam R tiny test 0.5070 (K5; head+lr+batch) + 2 pp — head-only bileşen tam R'yi belirgin aşmamalı) |
| 🟢 OK | aralik | MEK_B0_tinyES: ort 0.3727 ∈ [0.33, 0.45] (türetilmiş: B0 tiny 0.4437 × (CIFAR-100 B0 ½T/T test oranı 0.6161/0.7024 = 0.877; K5 leaderboard) ≈ 0.389; ±5 pp) |
| 🟢 OK | aralik | MEK_RC_tinyES: ort 0.4573 ∈ [0.34, 0.49] (türetilmiş: B0_tinyES aralığı + head-lr kazancı (c100 ½T R−B0 +6.5 pp K5 tam-R üst sınırı)) |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | yon_vs | MEK_RC_c100 vs MEK_B0_c100: yönlü fark +0.0264, beklenen + (en az 0.0) |
| 🟢 OK | yon_vs | MEK_RC_tiny vs MEK_B0_tiny: yönlü fark +0.061, beklenen + (en az 0.0) |
| 🟢 OK | yon_vs | MEK_RC_tinyES vs MEK_B0_tinyES: yönlü fark +0.0846, beklenen + (en az 0.0) |
| 🟢 OK | tavan | MEK_RC_c100 vs MEK_B0_c100: kazanç +0.0264 ≤ tavan 0.04  |
| 🟢 OK | tavan | MEK_RC_tiny vs MEK_B0_tiny: kazanç +0.061 ≤ tavan 0.08  |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s100 mek_kanca_rec_hata_maks=0.002628 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s100 mek_kanca_rec_hata_maks=0.0007282 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s100 mek_kanca_rec_hata_maks=0.0007715 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s100 mek_kanca_rec_hata_maks=0.0005574 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s100 mek_kanca_rec_hata_maks=0.00053 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s100 mek_kanca_rec_hata_maks=0.0005195 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s100 mek_kanca_rec_hata_maks=0.000514 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s100 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s100 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s100 mek_head_lr_orani_hata=1.776e-16 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s100 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s100 mek_head_lr_orani_hata=1.776e-16 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s100 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s100 mek_head_lr_orani_hata=1.776e-16 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s100 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s100 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s100 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s100 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s100 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s100 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s100 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s100 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s100 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s100 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s100 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s100 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s100 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s100 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s100 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s100 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s100 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s100 mek_olcum_sayisi=174 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s100 mek_olcum_sayisi=174 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s100 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s100 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | min_kosum | 7 başarılı koşum (en az 7) |

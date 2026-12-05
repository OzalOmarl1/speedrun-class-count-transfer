# Beklenti Kapısı — kuyruk `mek-head` aşama 3 → **GEÇTİ**
*2026-10-27 20:42* · metrik `val_acc` (max) · beklenti: `mek-head.beklenti.json` · 14 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| MEK_B0_c10 | 2 | 0.9347 | 0.9348, 0.9346 | 85.5 |
| MEK_B0_c100 | 2 | 0.6938 | 0.6954, 0.6922 | 86.8 |
| MEK_RC_c100 | 2 | 0.7212 | 0.722, 0.7204 | 86.8 |
| MEK_B0_tiny | 2 | 0.4394 | 0.4362, 0.4427 | 147.8 |
| MEK_RC_tiny | 2 | 0.4999 | 0.4975, 0.5023 | 146.9 |
| MEK_B0_tinyES | 2 | 0.3721 | 0.3719, 0.3724 | 92.2 |
| MEK_RC_tinyES | 2 | 0.4546 | 0.4521, 0.4571 | 92.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | MEK_B0_c10: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | MEK_B0_c100: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | MEK_RC_c100: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | MEK_B0_tiny: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | MEK_RC_tiny: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | MEK_B0_tinyES: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | MEK_RC_tinyES: seed'ler farklı |
| 🟢 OK | aralik | MEK_B0_c10: ort 0.9347 ∈ [0.925, 0.955] (replikasyon rep94 CIFAR-10 test 0.9399±0.0014 (n=27, 50k train; sonuclar/replikasyon_rep94.md); burada 45k train / 5k val split, 426 adım → ±1.5 pp pay) |
| 🟢 OK | aralik | MEK_B0_c100: ort 0.6938 ∈ [0.685, 0.706] (K4 tarama koşumları (aynı seed, aynı köprü/protokol, kancasız): B0_ab94 s101/s102 = 0.6954/0.6954 (ort 0.6954); ±1 pp) |
| 🟢 OK | aralik | MEK_RC_c100: ort 0.7212 ∈ [0.707, 0.728] (K4 tarama koşumları (aynı seed, aynı köprü/protokol, kancasız): H05_hl10 s101/s102 = 0.7144/0.7204 (ort 0.7174); ±1 pp) |
| 🟢 OK | aralik | MEK_B0_tiny: ort 0.4394 ∈ [0.4, 0.49] (K5 B0_FINAL_tiny_T94h test 0.4437±0.0034 (n=40, 9.9 ep ≈ 862 adım; sonuclar/leaderboard.csv); val split ≠ test → ±4 pp pay) |
| 🟢 OK | aralik | MEK_RC_tiny: ort 0.4999 ∈ [0.42, 0.53] (alt: B0 tiny aralığı (head-lr zarar vermez beklentisi ayrıca yon_vs ile); üst: tam R tiny test 0.5070 (K5; head+lr+batch) + 2 pp — head-only bileşen tam R'yi belirgin aşmamalı) |
| 🟢 OK | aralik | MEK_B0_tinyES: ort 0.3721 ∈ [0.33, 0.45] (türetilmiş: B0 tiny 0.4437 × (CIFAR-100 B0 ½T/T test oranı 0.6161/0.7024 = 0.877; K5 leaderboard) ≈ 0.389; ±5 pp) |
| 🟢 OK | aralik | MEK_RC_tinyES: ort 0.4546 ∈ [0.34, 0.49] (türetilmiş: B0_tinyES aralığı + head-lr kazancı (c100 ½T R−B0 +6.5 pp K5 tam-R üst sınırı)) |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | yon_vs | MEK_RC_c100 vs MEK_B0_c100: yönlü fark +0.0274, beklenen + (en az 0.0) |
| 🟢 OK | yon_vs | MEK_RC_tiny vs MEK_B0_tiny: yönlü fark +0.06045, beklenen + (en az 0.0) |
| 🟢 OK | yon_vs | MEK_RC_tinyES vs MEK_B0_tinyES: yönlü fark +0.08245, beklenen + (en az 0.0) |
| 🟢 OK | tavan | MEK_RC_c100 vs MEK_B0_c100: kazanç +0.0274 ≤ tavan 0.04  |
| 🟢 OK | tavan | MEK_RC_tiny vs MEK_B0_tiny: kazanç +0.06045 ≤ tavan 0.08  |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s101 mek_kanca_rec_hata_maks=0.001916 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s101 mek_kanca_rec_hata_maks=0.0007544 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s101 mek_kanca_rec_hata_maks=0.0007949 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s101 mek_kanca_rec_hata_maks=0.0005546 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s101 mek_kanca_rec_hata_maks=0.0005284 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s101 mek_kanca_rec_hata_maks=0.0005328 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s101 mek_kanca_rec_hata_maks=0.000518 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s102 mek_kanca_rec_hata_maks=0.002603 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s102 mek_kanca_rec_hata_maks=0.0007333 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s102 mek_kanca_rec_hata_maks=0.0007788 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s102 mek_kanca_rec_hata_maks=0.0005407 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s102 mek_kanca_rec_hata_maks=0.0005242 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s102 mek_kanca_rec_hata_maks=0.0005333 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s102 mek_kanca_rec_hata_maks=0.0005338 ∈ [0.0,0.05] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s101 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s101 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s101 mek_head_lr_orani_hata=1.776e-16 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s101 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s101 mek_head_lr_orani_hata=1.776e-16 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s101 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s101 mek_head_lr_orani_hata=1.776e-16 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s102 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s102 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s102 mek_head_lr_orani_hata=1.776e-16 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s102 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s102 mek_head_lr_orani_hata=1.776e-16 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s102 mek_head_lr_orani_hata=0 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s102 mek_head_lr_orani_hata=1.776e-16 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s101 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s101 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s101 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s101 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s101 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s101 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s101 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s102 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s102 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s102 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s102 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s102 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s102 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s102 mek_adim_tutarli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s101 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s101 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s101 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s101 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s101 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s101 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s101 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s102 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s102 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s102 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s102 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s102 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s102 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s102 mek_olcum_sonlu=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s101 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s101 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s101 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s101 mek_olcum_sayisi=174 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s101 mek_olcum_sayisi=174 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s101 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s101 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_c10/s102 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_c100/s102 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_RC_c100/s102 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_tiny/s102 mek_olcum_sayisi=174 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_RC_tiny/s102 mek_olcum_sayisi=174 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_B0_tinyES/s102 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | ikincil_aralik | MEK_RC_tinyES/s102 mek_olcum_sayisi=87 ∈ [85,176] |
| 🟢 OK | min_kosum | 14 başarılı koşum (en az 14) |

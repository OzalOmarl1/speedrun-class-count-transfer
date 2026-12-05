# Beklenti Kapısı — kuyruk `k4-tur2` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-19 22:29* · metrik `val_acc` (max) · beklenti: `k4-tur2.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_ab94_surukleme | 1 | 0.692 | 0.692 | 88.6 |
| H05_hl10_surukleme | 1 | 0.721 | 0.721 | 86.8 |
| H08_lr2x | 2 | 0.6976 | 0.701, 0.6942 | 86.6 |
| H02_ls0p714 | 2 | 0.6703 | 0.6678, 0.6728 | 86.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🔴 İHLAL | mekanik | 2 koşum rc≠0: 20261019-222158_H05b_hl80_s900(rc=95), 20261019-222848_H05b_hl80_s901(rc=95) |
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.721 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H08_lr2x: ort 0.6976 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H02_ls0p714: ort 0.6703 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.721 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H08_lr2x: ort 0.6976 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H02_ls0p714: ort 0.6703 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.721 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H08_lr2x: ort 0.6976 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H02_ls0p714: ort 0.6703 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | farkli_seedler_farkli | H08_lr2x: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H02_ls0p714: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | B0_ab94_surukleme/s900 egitim_sure_sn=52.87 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H05_hl10_surukleme/s900 egitim_sure_sn=52.88 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s900 egitim_sure_sn=52.67 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p714/s900 egitim_sure_sn=52.7 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s901 egitim_sure_sn=52.69 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p714/s901 egitim_sure_sn=52.66 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | B0_ab94_surukleme/s900 val_acc=0.692 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H05_hl10_surukleme/s900 val_acc=0.721 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s900 val_acc=0.701 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H02_ls0p714/s900 val_acc=0.6678 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s901 val_acc=0.6942 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H02_ls0p714/s901 val_acc=0.6728 ∈ [0.0,0.74] |
| 🟢 OK | aralik | H08_lr2x: ort 0.6976 ∈ [0.0, 0.714] (H08 kartı 'görülmemiş': Δ ≥ +2.0 pp vs B0_ab94 (tur 1 ön-uçuş s900/901 = 0.692/0.696, ort 0.694; karşı kol yeniden koşulmaz) → İNCELE (kart eşiği DEĞİŞMEZ; kütüphane A1 × 2)) |
| 🟢 OK | aralik | H02_ls0p714: ort 0.6703 ∈ [0.0, 0.706] (H02 kartı 'görülmemiş': Δ ≥ +1.2 pp vs B0_ab94 (tur 1 ön-uçuş s900/901 = 0.692/0.696, ort 0.694; karşı kol yeniden koşulmaz) → İNCELE (Müller 2019 +0.6 × 2)) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.677, 0.707] (SÜRÜKLENME (TUR2-PLAN §2 a2'; H05b kartı bütçe satırı, H08 kartı tur 2 notu 5): B0_ab94 s900 tekrarı |acc − 0.692| ≤ 0.006 (≈2σ_run; tur 1 karşı kolları ile eşleştirme geçerli mi). Aşılırsa DUR + şef teşhisi. NOT: aynı-seed GPU tekrarları k4-tur1→v2'de B0 0.6920→0.6872, H05_hl10 0.7210→0.7156 verdi (nondeterminizm ≈0.5 pp) → yanlış alarm riski var | ŞEF REVİZYONU (koşum öncesi, 2026-10-19 22:2x): bant ±0.006 → ±0.015. Gerekçe: aynı seed GPU tekrarı tur 1'de 0.5 pp oynadı (B0 s900 0.6920→0.6872; H05_hl10 s900 0.7210→0.7156; cudnn.benchmark nondeterminizmi) → tek-koşum fark sd ≈ √2·0.355 = 0.50 pp; ±0.006 ≈%23 yanlış durdurma/kontrol. ±1.5 pp ≈ 3σ: gerçek sürüklenme/kod hatasını yakalar, gürültüde durmaz.) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.721 ∈ [0.706, 0.736] (SÜRÜKLENME (TUR2-PLAN §2 a2'; H05b kartı bütçe satırı, H08 kartı tur 2 notu 5): H05_hl10 s900 tekrarı |acc − 0.721| ≤ 0.006 (≈2σ_run; tur 1 karşı kolları ile eşleştirme geçerli mi). Aşılırsa DUR + şef teşhisi. NOT: aynı-seed GPU tekrarları k4-tur1→v2'de B0 0.6920→0.6872, H05_hl10 0.7210→0.7156 verdi (nondeterminizm ≈0.5 pp) → yanlış alarm riski var | ŞEF REVİZYONU (koşum öncesi, 2026-10-19 22:2x): bant ±0.006 → ±0.015. Gerekçe: aynı seed GPU tekrarı tur 1'de 0.5 pp oynadı (B0 s900 0.6920→0.6872; H05_hl10 s900 0.7210→0.7156; cudnn.benchmark nondeterminizmi) → tek-koşum fark sd ≈ √2·0.355 = 0.50 pp; ±0.006 ≈%23 yanlış durdurma/kontrol. ±1.5 pp ≈ 3σ: gerçek sürüklenme/kod hatasını yakalar, gürültüde durmaz.) |
| 🟡 UYARI | min_kosum | 6 başarılı koşum (en az 8) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).

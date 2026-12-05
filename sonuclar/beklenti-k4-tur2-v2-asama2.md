# Beklenti Kapısı — kuyruk `k4-tur2-v2` aşama 2 → **GEÇTİ**
*2026-10-19 22:43* · metrik `val_acc` (max) · beklenti: `k4-tur2-v2.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_ab94_surukleme | 1 | 0.692 | 0.692 | 85.9 |
| H05_hl10_surukleme | 1 | 0.721 | 0.721 | 86.3 |
| H05b_hl40 | 2 | 0.6914 | 0.6944, 0.6884 | 86.5 |
| H08_lr2x | 2 | 0.6976 | 0.701, 0.6942 | 87.0 |
| H02_ls0p714 | 2 | 0.6703 | 0.6678, 0.6728 | 86.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.721 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05b_hl40: ort 0.6914 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H08_lr2x: ort 0.6976 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H02_ls0p714: ort 0.6703 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.721 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05b_hl40: ort 0.6914 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H08_lr2x: ort 0.6976 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H02_ls0p714: ort 0.6703 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.721 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05b_hl40: ort 0.6914 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H08_lr2x: ort 0.6976 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H02_ls0p714: ort 0.6703 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | farkli_seedler_farkli | H05b_hl40: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H08_lr2x: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H02_ls0p714: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | B0_ab94_surukleme/s900 egitim_sure_sn=52.61 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H05_hl10_surukleme/s900 egitim_sure_sn=52.83 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H05b_hl40/s900 egitim_sure_sn=52.81 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s900 egitim_sure_sn=52.8 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p714/s900 egitim_sure_sn=53.13 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s901 egitim_sure_sn=53.03 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p714/s901 egitim_sure_sn=52.67 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H05b_hl40/s901 egitim_sure_sn=53.4 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | B0_ab94_surukleme/s900 val_acc=0.692 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H05_hl10_surukleme/s900 val_acc=0.721 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H05b_hl40/s900 val_acc=0.6944 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s900 val_acc=0.701 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H02_ls0p714/s900 val_acc=0.6678 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s901 val_acc=0.6942 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H02_ls0p714/s901 val_acc=0.6728 ∈ [0.0,0.74] |
| 🟢 OK | ikincil_aralik | H05b_hl40/s901 val_acc=0.6884 ∈ [0.0,0.74] |
| 🟢 OK | aralik | H05b_hl40: ort 0.6914 ∈ [0.0, 0.7393] (H05b kartı 'görülmemiş': D̄ ≥ +2.0 pp vs H05_hl10 (tur 1 ön-uçuş s900/901 = 0.721/0.7176, ort 0.7193; karşı kol yeniden koşulmaz) → İNCELE, DURDURUCU — eşik ölçülmüş H05 eğrisinden türetildi (10→80 son eğim 0.43 pp/katlanma × 3 × 1.5 = 1.94 ≈ 2.0); tetiklenirse beklenti-ihlali.md 5 hipotezli denetim) |
| 🟢 OK | aralik | H08_lr2x: ort 0.6976 ∈ [0.0, 0.714] (H08 kartı 'görülmemiş': Δ ≥ +2.0 pp vs B0_ab94 (tur 1 ön-uçuş s900/901 = 0.692/0.696, ort 0.694; karşı kol yeniden koşulmaz) → İNCELE (kart eşiği DEĞİŞMEZ; kütüphane A1 × 2)) |
| 🟢 OK | aralik | H02_ls0p714: ort 0.6703 ∈ [0.0, 0.706] (H02 kartı 'görülmemiş': Δ ≥ +1.2 pp vs B0_ab94 (tur 1 ön-uçuş s900/901 = 0.692/0.696, ort 0.694; karşı kol yeniden koşulmaz) → İNCELE (Müller 2019 +0.6 × 2)) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.677, 0.707] (SÜRÜKLENME (TUR2-PLAN §2 a2'; H05b kartı bütçe satırı, H08 kartı tur 2 notu 5): B0_ab94 s900 tekrarı |acc − 0.692| ≤ 0.006 (≈2σ_run; tur 1 karşı kolları ile eşleştirme geçerli mi). Aşılırsa DUR + şef teşhisi. NOT: aynı-seed GPU tekrarları k4-tur1→v2'de B0 0.6920→0.6872, H05_hl10 0.7210→0.7156 verdi (nondeterminizm ≈0.5 pp) → yanlış alarm riski var | ŞEF REVİZYONU (k4-tur2 ile aynı, koşum öncesi): ±0.006 → ±0.015 (aynı seed GPU tekrarı tur 1'de 0.5 pp; ±1.5 pp ≈ 3σ).) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.721 ∈ [0.706, 0.736] (SÜRÜKLENME (TUR2-PLAN §2 a2'; H05b kartı bütçe satırı, H08 kartı tur 2 notu 5): H05_hl10 s900 tekrarı |acc − 0.721| ≤ 0.006 (≈2σ_run; tur 1 karşı kolları ile eşleştirme geçerli mi). Aşılırsa DUR + şef teşhisi. NOT: aynı-seed GPU tekrarları k4-tur1→v2'de B0 0.6920→0.6872, H05_hl10 0.7210→0.7156 verdi (nondeterminizm ≈0.5 pp) → yanlış alarm riski var | ŞEF REVİZYONU (k4-tur2 ile aynı, koşum öncesi): ±0.006 → ±0.015 (aynı seed GPU tekrarı tur 1'de 0.5 pp; ±1.5 pp ≈ 3σ).) |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |

# Beklenti Kapısı — kuyruk `k4-tur4` aşama 2 → **GEÇTİ**
*2026-10-25 03:38* · metrik `val_acc` (max) · beklenti: `k4-tur4.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_ab94_surukleme | 1 | 0.692 | 0.692 | 89.8 |
| H05_hl10_surukleme | 1 | 0.7206 | 0.7206 | 86.5 |
| H11_A_g1 | 2 | 0.6777 | 0.6838, 0.6716 | 96.0 |
| H11_B_g1 | 2 | 0.7233 | 0.7248, 0.7218 | 87.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.7206 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H11_A_g1: ort 0.6777 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H11_B_g1: ort 0.7233 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.7206 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H11_A_g1: ort 0.6777 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H11_B_g1: ort 0.7233 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.7206 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H11_A_g1: ort 0.6777 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H11_B_g1: ort 0.7233 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | ikincil_aralik | B0_ab94_surukleme/s900 val_acc=0.692 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | H05_hl10_surukleme/s900 val_acc=0.7206 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | H11_A_g1/s900 val_acc=0.6838 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | H11_B_g1/s900 val_acc=0.7248 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | H11_B_g1/s901 val_acc=0.7218 ∈ [0.0,0.793] |
| 🟢 OK | ikincil_aralik | H11_A_g1/s901 val_acc=0.6716 ∈ [0.0,0.793] |
| 🟢 OK | farkli_seedler_farkli | H11_A_g1: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H11_B_g1: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | B0_ab94_surukleme/s900 egitim_sure_sn=53.01 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H05_hl10_surukleme/s900 egitim_sure_sn=53.11 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H11_A_g1/s900 egitim_sure_sn=52.78 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H11_B_g1/s900 egitim_sure_sn=52.74 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H11_B_g1/s901 egitim_sure_sn=52.77 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H11_A_g1/s901 egitim_sure_sn=52.87 ∈ [49.799,55.041] |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.677, 0.707] (SÜRÜKLENME (TUR4-PLAN §1 a2; tur 2/3 deseni): B0_ab94 s900 tekrarı |acc − 0.692| ≤ 0.006 (≈2σ_run; tur 1 karşı kolları ile eşleştirme geçerli mi). Aşılırsa DUR + şef teşhisi. NOT: aynı-seed GPU tekrarları k4-tur1→v2'de B0 0.6920→0.6872, H05_hl10 0.7210→0.7156 verdi (nondeterminizm ≈0.5 pp) → yanlış alarm riski var | ŞEF REVİZYONU (koşum öncesi, 2026-10-19 22:2x): bant ±0.006 → ±0.015. Gerekçe: aynı seed GPU tekrarı tur 1'de 0.5 pp oynadı (B0 s900 0.6920→0.6872; H05_hl10 s900 0.7210→0.7156; cudnn.benchmark nondeterminizmi) → tek-koşum fark sd ≈ √2·0.355 = 0.50 pp; ±0.006 ≈%23 yanlış durdurma/kontrol. ±1.5 pp ≈ 3σ: gerçek sürüklenme/kod hatasını yakalar, gürültüde durmaz.) |
| 🟢 OK | aralik | H05_hl10_surukleme: ort 0.7206 ∈ [0.706, 0.736] (SÜRÜKLENME (TUR4-PLAN §1 a2; tur 2 deseni): H05_hl10 s900 tekrarı |acc − 0.721| ≤ 0.006 (≈2σ_run; tur 1 karşı kolları ile eşleştirme geçerli mi). Aşılırsa DUR + şef teşhisi. NOT: aynı-seed GPU tekrarları k4-tur1→v2'de B0 0.6920→0.6872, H05_hl10 0.7210→0.7156 verdi (nondeterminizm ≈0.5 pp) → yanlış alarm riski var | ŞEF REVİZYONU (koşum öncesi, 2026-10-19 22:2x): bant ±0.006 → ±0.015. Gerekçe: aynı seed GPU tekrarı tur 1'de 0.5 pp oynadı (B0 s900 0.6920→0.6872; H05_hl10 s900 0.7210→0.7156; cudnn.benchmark nondeterminizmi) → tek-koşum fark sd ≈ √2·0.355 = 0.50 pp; ±0.006 ≈%23 yanlış durdurma/kontrol. ±1.5 pp ≈ 3σ: gerçek sürüklenme/kod hatasını yakalar, gürültüde durmaz.) |
| 🟢 OK | aralik | H11_B_g1: ort 0.7233 ∈ [0.0, 0.748] (TUR4-PLAN §1 / H11 kartı 'görülmemiş' (B: r ≥ 0.178 ≈ T_94'te +5.4 pp): ön-uçuş ort ≤ tur 1 B0 ön-uçuş ort 0.694 (s900/901 = 0.692/0.696) + 5.4 pp = 0.748 → İNCELE, DURDURUCU) |
| 🟢 OK | aralik | H11_B_g1: ort 0.7233 ∈ [0.7069, 1.0] (E (M8): H11 kartı 'B vs B0 vekili @T_94 risk-düzeltilmiş alt +2.0 pp' (nominal [+2.41, +3.62]) → ön-uçuş ort ≥ tur 1 B0 ön-uçuş ort 0.694 + 0.020 − 2·SE(n=2) 0.0071 (σ_d 0.50 pp, hata-analizi §5); ebeveyn bu aşamada yeniden koşmaz (yalnız s900 sürüklenme). Ters/çok zayıf → DUR (etkileşim (i)/(ii) teşhisi)) |
| 🟢 OK | aralik | H11_A_g1: ort 0.6777 ∈ [0.0, 0.7763] (H11 kartı 'görülmemiş' (A: r ≥ 0.27 ≈ T_94'te +8.2 pp): ön-uçuş ort ≤ tur 1 B0 ön-uçuş ort 0.694 + 0.27·0.3048 = 0.7763 → İNCELE. Yön kuralı YOK (TUR4-PLAN §1: A@T kaybetmesi öngörülüyor; P = süre bandı)) |
| 🟢 OK | min_kosum | 6 başarılı koşum (en az 6) |

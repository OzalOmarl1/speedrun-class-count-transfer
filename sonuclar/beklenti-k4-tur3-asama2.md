# Beklenti Kapısı — kuyruk `k4-tur3` aşama 2 → **GEÇTİ**
*2026-10-20 01:10* · metrik `val_acc` (max) · beklenti: `k4-tur3.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_ab94_surukleme | 1 | 0.692 | 0.692 | 80.5 |
| H06_cut8 | 2 | 0.6735 | 0.671, 0.676 | 86.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H06_cut8: ort 0.6735 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H06_cut8: ort 0.6735 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H06_cut8: ort 0.6735 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | farkli_seedler_farkli | H06_cut8: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | B0_ab94_surukleme/s900 egitim_sure_sn=53.03 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H06_cut8/s900 egitim_sure_sn=52.99 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H06_cut8/s901 egitim_sure_sn=52.99 ∈ [49.799,55.041] |
| 🟢 OK | aralik | B0_ab94_surukleme: ort 0.692 ∈ [0.677, 0.707] (SÜRÜKLENME (tur 3, tur 2 deseni: TUR2-PLAN §2 a2'): B0_ab94 s900 tekrarı |acc − 0.692| ≤ 0.006 (≈2σ_run; tur 1 karşı kolları ile eşleştirme geçerli mi). Aşılırsa DUR + şef teşhisi. NOT: aynı-seed GPU tekrarları k4-tur1→v2'de B0 0.6920→0.6872, H05_hl10 0.7210→0.7156 verdi (nondeterminizm ≈0.5 pp) → yanlış alarm riski var | ŞEF REVİZYONU (koşum öncesi, 2026-10-19 22:2x): bant ±0.006 → ±0.015. Gerekçe: aynı seed GPU tekrarı tur 1'de 0.5 pp oynadı (B0 s900 0.6920→0.6872; H05_hl10 s900 0.7210→0.7156; cudnn.benchmark nondeterminizmi) → tek-koşum fark sd ≈ √2·0.355 = 0.50 pp; ±0.006 ≈%23 yanlış durdurma/kontrol. ±1.5 pp ≈ 3σ: gerçek sürüklenme/kod hatasını yakalar, gürültüde durmaz.) |
| 🟢 OK | aralik | H06_cut8: ort 0.6735 ∈ [0.0, 0.704] (H06 kartı 'görülmemiş': Δ ≥ +1.0 pp (CIFAR-100 cutout literatür kazancı ~+0.5 × 2) → İNCELE (tur 1 B0 ön-uçuş s900/901 = 0.692/0.696, ort 0.694)) |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |

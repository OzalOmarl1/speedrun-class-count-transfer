# Beklenti Kapısı — kuyruk `k4-tur1` aşama 3 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-19 12:36* · metrik `val_acc` (max) · beklenti: `k4-tur1.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_ab94 | 2 | 0.694 | 0.692, 0.696 | 87.2 |
| H09_b512_T94 | 2 | 0.7018 | 0.6994, 0.7042 | 87.2 |
| H05_hl10 | 2 | 0.7193 | 0.721, 0.7176 | 86.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | B0_ab94: ort 0.694 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H09_b512_T94: ort 0.7018 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl10: ort 0.7193 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | B0_ab94: ort 0.694 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H09_b512_T94: ort 0.7018 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl10: ort 0.7193 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | B0_ab94: ort 0.694 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H09_b512_T94: ort 0.7018 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05_hl10: ort 0.7193 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | farkli_seedler_farkli | B0_ab94: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H09_b512_T94: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05_hl10: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | B0_ab94: ort 0.694 ∈ [0.6848, 0.7048] (ÇIPA: K3 B0_ab94 CIFAR-100 val 0.6948 ± 0.0019 (n=5, k3-b0, orkestrasyon_durumu 2026-10-18 23:27); havuzlanmış σ_run 0.355 pp (hata-analizi §5) → 2-seed ortalaması için SE ≈ 0.26 pp, bant ±1.0 pp ≈ ±4·SE (k3-rep94 SARI bandı gibi 4σ). --isinma-birak doğruluğu değiştirmez (K3-KAL-TESHIS T01; B0_ab95v2 4/5 seed bit-aynı)) |
| 🟢 OK | ikincil_aralik | B0_ab94/s900 egitim_sure_sn=53.23 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s900 egitim_sure_sn=52.78 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H05_hl10/s900 egitim_sure_sn=53.06 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s901 egitim_sure_sn=52.67 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H05_hl10/s901 egitim_sure_sn=53.01 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | B0_ab94/s901 egitim_sure_sn=53.31 ∈ [49.799,55.041] |
| 🟢 OK | yon_vs | H09_b512_T94 vs B0_ab94: yönlü fark +0.0078, beklenen + (en az -0.0041) |
| 🟢 OK | tavan | H09_b512_T94 vs B0_ab94: kazanç +0.0078 ≤ tavan 0.06  |
| 🔴 İHLAL | tavan | H05_hl10 vs B0_ab94: kazanç +0.0253 > tavan 0.02 → LİTERATÜRDE GÖRÜLMEMİŞ KADAR İYİ: sızıntı/protokol/rakip bozulması soruşturması |
| 🟢 OK | min_kosum | 6 başarılı koşum (en az 6) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).

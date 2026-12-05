# Beklenti Kapısı — kuyruk `k4-tur1-v2` aşama 4 → **GEÇTİ**
*2026-10-19 13:08* · metrik `val_acc` (max) · beklenti: `k4-tur1-v2.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H03_ep2x | 2 | 0.7222 | 0.7238, 0.7206 | 143.2 |
| H03_ep3x | 2 | 0.7243 | 0.7248, 0.7238 | 196.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | H03_ep2x: ort 0.7222 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H03_ep3x: ort 0.7243 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H03_ep2x: ort 0.7222 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H03_ep3x: ort 0.7243 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H03_ep2x: ort 0.7222 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H03_ep3x: ort 0.7243 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | farkli_seedler_farkli | H03_ep2x: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H03_ep3x: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | H03_ep2x/s900 egitim_sure_sn=104.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s900 egitim_sure_sn=157 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s901 egitim_sure_sn=157.2 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s901 egitim_sure_sn=104.9 ∈ [1,600] |
| 🟢 OK | aralik | H03_ep2x: ort 0.7222 ∈ [0.6941, 0.7948] (E (M8) + tavan, K3 çıpasına göre: alt = 0.6948 + 0.64 pp (H03 kartı Δ_2× alt ucu, airbench Tablo 4) − 2·SE 0.0071; ust = 0.6948 + 10 pp (H03 kartı 'görülmemiş kadar iyi': Δ(2× vs 1×) ≥ +10 pp (Arazo 2021 T6 +6.68'in 1.5 katı) → İNCELE)) |
| 🟢 OK | aralik | H03_ep3x: ort 0.7243 ∈ [0.6941, 1.0] (E (M8), K3 çıpasına göre: 3× ≥ 2×'in alt ucu (0.6948 + 0.64 pp − 2·SE); üst sınır genel İNCELE 0.793 (H03 kartında 3× için ayrı Δ tavanı yok)) |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |

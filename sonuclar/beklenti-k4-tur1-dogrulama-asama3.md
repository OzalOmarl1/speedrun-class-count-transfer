# Beklenti Kapısı — kuyruk `k4-tur1-dogrulama` aşama 3 → **GEÇTİ**
*2026-10-19 18:06* · metrik `val_acc` (max) · beklenti: `k4-tur1-dogrulama.beklenti.json` · 30 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H05_hl10 | 15 | 0.7193 | 0.7178, 0.722, 0.723, 0.7164, 0.7226, 0.7236, 0.7172, 0.72, 0.7202, 0.7192, 0.7174, 0.7166, 0.7202, 0.72, 0.7136 | 86.8 |
| H09_b512_ep9p9 | 15 | 0.6992 | 0.697, 0.698, 0.6972, 0.7062, 0.6988, 0.6954, 0.702, 0.6984, 0.704, 0.6954, 0.7038, 0.7016, 0.6988, 0.6984, 0.6926 | 78.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | H05_hl10: ort 0.7193 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H09_b512_ep9p9: ort 0.6992 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl10: ort 0.7193 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H09_b512_ep9p9: ort 0.6992 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl10: ort 0.7193 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H09_b512_ep9p9: ort 0.6992 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | farkli_seedler_farkli | H05_hl10: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H09_b512_ep9p9: seed'ler farklı |
| 🟢 OK | ikincil_aralik | H05_hl10/s200 egitim_sure_sn=52.53 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s200 egitim_sure_sn=48.76 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s201 egitim_sure_sn=48.72 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s201 egitim_sure_sn=52.49 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s202 egitim_sure_sn=52.68 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s202 egitim_sure_sn=48.64 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s203 egitim_sure_sn=48.67 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s203 egitim_sure_sn=52.49 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s204 egitim_sure_sn=52.58 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s204 egitim_sure_sn=48.72 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s205 egitim_sure_sn=48.98 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s205 egitim_sure_sn=52.6 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s206 egitim_sure_sn=52.55 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s206 egitim_sure_sn=48.7 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s207 egitim_sure_sn=48.71 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s207 egitim_sure_sn=52.55 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s208 egitim_sure_sn=52.53 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s208 egitim_sure_sn=48.63 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s209 egitim_sure_sn=49.11 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s209 egitim_sure_sn=52.73 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s210 egitim_sure_sn=53.31 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s210 egitim_sure_sn=49.43 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s211 egitim_sure_sn=49.21 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s211 egitim_sure_sn=52.84 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s212 egitim_sure_sn=53.66 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s212 egitim_sure_sn=50.33 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s213 egitim_sure_sn=50.83 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s213 egitim_sure_sn=53.27 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s214 egitim_sure_sn=52.94 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_ep9p9/s214 egitim_sure_sn=48.92 ∈ [1,600] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 30 başarılı koşum (en az 30) |

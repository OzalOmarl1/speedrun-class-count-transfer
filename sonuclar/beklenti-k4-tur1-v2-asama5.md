# Beklenti Kapısı — kuyruk `k4-tur1-v2` aşama 5 → **GEÇTİ**
*2026-10-19 17:21* · metrik `val_acc` (max) · beklenti: `k4-tur1-v2.beklenti.json` · 140 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_ab94 | 20 | 0.6955 | 0.699, 0.6954, 0.6954, 0.702, 0.6914, 0.6984, 0.6972, 0.6908, 0.6952, 0.6928, 0.6996, 0.6958, 0.6942, 0.6976, 0.6934, 0.6934, 0.6964, 0.6966, 0.6928, 0.6936 | 88.7 |
| H09_b512_T94 | 20 | 0.7023 | 0.7014, 0.7078, 0.7014, 0.7016, 0.6926, 0.703, 0.6982, 0.699, 0.7028, 0.7032, 0.6998, 0.7106, 0.7044, 0.7058, 0.703, 0.6986, 0.7036, 0.7032, 0.7016, 0.704 | 89.4 |
| H05_hl0p25 | 5 | 0.6375 | 0.633, 0.6378, 0.6458, 0.6346, 0.6364 | 96.4 |
| H05_hl0p5 | 5 | 0.6727 | 0.6792, 0.6658, 0.673, 0.6762, 0.6694 | 95.6 |
| H05_hl2 | 5 | 0.708 | 0.7086, 0.7076, 0.713, 0.7102, 0.7004 | 95.9 |
| H05_hl4 | 5 | 0.7141 | 0.7094, 0.715, 0.7162, 0.7172, 0.7128 | 96.5 |
| H05_hl10 | 5 | 0.7198 | 0.7214, 0.7144, 0.7204, 0.7216, 0.7212 | 94.1 |
| H03_ep0p5x | 15 | 0.6147 | 0.6124, 0.6162, 0.6064, 0.6156, 0.6158, 0.6212, 0.6178, 0.6138, 0.6158, 0.6112, 0.6158, 0.6218, 0.61, 0.6168, 0.6092 | 61.2 |
| H03_ep0p75x | 15 | 0.669 | 0.6666, 0.668, 0.6622, 0.668, 0.6698, 0.6746, 0.6718, 0.6674, 0.675, 0.667, 0.6702, 0.668, 0.6692, 0.6678, 0.669 | 72.8 |
| H03_ep1p5x | 15 | 0.7148 | 0.7196, 0.7112, 0.7196, 0.711, 0.7174, 0.714, 0.7136, 0.7158, 0.7108, 0.7128, 0.717, 0.7174, 0.718, 0.7112, 0.7132 | 112.9 |
| H03_ep2x | 15 | 0.7252 | 0.7248, 0.7224, 0.7308, 0.7256, 0.7222, 0.73, 0.7242, 0.7216, 0.728, 0.723, 0.7258, 0.7268, 0.7266, 0.7204, 0.7258 | 141.4 |
| H03_ep3x | 15 | 0.7285 | 0.7248, 0.7268, 0.7284, 0.725, 0.7312, 0.7336, 0.7276, 0.7292, 0.7316, 0.7216, 0.7314, 0.7292, 0.7274, 0.7306, 0.7286 | 190.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | B0_ab94: ort 0.6955 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H09_b512_T94: ort 0.7023 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl0p25: ort 0.6375 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl0p5: ort 0.6727 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl2: ort 0.708 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl4: ort 0.7141 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H05_hl10: ort 0.7198 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H03_ep0p5x: ort 0.6147 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H03_ep0p75x: ort 0.669 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H03_ep1p5x: ort 0.7148 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H03_ep2x: ort 0.7252 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H03_ep3x: ort 0.7285 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | B0_ab94: ort 0.6955 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H09_b512_T94: ort 0.7023 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl0p25: ort 0.6375 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl0p5: ort 0.6727 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl2: ort 0.708 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl4: ort 0.7141 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H05_hl10: ort 0.7198 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H03_ep0p5x: ort 0.6147 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H03_ep0p75x: ort 0.669 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H03_ep1p5x: ort 0.7148 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H03_ep2x: ort 0.7252 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H03_ep3x: ort 0.7285 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | B0_ab94: ort 0.6955 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H09_b512_T94: ort 0.7023 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05_hl0p25: ort 0.6375 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05_hl0p5: ort 0.6727 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05_hl2: ort 0.708 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05_hl4: ort 0.7141 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H05_hl10: ort 0.7198 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H03_ep0p5x: ort 0.6147 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H03_ep0p75x: ort 0.669 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H03_ep1p5x: ort 0.7148 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H03_ep2x: ort 0.7252 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H03_ep3x: ort 0.7285 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | farkli_seedler_farkli | B0_ab94: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H09_b512_T94: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05_hl0p25: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05_hl0p5: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05_hl2: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05_hl4: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H05_hl10: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H03_ep0p5x: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H03_ep0p75x: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H03_ep1p5x: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H03_ep2x: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H03_ep3x: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | B0_ab94/s100 egitim_sure_sn=53.07 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s100 egitim_sure_sn=52.63 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p25/s100 egitim_sure_sn=52.95 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p5/s100 egitim_sure_sn=52.93 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl2/s100 egitim_sure_sn=53.03 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl4/s100 egitim_sure_sn=53.19 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s100 egitim_sure_sn=53.02 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s101 egitim_sure_sn=52.61 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p25/s101 egitim_sure_sn=52.94 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p5/s101 egitim_sure_sn=52.97 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl2/s101 egitim_sure_sn=53.14 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl4/s101 egitim_sure_sn=53.09 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s101 egitim_sure_sn=53.12 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s101 egitim_sure_sn=52.93 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p25/s102 egitim_sure_sn=52.94 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p5/s102 egitim_sure_sn=52.98 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl2/s102 egitim_sure_sn=53.1 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl4/s102 egitim_sure_sn=52.99 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s102 egitim_sure_sn=52.96 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s102 egitim_sure_sn=52.93 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s102 egitim_sure_sn=52.58 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p5/s103 egitim_sure_sn=52.95 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl2/s103 egitim_sure_sn=53.17 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl4/s103 egitim_sure_sn=52.95 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s103 egitim_sure_sn=53.13 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s103 egitim_sure_sn=52.91 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s103 egitim_sure_sn=52.52 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p25/s103 egitim_sure_sn=53 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl2/s104 egitim_sure_sn=53.09 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl4/s104 egitim_sure_sn=52.97 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl10/s104 egitim_sure_sn=52.97 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s104 egitim_sure_sn=52.96 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s104 egitim_sure_sn=52.57 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p25/s104 egitim_sure_sn=53.15 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H05_hl0p5/s104 egitim_sure_sn=52.96 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s200 egitim_sure_sn=52.92 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s200 egitim_sure_sn=52.57 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s200 egitim_sure_sn=26.96 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s200 egitim_sure_sn=40.01 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s200 egitim_sure_sn=78.88 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s200 egitim_sure_sn=104.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s200 egitim_sure_sn=156.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s201 egitim_sure_sn=52.69 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s201 egitim_sure_sn=26.92 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s201 egitim_sure_sn=40.03 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s201 egitim_sure_sn=78.77 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s201 egitim_sure_sn=104.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s201 egitim_sure_sn=156.7 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s201 egitim_sure_sn=52.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s202 egitim_sure_sn=26.97 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s202 egitim_sure_sn=40.06 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s202 egitim_sure_sn=78.85 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s202 egitim_sure_sn=104.8 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s202 egitim_sure_sn=156.8 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s202 egitim_sure_sn=52.89 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s202 egitim_sure_sn=52.74 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s203 egitim_sure_sn=40.03 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s203 egitim_sure_sn=78.86 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s203 egitim_sure_sn=105 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s203 egitim_sure_sn=156.8 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s203 egitim_sure_sn=52.92 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s203 egitim_sure_sn=52.68 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s203 egitim_sure_sn=26.92 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s204 egitim_sure_sn=78.91 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s204 egitim_sure_sn=104.8 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s204 egitim_sure_sn=156.8 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s204 egitim_sure_sn=52.93 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s204 egitim_sure_sn=52.65 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s204 egitim_sure_sn=26.94 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s204 egitim_sure_sn=39.99 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s205 egitim_sure_sn=104.8 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s205 egitim_sure_sn=156.8 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s205 egitim_sure_sn=52.91 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s205 egitim_sure_sn=52.6 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s205 egitim_sure_sn=26.89 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s205 egitim_sure_sn=39.98 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s205 egitim_sure_sn=78.8 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s206 egitim_sure_sn=156.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s206 egitim_sure_sn=52.82 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s206 egitim_sure_sn=52.67 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s206 egitim_sure_sn=26.91 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s206 egitim_sure_sn=39.95 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s206 egitim_sure_sn=78.83 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s206 egitim_sure_sn=104.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s207 egitim_sure_sn=54.24 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s207 egitim_sure_sn=52.65 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s207 egitim_sure_sn=26.74 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s207 egitim_sure_sn=39.67 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s207 egitim_sure_sn=78.28 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s207 egitim_sure_sn=105.4 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s207 egitim_sure_sn=155.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s208 egitim_sure_sn=52.37 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s208 egitim_sure_sn=26.73 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s208 egitim_sure_sn=39.7 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s208 egitim_sure_sn=78.3 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s208 egitim_sure_sn=104 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s208 egitim_sure_sn=155.6 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s208 egitim_sure_sn=52.66 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s209 egitim_sure_sn=26.75 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s209 egitim_sure_sn=39.71 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s209 egitim_sure_sn=78.24 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s209 egitim_sure_sn=104 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s209 egitim_sure_sn=155.6 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s209 egitim_sure_sn=52.59 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s209 egitim_sure_sn=52.37 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s210 egitim_sure_sn=39.72 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s210 egitim_sure_sn=78.37 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s210 egitim_sure_sn=104.2 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s210 egitim_sure_sn=155.9 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s210 egitim_sure_sn=52.58 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s210 egitim_sure_sn=52.29 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s210 egitim_sure_sn=26.75 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s211 egitim_sure_sn=78.32 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s211 egitim_sure_sn=104.2 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s211 egitim_sure_sn=155.7 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s211 egitim_sure_sn=52.54 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s211 egitim_sure_sn=52.41 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s211 egitim_sure_sn=26.75 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s211 egitim_sure_sn=39.67 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s212 egitim_sure_sn=104.7 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s212 egitim_sure_sn=155.8 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s212 egitim_sure_sn=52.48 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s212 egitim_sure_sn=52.29 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s212 egitim_sure_sn=26.73 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s212 egitim_sure_sn=39.67 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s212 egitim_sure_sn=78.34 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s213 egitim_sure_sn=155.6 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s213 egitim_sure_sn=52.48 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s213 egitim_sure_sn=52.4 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s213 egitim_sure_sn=26.78 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s213 egitim_sure_sn=39.73 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s213 egitim_sure_sn=78.33 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s213 egitim_sure_sn=104.1 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | B0_ab94/s214 egitim_sure_sn=52.82 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H09_b512_T94/s214 egitim_sure_sn=52.19 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p5x/s214 egitim_sure_sn=26.78 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep0p75x/s214 egitim_sure_sn=39.73 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep1p5x/s214 egitim_sure_sn=78.38 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep2x/s214 egitim_sure_sn=104.2 ∈ [1,600] |
| 🟢 OK | ikincil_aralik | H03_ep3x/s214 egitim_sure_sn=155.8 ∈ [1,600] |
| 🟢 OK | aralik | B0_ab94: ort 0.6955 ∈ [0.6848, 0.7048] (ÇIPA: K3 B0_ab94 CIFAR-100 val 0.6948 ± 0.0019 (n=5, k3-b0, orkestrasyon_durumu 2026-10-18 23:27); havuzlanmış σ_run 0.355 pp (hata-analizi §5) → 2-seed ortalaması için SE ≈ 0.26 pp, bant ±1.0 pp ≈ ±4·SE (k3-rep94 SARI bandı gibi 4σ). --isinma-birak doğruluğu değiştirmez (K3-KAL-TESHIS T01; B0_ab95v2 4/5 seed bit-aynı) (n=20'de aynı bant: kaba çıpa, karar değil)) |
| 🟢 OK | tavan | H09_b512_T94 vs B0_ab94: kazanç +0.00673 ≤ tavan 0.06  |
| 🟢 OK | tavan | H03_ep2x vs B0_ab94: kazanç +0.02965 ≤ tavan 0.1  |
| 🟢 OK | min_kosum | 140 başarılı koşum (en az 140) |

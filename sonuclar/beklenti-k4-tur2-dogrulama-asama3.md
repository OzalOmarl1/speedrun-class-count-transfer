# Beklenti Kapısı — kuyruk `k4-tur2-dogrulama` aşama 3 → **GEÇTİ**
*2026-10-20 00:59* · metrik `val_acc` (max) · beklenti: `k4-tur2-dogrulama.beklenti.json` · 30 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H08_lr2x | 15 | 0.7006 | 0.705, 0.7034, 0.6976, 0.7004, 0.7016, 0.7002, 0.6978, 0.6956, 0.7044, 0.6978, 0.7026, 0.7042, 0.6994, 0.6994, 0.7 | 86.5 |
| H02_ls0p10 | 15 | 0.693 | 0.6864, 0.694, 0.6926, 0.6924, 0.6968, 0.6928, 0.6942, 0.6962, 0.6934, 0.6958, 0.6902, 0.6858, 0.6968, 0.6926, 0.6952 | 86.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | H08_lr2x: ort 0.7006 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H02_ls0p10: ort 0.693 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H08_lr2x: ort 0.7006 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H02_ls0p10: ort 0.693 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H08_lr2x: ort 0.7006 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | aralik | H02_ls0p10: ort 0.693 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | farkli_seedler_farkli | H08_lr2x: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | H02_ls0p10: seed'ler farklı |
| 🟢 OK | ikincil_aralik | H08_lr2x/s200 egitim_sure_sn=52.5 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s200 egitim_sure_sn=52.52 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s201 egitim_sure_sn=52.63 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s201 egitim_sure_sn=52.56 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s202 egitim_sure_sn=52.67 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s202 egitim_sure_sn=53.76 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s203 egitim_sure_sn=53.01 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s203 egitim_sure_sn=52.45 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s204 egitim_sure_sn=52.64 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s204 egitim_sure_sn=52.45 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s205 egitim_sure_sn=52.5 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s205 egitim_sure_sn=52.48 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s206 egitim_sure_sn=52.47 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s206 egitim_sure_sn=52.49 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s207 egitim_sure_sn=52.48 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s207 egitim_sure_sn=52.52 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s208 egitim_sure_sn=52.6 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s208 egitim_sure_sn=52.88 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s209 egitim_sure_sn=52.91 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s209 egitim_sure_sn=52.86 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s210 egitim_sure_sn=52.97 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s210 egitim_sure_sn=52.97 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s211 egitim_sure_sn=52.82 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s211 egitim_sure_sn=52.83 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s212 egitim_sure_sn=52.82 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s212 egitim_sure_sn=52.86 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s213 egitim_sure_sn=52.83 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s213 egitim_sure_sn=52.85 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H08_lr2x/s214 egitim_sure_sn=52.81 ∈ [49.799,55.041] |
| 🟢 OK | ikincil_aralik | H02_ls0p10/s214 egitim_sure_sn=52.91 ∈ [49.799,55.041] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 30 başarılı koşum (en az 30) |

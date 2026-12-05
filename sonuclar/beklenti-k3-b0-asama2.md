# Beklenti Kapısı — kuyruk `k3-b0` aşama 2 → **GEÇTİ**
*2026-10-18 21:27* · metrik `val_acc` (max) · beklenti: `k3-b0.beklenti.json` · 10 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_ab94 | 2 | 0.694 | 0.692, 0.696 | 86.3 |
| B0_ab94muon | 2 | 0.674 | 0.6744, 0.6736 | 117.3 |
| B0_ab95 | 2 | 0.7409 | 0.7398, 0.742 | 277.2 |
| B0_ab96 | 2 | 0.7778 | 0.7814, 0.7742 | 711.2 |
| B0_ab96faster | 2 | 0.7457 | 0.747, 0.7444 | 367.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | B0_ab94: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | B0_ab94muon: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | B0_ab95: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | B0_ab96: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | B0_ab96faster: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | B0_ab94: ort 0.694 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab94muon: ort 0.674 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab95: ort 0.7409 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab96: ort 0.7778 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab96faster: ort 0.7457 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab94: ort 0.694 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | aralik | B0_ab94muon: ort 0.674 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | aralik | B0_ab95: ort 0.7409 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | aralik | B0_ab96: ort 0.7778 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | aralik | B0_ab96faster: ort 0.7457 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | min_kosum | 10 başarılı koşum (en az 10) |

# Beklenti Kapısı — kuyruk `k3-b0` aşama 3 → **GEÇTİ**
*2026-10-18 23:27* · metrik `val_acc` (max) · beklenti: `k3-b0.beklenti.json` · 25 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_ab94 | 5 | 0.6948 | 0.6928, 0.6938, 0.696, 0.6938, 0.6974 | 86.5 |
| B0_ab94muon | 5 | 0.6681 | 0.6704, 0.6648, 0.6652, 0.6738, 0.6662 | 75.1 |
| B0_ab95 | 5 | 0.7457 | 0.7514, 0.745, 0.7406, 0.7458, 0.7458 | 276.9 |
| B0_ab96 | 5 | 0.7825 | 0.7814, 0.7856, 0.7772, 0.7868, 0.7816 | 707.2 |
| B0_ab96faster | 5 | 0.7497 | 0.753, 0.7518, 0.7434, 0.7504, 0.75 | 268.8 |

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
| 🟢 OK | aralik | B0_ab94: ort 0.6948 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab94muon: ort 0.6681 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab95: ort 0.7457 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab96: ort 0.7825 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab96faster: ort 0.7497 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab94: ort 0.6948 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | aralik | B0_ab94muon: ort 0.6681 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | aralik | B0_ab95: ort 0.7457 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | aralik | B0_ab96: ort 0.7825 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | aralik | B0_ab96faster: ort 0.7497 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | min_kosum | 25 başarılı koşum (en az 25) |

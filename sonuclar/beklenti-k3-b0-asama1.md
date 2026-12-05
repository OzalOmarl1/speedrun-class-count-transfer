# Beklenti Kapısı — kuyruk `k3-b0` aşama 1 → **GEÇTİ**
*2026-10-18 20:35* · metrik `val_acc` (max) · beklenti: `k3-b0.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B0_ab94_duman | 1 | 0.692 | 0.692 | 82.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | B0_ab94_duman: ort 0.692 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz) |
| 🟢 OK | aralik | B0_ab94_duman: ort 0.692 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

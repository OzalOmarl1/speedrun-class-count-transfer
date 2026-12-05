# Beklenti Kapısı — kuyruk `k3-b1` aşama 3 → **GEÇTİ**
*2026-10-19 04:17* · metrik `val_acc` (max) · beklenti: `k3-b1.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B1_uzun | 3 | 0.7565 | 0.7562, 0.7554, 0.758 | 2480.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | B1_uzun: seed'ler farklı |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | B1_uzun: ort 0.7565 ∈ [0.75, 0.785] (DeVries & Taylor 2017 (arXiv:1708.04552) Tablo 1 + Cutout README: ResNet-18 C100+ 77.54 ± 0.31 (test, 50k train, 5 koşum, cutout yok). Gevşetme (K3-PLAN §3, koşumdan önce): 45k train (%10 az veri, −0.5…−1.5 pt beklenir) + 5k val ≠ 10k test (sabit val kümesinin örnekleme SE'si ≈ 0.6 pt) → bant [0.750, 0.785]) |
| 🟢 OK | aralik | B1_uzun: ort 0.7565 ∈ [0.0, 0.8] (TAVAN: ResNet-18 200 epoch'ta ≥ 0.80 literatürde görülmedi (DeVries T1 en yüksek ResNet-18 = 78.04 ± 0.24 cutout'lu; WRN-28-10 81.2) → İHLAL = sızıntı / val–train karışması / yanlış metrik soruşturması) |
| 🟢 OK | ikincil_aralik | B1_uzun/s0 kisaltilmis=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | B1_uzun/s1 kisaltilmis=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | B1_uzun/s2 kisaltilmis=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | B1_uzun/s0 epoch_hyp=200 ∈ [200,200] |
| 🟢 OK | ikincil_aralik | B1_uzun/s1 epoch_hyp=200 ∈ [200,200] |
| 🟢 OK | ikincil_aralik | B1_uzun/s2 epoch_hyp=200 ∈ [200,200] |
| 🟢 OK | ikincil_aralik | B1_uzun/s0 batch=128 ∈ [128,128] |
| 🟢 OK | ikincil_aralik | B1_uzun/s1 batch=128 ∈ [128,128] |
| 🟢 OK | ikincil_aralik | B1_uzun/s2 batch=128 ∈ [128,128] |
| 🟢 OK | ikincil_aralik | B1_uzun/s0 adim=7.04e+04 ∈ [70400,70400] |
| 🟢 OK | ikincil_aralik | B1_uzun/s1 adim=7.04e+04 ∈ [70400,70400] |
| 🟢 OK | ikincil_aralik | B1_uzun/s2 adim=7.04e+04 ∈ [70400,70400] |

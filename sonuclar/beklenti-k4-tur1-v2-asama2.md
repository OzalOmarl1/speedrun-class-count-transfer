# Beklenti Kapısı — kuyruk `k4-tur1-v2` aşama 2 → **GEÇTİ**
*2026-10-19 12:46* · metrik `val_acc` (max) · beklenti: `k4-tur1-v2.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H03_ep3x_duman | 1 | 0.7256 | 0.7256 | 206.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | H03_ep3x_duman: ort 0.7256 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H03_ep3x_duman: ort 0.7256 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H03_ep3x_duman: ort 0.7256 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | ikincil_aralik | H03_ep3x_duman/s900 egitim_sure_sn=158.2 ∈ [1,600] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

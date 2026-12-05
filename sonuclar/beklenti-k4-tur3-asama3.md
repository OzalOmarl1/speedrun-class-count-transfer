# Beklenti Kapısı — kuyruk `k4-tur3` aşama 3 → **GEÇTİ**
*2026-10-20 01:16* · metrik `val_acc` (max) · beklenti: `k4-tur3.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| H04_w2x | 2 | 0.7443 | 0.741, 0.7476 | 187.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | H04_w2x: ort 0.7443 ∈ [0.05, 1.0] (mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)) |
| 🟢 OK | aralik | H04_w2x: ort 0.7443 ∈ [0.0, 0.816] (TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik) |
| 🟢 OK | aralik | H04_w2x: ort 0.7443 ∈ [0.0, 0.793] (İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — 9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması) |
| 🟢 OK | farkli_seedler_farkli | H04_w2x: seed'ler farklı |
| 🟢 OK | ikincil_aralik | H04_w2x/s900 egitim_sure_sn=141.1 ∈ [104.73,174.55] |
| 🟢 OK | ikincil_aralik | H04_w2x/s901 egitim_sure_sn=141 ∈ [104.73,174.55] |
| 🟢 OK | aralik | H04_w2x: ort 0.7443 ∈ [0.6869, 1.0] (E (M8): H04 kartı 'Ham Δ (×1.5, ×2) > 0 beklenir' → ort ≥ tur 1 B0 ön-uçuş ort 0.694 − 2·SE(n=2) 0.0071 (ebeveyn bu aşamada koşmaz); KAL2 w2/w1.5 e9.9 s0 74.34/73.72 (n=1, betimsel) ile tutarlı) |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |

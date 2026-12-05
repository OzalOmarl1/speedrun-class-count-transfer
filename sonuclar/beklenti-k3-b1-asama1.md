# Beklenti Kapısı — kuyruk `k3-b1` aşama 1 → **GEÇTİ**
*2026-10-19 02:12* · metrik `val_acc` (max) · beklenti: `k3-b1.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| B1_uzun_duman | 1 | 0.2258 | 0.2258 | 306.6 |
| B1_sabit_duman | 1 | 0.4108 | 0.4108 | 116.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | B1_uzun_duman: ort 0.2258 ∈ [0.05, 1.0] (mekanik alt sınır: şans 1/100 = 0.01 + pay (3 epoch / 60 sn kısaltılmış duman; literatür bandı UYGULANMAZ, gevşetme gerekçesi: kısaltma)) |
| 🟢 OK | aralik | B1_sabit_duman: ort 0.4108 ∈ [0.05, 1.0] (mekanik alt sınır: şans 1/100 = 0.01 + pay (3 epoch / 60 sn kısaltılmış duman; literatür bandı UYGULANMAZ, gevşetme gerekçesi: kısaltma)) |
| 🟢 OK | ikincil_aralik | B1_uzun_duman/s900 gpu_bellek_tepe_mb=731.7 ∈ [1,5500] |
| 🟢 OK | ikincil_aralik | B1_sabit_duman/s900 gpu_bellek_tepe_mb=736.8 ∈ [1,5500] |
| 🟢 OK | ikincil_aralik | B1_sabit_duman/s900 butce_kullanim=0.9594 ∈ [0.8,1.05] |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |

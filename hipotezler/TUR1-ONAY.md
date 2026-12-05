# K4 Tur 1 — kullanıcı onayı için özet (2026-10-19; hiçbir kart koşulmadı)

**Ortak:** ebeveyn `B0_ab94` (airbench94 naif port, `--norm kaynak`; K3: CIFAR-100 val 69.48 ± 0.19 %, n=5; T_94 = 52.42 s). Ebeveyn K4'te
seed 100–104 ∪ 200–214'te yeniden koşulur (20 koşum, 0.50 GPU-sa; bütün kartlar paylaşır). Tarama seed'leri 100–104, doğrulama 200–214
(**15**, önceki plan 10 — σ_d = 0.50 pp ölçüldü, ön-kayıtlı kural tetiklendi). Karar: Δ̄ ≥ +0.3 pp VE p < 0.05 → TUT, aksi ÖLDÜR (ÖLDÜR =
"bileşen CIFAR-100'e aktarılıyor" bulgusu). Bütün sayılar `sonuclar/hata-analizi.md` (K3.5) ve `sonuclar/kalibrasyon/*.json`'dan.
GPU-sa = duvar saati (zamanlanan süre + ölçülen ≈37 s/koşum ek yük).

| Kart | Değişen tek şey | Mekanizma → ölçülmüş zayıflık | Beklenen yön + büyüklük (kaynak) | Öldürme kuralı | Seed / koşum | GPU-sa |
|---|---|---|---|---|---|---|
| **H03** epoch | `train_epochs` 9.9 → {0.5, 0.75, 1.5, 2, 3}× | Eksik uyum (Z1): son-batch train %79.9 (CIFAR-10'da 97.9); KAL2 e3 → e9.9 +18.1 pp | 2×: +0.64 … +6.68 pp (airbench T4; Arazo 2021 T6) | Δ̄_2× ≤ 0.94 pp veya p ≥ 0.05 → ÖLDÜR (mutlak ölçek); eğri her durumda referans | 5 seviye × 15 (200–214) = 75 | 2.56 |
| **H03b** (analiz) | Karar ölçütü: mutlak pp → göreli hata azalması r | Hata ölçeği 5.08×; bütçe ölçeklemesi göreli hatada aktarılıyor (ab95/ab94 0.831 vs 0.834) | r ≈ 0.107 (C10) … 0.179 (Arazo) → +3.3 … +5.5 pp; birincil öngörü: r ≈ C10 → ÖLDÜR | r̄ > 0.1068 + 0.3/err̄_B0 VE p < 0.05 → TUT; aksi ÖLDÜR | H03 koşumları | 0 |
| **H07b** (analiz) | TTA 2 → 0 (yalnız değerlendirme) | TTA kazancı +1.78 pp, süresi 0.52 s (T_94'ün %1'i); epoch eşdeğeri ≤ 0.26 pp | ē_TTA ≈ +0.9 … +2.4 pp → ÖLDÜR (TTA tahsisi verimli) | ē_TTA < −0.3 VE p < 0.05 → TUT; aksi ÖLDÜR | ebeveyn + H03 | 0 |
| **H09** batch (YENİ) | `batch_size` 1024 → 512; epoch, ortak bütçe doldurucuyla T_94'ü doldurur (E = 10.61, 924 adım) | Adım açlığı (Z3): sabit epoch'ta b512 4/4 genişlikte +3.0 … +4.8 pp, b2048 −10 pp (KAL2, n=1); bu GPU'da b512 örnek başına %8 hızlı | +0.3 … +3.6 pp (epoch payı +0.34 … +0.60, Tablo 4/Arazo; adım payı 0 [McCandlish 2018] … +3.0 [KAL2]) → TUT beklenir | n=20: Δ̄ < +0.3 veya p ≥ 0.05 → ÖLDÜR; süre ±%5 dışı → dur, kalibrasyon | 5 + 15 = 20 (+15 koşullu ablasyon: b512 @ 9.9 ep, yalnız TUT ise) | 0.50 (+0.36) |
| **H05** head lr | Yalnız son katmanın lr'si m × (m ∈ {0.25, 0.5, 2, 4, 10}), adım başına wd aynı | Az-güven/küçük logit ölçeği (Z5: ECE 0.271, logit boşluğu 5.21 < 5.99) + eksik uyum; sınıf başına pozitif gradyan K=100'de 10× seyrek | Kaynak yok — keşif; yön m > 1 | Tarama max Δ̄ ≤ 0 → ÖLDÜR; doğrulama Δ̄ < +0.3 veya p ≥ 0.05 → ÖLDÜR | 5×5 + 15 = 40 | 1.00 (tarama ÖLDÜR'de 0.62) |
| Ebeveyn B0_ab94 | — | — | — | — | 20 | 0.50 |
| Duman + ön-uçuş (H03 3×, H09, H05; N_dev dışı) | — | — | — | — | 9 | 0.32 |
| **Tur 1 toplam** | | | | | 155 (+15) | **4.88 (en çok 5.24)** |

**Hata analizinin önerisinden fark:** öneri tur 1 = H03/H05/H02 idi; bu planda H02 yerine H09 (kartı olmayan en güçlü ölçülmüş zayıflık, ucuz).
H02 (label smoothing; F3 öngörüsü logit-boşluğu ölçümüyle zayıfladı) tur 2'ye, H08 ile birlikte; bağımlılığı olmadığı için erteleme bilgi
kaybettirmez (gerekçe `SIRALAMA.md` §3).

**Onayınıza sunulanlar:** (1) tur 1 içeriği (H03 + H03b + H07b, H09, H05); (2) K4 doğrulama seed'leri 10 → 15 (200–214) ve kart revizyonları
(H07 kapandı → H07b; H06 ızgarası {4, 8}); (3) K4 + B2 tahmini ≈ **28.2 GPU-sa** (tavan 30; yedeğe ≈1 kart kalıyor; `SIRALAMA.md` §4);
(4) **K5 uyarısı:** K5 seed sayısı formülle n ≈ 40 çıkarsa K5 ≈ 24 GPU-sa (tavan 20) ve genel toplam ≈ 65 (tavan 60) olur — karar ve seçenekler
`ON-KAYIT-ONERILERI-K35.md` madde 1–2. Ön-kayıt değişiklik önerilerinin tamamı aynı dosyada (ON-KAYIT-TASLAK.md'ye dokunulmadı).

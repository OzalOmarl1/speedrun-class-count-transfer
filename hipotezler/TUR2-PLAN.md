# K4 Tur 2 Planı — H05b, H08, H02 (hipotez-tasarimcisi, 2026-10-19; koşum öncesi; şef onayı bekliyor)

*Girdi: tur 1 ön sayıları (şef, `orkestrasyon_durumu.md` 17:21/18:07), kartlar `H05b.md`, `H08.md`, `H02.md`, `SIRALAMA.md` §2–§4 (tur 2
revizyonu), `ON-KAYIT-ONERILERI-TUR2.md`. Hesaplar elle (kabuk aracı yok). Kuyruk dosyalarını deney-yurutucu üretir, şef başlatır. Bu
belge koşum başlatmaz.*

## 0. Başlamadan önce (kapılar; sırası önemli)
| # | Kapı | Sahibi | Neden önce |
|---|---|---|---|
| K1 | `sonuclar/tahlil-tur1.md`: H05 **TUT** | deney-tahlilci → şef | H05b'nin ön koşulu. H05 ÖLDÜR → H05b kapanır, tur 2 = H08, H02, H01 |
| K2 | **§12-I global lr sürücüsü** atandı (öneri **K**; ON-KAYIT-ONERILERI-TUR2 m.3) → ON-KAYIT §3.2 / §12-I "ÇÖZÜLDÜ" | şef | H08'in sonucu görülmeden atanmalı (yoksa §10 sapması) |
| K3 | **B2 head_lr üst sınır formülü** u = max(10, 2·m*) onaylandı (m.1; (a) ya da (b)) | şef | Formül H05b sonucundan ÖNCE sabitlenmeli |
| K4 | Birleşim adayı kuralı "H02 + H05 TUT → 'TUT − LS' zorunlu aday" (m.5) ve durma-kuralı istisnası (m.6) | şef | H02'nin sonucundan önce |
| K5 | `k4_kuyruk_uret.py` tur 2 alt komutları (`tur2`, `h05b-sec`, `h08-sec`, `h02-sec`, `dogrulama-tur2`) + CPU testleri | deney-yurutucu | H05 seviye listesi (`H05_M`/`h05_ad`) yalnız H05 seviyelerini kabul ediyor |

## 1. Kartlar, seviyeler, seed'ler
| Kart | Ebeveyn (karşı kol) | Değişen tek şey / seviyeler | Tarama (100–104) | Doğrulama (200–214, koşullu) | Karar ölçütü |
|---|---|---|---|---|---|
| **H05b** | `H05_hl10` (tur 1 koşumları; yeni ebeveyn koşumu YOK) | head_lr_mult ∈ {20, 40, 80} | 3 × 5 = **15** | argmax ≠ 10 ise 15 | D vs H05_hl10: tarama max ≤ 0 → ÖLDÜR (m*=10, a=1); doğrulama D̄ ≥ +0.3 VE p<0.05 → TUT. Herhangi bir seed ıraksarsa o seviyenin tamamı düşer |
| **H08** | `B0_ab94` (tur 1 koşumları) | lr ∈ {5.75, 8.13, 16.26, 23.0} | 4 × 5 = **20** | max Δ̄ > 0 ise 15 | kart kuralı (değişmedi) |
| **H02** | `B0_ab94` (tur 1 koşumları) | ε ∈ {0.0, 0.05, 0.1, 0.3, 0.5, 0.714} | 6 × 5 = **30** | max Δ̄ > 0 ise 15 | kart kuralı (değişmedi). Ebeveyn B0 KALIR (H02 kartı "Revizyon (tur 2 …)") |

**Seviye seçimi mekanik:** her kart için `*-sec` alt komutu seed-eşli Δ̄_ℓ'yi (100–104) hesaplar; max ≤ 0 → ÖLDÜR, aksi argmax. Doğrulama
kuyruğu yalnız seçilen seviyelerle üretilir. Doğrulama seviyesi taramada 5 seed koştuğu için ayrı ön-uçuş yok (tur 1 deseni).

## 2. Kuyruk düzeni (önerilen: `k4-tur2` + `k4-tur2-dogrulama`)
| Aşama | İçerik | Koşum | N_dev | Kapı (beklenti.json, koşumdan önce yazılır) |
|---|---|---|---|---|
| a1 duman (s900) | `H05b_hl80_duman` (NaN/ıraksama; `nan_kes`), `H08_lr2x_duman` (NaN), `H02_ls0p714_duman` | 3 | 0 | süre T_94 ±%5 ([49.80, 55.04] s); sonlu kayıp. **m=80 NaN → yalnız o seviye düşer, kuyruk durmaz** (H05b kuralı) |
| a2 ön-uçuş (900/901) | `H05b_hl80` (m=80 düştüyse en yüksek kalan seviye), `H08_lr2x`, `H02_ls0p714` | 6 | 0 | kollar farklı; süre bandı; çıpa. **Tavanlar:** H05b D̄ ≥ +2.0 pp vs H05_hl10 s900/901 (0.7210/0.7176) ya da val ≥ 0.740 → İNCELE, **durdurucu** (türetilmiş eşik). H08 +2.0 vs B0 (0.6920/0.6960) → İNCELE (kart eşiği). H02 +1.2 → İNCELE. 0.793 global. Yön kuralı YOK (üç kart da iki yönlü) |
| a2' sürüklenme | `B0_ab94` s900 tekrar (\|acc − 0.6920\| ≤ 0.006), `H05_hl10` s900 tekrar (\|acc − 0.7210\| ≤ 0.006) | 2 | 0 | aşılırsa DUR + şef teşhisi (tur 1 karşı kollarıyla eşleştirme geçersiz olabilir) |
| a3 tarama | 65 koşum, **seed-öncelikli serpiştirme** (s100: H05b×3, H08×4, H02×6 → s101 …) | 65 | 65 | süre bandı (her koşum); NaN → H05b'de seviye düşer, H08'de NaN seviyesi düşer (kart) |
| (seçim) | `h05b-sec`, `h08-sec`, `h02-sec` → `dogrulama-tur2` | — | — | şef mekanik çıktıyı onaylar |
| d1 doğrulama | ≤3 seviye × 15 (200–214), seed-öncelikli serpiştirme | 0–45 | 0–45 | süre bandı; karşı kollar tur 1'in B0_ab94 / H05_hl10 200–214 koşumları |

Serpiştirme gerekçesi: kuyruk yarıda kesilirse (termal, kesinti) her kartın aynı seed'leri tamamlanmış olur, seçim dengeli kalır.

## 3. Koşum sayıları, GPU-saati, N_dev (elle; T_94 sınıfı koşum = 52.42 + 37.4 = 89.8 s duvar)
| Kalem | Koşum | N_dev | GPU-sa (duvar) |
|---|---|---|---|
| Duman + ön-uçuş + sürüklenme | 11 | 0 | 0.27 |
| Tarama (H05b 15, H08 20, H02 30) | 65 | 65 | 1.62 |
| Doğrulama — en kötü (3 seviye) | 45 | 45 | 1.12 |
| Doğrulama — beklenen (H05b 0.25, H08 0.6, H02 0.7 olasılıkla; öznel) | ≈23 | ≈23 | ≈0.58 |
| **Tur 2 toplam — en kötü** | 121 | **110** | **≈3.0** |
| **Tur 2 toplam — beklenen** | ≈99 | **≈88** | **≈2.5** |
| Tur 2 toplam — alt sınır (üç tarama da ÖLDÜR) | 76 | 65 | ≈1.9 |

- **N_dev ara sayımı:** tur 1 sonu 217 (170 + KAL2 47) → tur 2 sonu **282–327**. Kesin değer `n_dev_say.py`.
- **K4 + B2 projeksiyonu (SIRALAMA §4):** en kötü ≈30.9 (tavan 30, +0.9), beklenen ≈29.6. Aşım adımı tur 4 başında (birleşim 3 → 2 aday).
  Tur 2 bu kararı tetiklemez.

## 4. B2 cömertlik etkisi
- **Sayım:** tur 2'nin 65–110 N_dev koşumunun hepsi T_94 sınıfında → B2'nin T_94 payı +65…+110 değerlendirme = **+33…+55 TPE denemesi**
  (deneme = konfig × 2 seed). B2 GPU-sa hedefi (`gpu_sa_olcekli`) +1.6…+2.7.
- **Uzay:** H05b sonucu B2 `head_lr_mult` üst sınırını mühürden önce **u = max(10, 2·m*)** yapar (beklenen: H05b ÖLDÜR → m*=10 → u = 20).
  Diğer 14 boyut R'nin CIFAR-100 değerlerini zaten kapsıyor (ON-KAYIT-ONERILERI-TUR2 m.2 tablosu). H08 ızgarası lr uzayının içinde
  ([2.875, 46] ⊃ {5.75…23.0}), H02 ızgarası ε uzayının içinde ([0, 0.75] ∋ 0.714).
- **Bilgi eşitliği:** B2'nin başlangıç bilgisi (deneme 0 = B0) değişmez. Bizim tur 2'de öğrendiğimiz şeyin (ör. head lr eğrisinin tepesi)
  B2'ye aktarımı uzay sınırları ve deneme sayısı üzerinden olur. Konfigürasyon önerisi olarak verilmez (TPE'nin kendi araması; ON-KAYIT §2.3).

## 5. Kararların kurala bağlanması (önceden yazılı)
| Sonuç | R'deki etkisi |
|---|---|
| H05b ÖLDÜR (birincil öngörü) | m_h = K/10 (a = 1, katsayısız). Tiny m = 20, IN32-100 m = 10. B2 u = 20 |
| H05b TUT, m* ∈ {20, 40, 80} | a = log₁₀ m* (1.30 / 1.60 / 1.90). Ekstrapolasyon koruması önerisi (m.4, ŞEF). B2 u = 2·m* |
| H08 TUT (sürücü K atandıysa) | a_lr = log(lr̂*/11.5)/log 10. Tiny lr = 11.5·20^{a_lr}, IN32 lr = lr̂*. ÖLDÜR → lr reçetede |
| H02 TUT | F1/F2/F3 seçimi H02 kartının kural bağlantısına göre. Birleşimde "− LS" adayı zorunlu (H05 de TUT ise). H10 tetiklenir (SIRALAMA §3) |
| H02/H08 ÖLDÜR | "bileşen aktarılıyor" bulgusu (D_c), R'de reçete değeri |

## 6. Bu turda YAPILMAYANLAR (bilinçli)
- H05 × H09 / H05 × H03 / H02 × H05 etkileşim kartları → birleşim kartında (M2; bütçe ve kota).
- H02 ve H08 için H05'li/H09'lu ebeveyn → yok (kartların B0-köklü D_c anlamı korunur).
- H05b ızgarasının kenarda (m=80) yeniden genişletilmesi → yok (kart kuralı; H05c yazılmaz).
- H01 → tur 3'e kaydı (≈0 beklenen kontrol; bağımlılığı yok).

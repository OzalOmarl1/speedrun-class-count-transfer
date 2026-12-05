# K4c — Tur 4 resmî tahlili: birleşim kartı H11 ve R adayının seçimi (S0–S3)

*deney-tahlilci, mod 2 (tur tahlili), 2026-10-25, GPU kullanılmadı. Bütün sayılar `scripts/tahlil_tur4.py` ile koşum dosyalarından hesaplandı
(`CUDA_VISIBLE_DEVICES="" "$PY" scripts/tahlil_tur4.py`). Çıktılar `sonuclar/tahlil-tur4/*.csv` ve `ozet.json` dosyalarında.
Her eşleştirilmiş farkın iki koşum id'si `sonuclar/tahlil-tur4/eslesik_kosumlar.csv` içinde. σ̂_d kuralı `muhur.sigma_kurali` ile işletildi
(mühürde kullanılacak kodun aynısı). N_dev `n_dev_say.py` ile sayıldı (`n_dev_tur4.json`).*

**Kapsam ve dürüstlük beyanı**
- Girdi: `k4-tur4` aşama 3, 135 koşum (C/B/A × ½T/T/2T × seed 300–314), hepsi rc=0. Eksik ya da çift seed yok. Seed seçimi yapılmadı.
  Duman (`k4-tur4-duman`, 4 koşum) ile ön-uçuş ve sürüklenme koşumları (aşama 2, 6 koşum) karar analizine girmedi; §6'da ayrı verildi.
- Yalnız CIFAR-100 **val** kullanıldı. Hedef veri dizinleri ad süzgeciyle açılmadı. Hiçbir `metrics.json` dosyasında `test_*` anahtarı yok
  (anahtar bulunsaydı betik dururdu). `preds.pt`'den yeniden hesaplanan doğruluk her koşumda `val_acc` ile 1e-3 içinde (assert).
- **Ön-kayıt sırası:** `hipotezler/H11.md` son kez 2026-10-20 03:09:46'da yazıldı. `kuyruk/k4-tur4.beklenti.json` 2026-10-25 03:20:08'de yazıldı.
  İlk koşum 2026-10-25 03:22:30'da başladı. Seçim kuralı ve eşikler koşumdan önce yazılmış ✓. Kural bu tahlilde değiştirilmedi.
- **B0 karşılaştırmaları:** tur 4'te B0 koşulmadı (Ş5). B0'a göre bütün farklar tur 1 **vekil** hücrelerinden alındı ve **eşleşmemiş**, Welch, betimseldir.
  Seçim kuralına girmezler.

---

## 1. Hücreler (CIFAR-100 val, TTA dahil; n = 15, seed 300–314) — `hucre_ozet.csv`

| Aday | G | val % ort ± std | %95 GA | min–maks | adım / E | T s (medyan; min–maks) | NLL | ECE | TTA kazancı pp |
|---|---|---|---|---|---|---|---|---|---|
| C {H05} | ½T | 65.88 ± 0.50 | [65.60, 66.16] | 65.22–66.94 | 208 / 4.83 | 26.25 (26.21–26.29) | 1.532 | 0.238 | 1.92 |
| C | T | 71.62 ± 0.27 | [71.47, 71.77] | 71.02–72.04 | 423 / 9.83 | 52.40 (52.38–52.49) | 1.319 | 0.232 | 1.83 |
| C | 2T | 73.86 ± 0.42 | [73.62, 74.09] | 73.14–74.46 | 854 / 19.85 | 104.82 (104.76–104.98) | 1.273 | 0.229 | 2.07 |
| B {H05,H09,H08} | ½T | 67.54 ± 0.36 | [67.34, 67.73] | 66.70–68.10 | 454 / 5.21 | 26.37 (26.32–26.41) | 1.427 | 0.218 | 1.69 |
| **B** | **T** | **72.24 ± 0.36** | [72.04, 72.44] | 71.68–72.86 | 924 / 10.61 | 52.66 (52.57–52.70) | 1.267 | 0.216 | 1.85 |
| B | 2T | 74.20 ± 0.24 | [74.07, 74.33] | 73.58–74.46 | 1864 / 21.42 | 105.30 (104.93–105.47) | 1.238 | 0.219 | 2.23 |
| A {+H04 w2} | ½T | **51.48 ± 4.85** | [48.79, 54.16] | **43.14–59.84** | 169 / 1.93 | 26.01 (25.99–26.26) | 2.014 | 0.197 | 1.08 |
| A | T | 68.71 ± 1.16 | [68.06, 69.35] | 66.40–70.00 | 354 / 4.06 | 52.78 (52.59–53.30) | 1.376 | 0.214 | 1.31 |
| A | 2T | 74.31 ± 0.45 | [74.06, 74.57] | 73.64–75.02 | 724 / 8.31 | 105.83 (105.41–106.69) | 1.212 | 0.221 | 1.52 |

En yüksek tek koşum 0.7502 (`20261025-040557_H11_A_g2_s301`). Global 0.793 tavanı aşılmadı. Her hücrede varyant sha256'sı tek değer.
Bellek tepesi (ayrılan) en çok 3380 MB (A). Bütün koşumlar uygunluk sınırında.

## 2. Eşleştirilmiş farklar (seed 300–314, n = 15; p iki yönlü eşleştirilmiş t) — `eslesik_farklar.csv`

Â = G üzerinde log-T yamuk ortalaması, = ¼D(½T) + ½D(T) + ¼D(2T). Seed başına hesaplandı. Holm sütunları yalnız duyarlılık içindir
(H11 §3: K4 kararları Holm dışı). Holm-9 = 9 G-farkı, Holm-12 = 9 G-farkı + 3 Â.

| Fark | G | D̄ pp | sd_d | %95 GA | p | Holm-9 | Wilcoxon p | bootstrap GA | seed > 0 / ≥ +0.3 / ≤ −0.3 |
|---|---|---|---|---|---|---|---|---|---|
| B − C | ½T | **+1.65** | 0.67 | [+1.28, +2.02] | 1.7e-7 | 8.7e-7 | 6.1e-5 | [+1.32, +1.98] | 15 / 15 / 0 |
| **B − C** | **T** | **+0.621** | 0.34 | **[+0.433, +0.810]** | **5.5e-6** | 2.2e-5 | 6.5e-4 | [+0.46, +0.79] | 15 / 11 / 0 |
| B − C | 2T | +0.34 | 0.55 | [+0.04, +0.64] | 0.030 | **0.060** | 0.048 | [+0.07, +0.60] | 10 / 8 / 2 |
| **B − C** | **Â** | **+0.809** | 0.26 | [+0.667, +0.951] | 7e-9 | — | 6.1e-5 | [+0.68, +0.92] | 15 / 14 / 0 |
| A − B | ½T | **−16.06** | 4.95 | [−18.80, −13.32] | 5.1e-9 | 4.6e-8 | 6.1e-5 | [−18.52, −13.67] | 0 / 0 / 15 |
| **A − B** | **T** | **−3.53** | 1.19 | [−4.19, −2.87] | **1.6e-8** | 1.1e-7 | 6.1e-5 | [−4.13, −2.96] | 0 / 0 / 15 |
| A − B | 2T | +0.12 | 0.52 | [−0.17, +0.40] | 0.40 | 0.40 | 0.52 | [−0.13, +0.38] | 8 / 5 / 3 |
| **A − B** | **Â** | **−5.75** | 1.88 | [−6.79, −4.71] | 1.1e-8 | — | 6.1e-5 | [−6.69, −4.85] | 0 / 0 / 15 |
| A − C | ½T | −14.41 | 4.67 | [−16.99, −11.82] | 9.9e-9 | 7.9e-8 | 6.1e-5 | [−16.72, −12.14] | 0 / 0 / 15 |
| A − C | T | −2.91 | 1.12 | [−3.53, −2.29] | 8.1e-8 | 4.9e-7 | 6.1e-5 | [−3.49, −2.39] | 0 / 0 / 15 |
| A − C | 2T | +0.46 | 0.63 | [+0.11, +0.81] | 0.013 | 0.040 | 0.021 | [+0.16, +0.77] | 11 / 9 / 1 |
| A − C | Â | −4.94 | 1.75 | [−5.91, −3.97] | 3.1e-8 | — | 6.1e-5 | [−5.83, −4.10] | 0 / 0 / 15 |

Bit-bit aynı seed sayısı her çiftte 0. Holm uygulandığında iki fark sınırda kalıyor: B−C @2T (p 0.030 → Holm-9 0.060, reddedilmiyor) ve A−C @2T (0.013 → 0.040, reddediliyor).
Seçim kuralına giren testler (B−C @T, A−B @T) Holm altında değişmiyor.

## 3. Seçim kuralı S0–S3 (H11 §3, kelimesi kelimesine uygulandı) — `ozet.json:secim`

| Adım | Kural metni | Ölçülen | Sonuç |
|---|---|---|---|
| **S0** | Iraksayan aday (herhangi bir G'de herhangi bir seed'de `kayip_nan` ya da val < 0.02) ya da süre bandını (G ±%5) kalıcı aşan aday düşer | Iraksama 0/135. Bütün `stdout.log` dosyalarında `nan` yok. En düşük değer A@½T s308: 0.4314 ≥ 0.02. Süre: 135/135 koşum G ±%5 içinde (en uç: A@2T 106.69 s, oran 1.018). `sure_gecerli=1`, termal GECERLI, başka süreç yok (135/135) | **Hiçbir aday düşmedi** (C, B, A sürer) |
| **S1** | Varsayılan cari = C | — | cari = **C** |
| **S2** | B, cariyi ⇔ D̄_T(B − C) ≥ +0.3 pp ∧ p < 0.05 ∧ Â(B − C) ≥ 0 | D̄_T = **+0.621** pp (≥ 0.3 ✓), p = **5.5e-6** (< 0.05 ✓), Â = **+0.809** pp (≥ 0 ✓) | **GEÇTİ** → cari = **B** |
| **S3** | A, cariyi (B) ⇔ aynı üç koşul A − B için | D̄_T(A − B) = **−3.53** pp (≥ 0.3 ✗), p = 1.6e-8 (< 0.05 ✓, ama ters yönde), Â = **−5.75** pp (≥ 0 ✗) | **GEÇMEDİ** → cari = B kalır |
| (S3 bilgi) | "S2 başarısız olsa da A, C'ye karşı sınanır." S2 geçtiği için kural A'yı B'ye karşı sınar; A − C yalnız bilgi | D̄_T(A − C) = −2.91 pp, p 8.1e-8, Â = −4.94 | A, C'yi de geçmezdi |
| **R** | R = cari | | **R = B = {H05 head lr m=10, H09 batch 512, H08 lr 23.0}** (genişlik 1, Φ_T doldurucu) |

- **Kart hipotezi ("birleşim, en iyi tek bileşeni geçer"): TUT.** B, C'nin yerine geçer.
- **Genişlik hipotezi ("K-atanmış genişlik R'ye girer"): ÖLDÜR.** Ayrıca kartın ek bulgu koşulu da sağlandı: D̄_T(A − B) = −3.53 ≤ −0.3 ve p < 0.05.
  Bu yüzden şu ifade yazılmalı: **"genişlik (K-ataması) sabit bütçede birleşimde zararlı."**
- **Birincil öngörüler TUTTU:** (i) "B, C'yi T_94'te ≥ 0.3 pp geçer → R = B" doğrulandı. (ii) "A reddedilir; genişliğin K-ataması yanlışlanır; genişlik bir bütçe/Φ_T bileşenidir" de doğrulandı.
  A'nın ½T ve T'de kaybedip 2T'de kaybetmemesi öngörüsü de tuttu (A − B: −16.06 / −3.53 / +0.12).
- **Tahlilci kararı (mod 2):** H11 **TUT** (R = B). Kırmızı bayrak taraması:
  - "Görülmemiş" eşiği aşılmadı (§4).
  - Bit-aynı seed 0.
  - n = 15.
  - İkincil bedel yok: B'nin süresi aynı bantta, NLL −0.05, ECE −0.015, zor-25 sınıf +0.74 pp.
  - Etki beklentinin tersi değil.
  - D̄ seed gürültüsünün çok üstünde (sd_d 0.34, 15/15 seed pozitif).
  - Bu nedenle TUT'u engelleyen bayrak yok. §7'deki bayraklar sınırlılık ve raporlama notlarıdır.

## 4. B0 vekil hücrelerine göre farklar (EŞLEŞMEMİŞ, farklı seed bloğu, Welch; yalnız betimsel) — `b0_vekil_betimsel.csv`

Vekiller (tur 1, 200–214 / 100–104 ∪ 200–214):
- ½T: `H03_ep0p5x` 61.47 ± 0.43 (n 15, 26.78 s; adaylardan %2 uzun koştu → yanlılık adayların aleyhine).
- T: `B0_ab94` 69.55 ± 0.29 (n 20).
- 2T: `H03_ep2x` 72.52 ± 0.30 (n 15).

r = Δ / err_vekil.

| Aday | ½T Δ pp (r) | T Δ pp (r) | 2T Δ pp (r) | "Görülmemiş" r eşiği |
|---|---|---|---|---|
| C | **+4.42** [4.07, 4.77] (r 0.115) | +2.07 [1.87, 2.26] (0.068) | +1.34 [1.06, 1.61] (0.049) | 0.119 → **tetiklenmedi (½T'de eşiğin %96'sı)** |
| B | +6.07 [5.78, 6.36] (0.158) | **+2.69** [2.46, 2.92] (0.088) | +1.68 [1.47, 1.88] (0.061) | 0.178 → tetiklenmedi (%89) |
| A | −9.99 [−12.68, −7.30] | −0.85 [−1.50, −0.19] | +1.79 [1.50, 2.08] | 0.27 → tetiklenmedi |

**Ön-kayıtlı beklenti aralıklarıyla karşılaştırma** (`beklenti_karsilastirma.csv`):

| Öngörü (H11 §2) | Aralık | Ölçülen | Durum |
|---|---|---|---|
| C − B0 @T | [+2.2, +2.6] | +2.07 | **altında** (bkz. §7-1) |
| B − B0 @T (nominal) | [+2.41, +3.62] | +2.69 | içinde (risk-düzeltilmiş alt +2.0'ın da üstünde) |
| C − B0 @½T | [+1.0, +4.0] | +4.42 | **üstünde** |
| C − B0 @2T | [+0.8, +2.4] | +1.34 | içinde (küçülme öngörüsü tuttu: 4.42 → 2.07 → 1.34) |
| B − C @T | [−0.4, +1.2] | +0.62 | içinde (merkez +0.6) |
| A − B @½T / T / 2T | [−18, −8] / [−8, −3] / [−1, +2] | −16.06 / −3.53 / +0.12 | üçü de içinde |

**C @T ile ebeveyni `H05_hl10` (tur 1, n=20, 426 adım) karşılaştırması (eşleşmemiş):** −0.32 pp [−0.52, −0.13], Welch p = 0.0018 (C 71.62 vs 71.94). Yorumu §7-1'de.

## 5. Mekanizma (preds.pt; 15 seed ortalaması) — `mekanizma_hucre.csv`, `mekanizma_fark.csv`

| Aday @G | NLL | ECE | güven − doğruluk | doğru-tahmin medyan logit boşluğu | logit L2 | son-batch train acc | zor-25 / kolay-25 sınıf acc % | en az tahmin edilen sınıf |
|---|---|---|---|---|---|---|---|---|
| C @½T | 1.532 | 0.238 | −0.238 | 5.48 | 10.79 | 71.7 % | 45.8 / 83.7 | 29.1 |
| B @½T | 1.427 | 0.218 | −0.218 | 5.70 | 10.79 | 76.2 % | 48.3 / 84.6 | 30.0 |
| A @½T | 2.014 | 0.197 | −0.197 | 5.13 | 11.97 | **51.4 %** | 29.2 / 73.6 | **17.3** |
| C @T | 1.319 | 0.232 | −0.232 | 5.64 | 9.66 | 84.9 % | 54.8 / 86.4 | 34.5 |
| B @T | 1.267 | 0.216 | −0.216 | 5.79 | 9.78 | 86.2 % | 55.6 / 86.9 | 35.6 |
| A @T | 1.376 | 0.214 | −0.214 | 5.75 | 10.69 | 80.2 % | 49.8 / 85.0 | 32.2 |
| C @2T | 1.273 | 0.229 | −0.229 | 5.60 | 8.53 | 93.8 % | 59.1 / 87.7 | 36.0 |
| B @2T | 1.238 | 0.219 | −0.219 | 5.70 | 8.67 | 94.5 % | 59.4 / 88.0 | 35.7 |
| A @2T | 1.212 | 0.221 | −0.221 | 5.75 | 9.23 | 93.4 % | 59.1 / 88.4 | 36.7 |

Zor-25 / kolay-25, B0_ab94 200–214 sınıf doğruluğuna göre sıralandı (tur 1 tanımı). Güven − doğruluk 135/135 koşumda < 0 (taban az-güvenli).
ECE hiçbir hücrede 0.321'i aşmıyor → kalibrasyon bayrağı yok.

- **B − C:** NLL her G'de düşük (−0.106 / −0.051 / −0.035; p 2.5e-14 / 6.9e-14 / 1.6e-8). ECE −0.020 / −0.015 / −0.010. Logit boşluğu +0.15 @T.
  Train acc +4.5 / +1.3 / +0.7 pt. Kazanç zor sınıflarda yoğun: ½T'de zor-25 +2.49 (p 5e-6), kolay-25 +0.91; T'de +0.74 (p 0.016) ve +0.57; 2T'de +0.28 (p 0.22) ve +0.35.
  TTA kazancı farkı T'de +0.02 pp. Yani doğruluk kazancı TTA'dan değil, TTA'sız modelden geliyor: notta Δ T'de +0.61.
  **Okuma:** B'nin kazancı adım sayısı (924 vs 423) ve adım boyunun eksik uyumu azaltmasıyla tutarlı. Bütçe büyüdükçe uyum doyuyor (train 94 %) ve kazanç küçülüyor.
- **A − B:** ½T ve T'de belirgin eksik uyum var: train acc −24.8 pt / −6.0 pt, zor-25 −19.1 / −5.8, NLL +0.59 / +0.11. ½T'de tahmin dağılımı bozuk (en az tahmin edilen sınıf 17.3 / 50).
  2T'de fark kayboluyor: train −1.1 pt, NLL −0.026, zor-25 −0.30 (p 0.35). TTA kazancı A'da sistematik olarak düşük (−0.54 / −0.71 pp @T / 2T); bu, H04'teki gözlemle aynı.
  **Okuma:** genişlik sabit T'de epoch'u 2.4–2.6× azaltıyor (T'de 4.06, ½T'de 1.93 epoch). Kısa bölgede maliyet eksik uyum olarak ödeniyor. H04'ün sınır fazlası (+1.74, 141 s) yalnız uzun bütçede geri geliyor.
  Bu, H04'ün kazancının "uzun bütçede genişlik epoch'tan verimli" okumasını (tahlil-tur2-3 §2b) destekliyor, "genişliğin sürücüsü K" okumasını desteklemiyor.

## 6. Duman, ön-uçuş ve sürüklenme (karar dışı) — `onucus_duman_surukleme.csv`

| Koşum | s900 | s901 | Bant / referans |
|---|---|---|---|
| `B0_ab94_surukleme` | 0.6920 | — | [0.677, 0.707] ✓; tur 1–3 ile **bit-aynı** |
| `H05_hl10_surukleme` | **0.7206** | — | [0.706, 0.736] ✓; tur 1–2 değeri 0.7210 → **−0.04 pp, bit-aynı DEĞİL** |
| H11_B_g1 (ön-uçuş) | 0.7248 | 0.7218 | B tavanı 0.748 ✓ (duman s900: 0.7224 → aynı seed'de +0.24 pp fark) |
| H11_A_g1 (ön-uçuş) | 0.6838 | 0.6716 | duman s900 0.6838 (bit-aynı) |
| Duman: A@½T / A@T / B@T / C@T | 0.5240 / 0.6838 / 0.7224 / 0.7162 | — | ıraksama yok; A@½T epoch-1 alt_sinir kesmesi olmadı |

## 7. Kırmızı bayraklar ve sınırlılıklar

1. **C @T ebeveyninin 0.32 pp altında (eşleşmemiş, p 0.002). Bu yüzden C − B0 vekil farkı beklentinin altında kaldı (+2.07 < 2.2).** Seçimi etkilemez, çünkü seçim tamamen 300–314 içinde seed-eşli.
   Olası nedenler ayrıştırılamıyor:
   - Ortak doldurucu C@T'ye 423 adım veriyor; H05_hl10 426 adım koşmuştu (şef kararı (1), 03:22).
   - Seed bloğu farkı (300–314 vs 100–214).
   - Küçük determinizm kayması (madde 5).
   Sonuç: B0'a göre bütün eşleşmemiş farklar ~0.3 pp düzeyinde blok/protokol belirsizliği taşır. Makaledeki "vs B0" sayıları K5'te B0 taze ve eşli koşulana kadar betimsel kalmalı.
2. **A @½T kararsız rejimde:**
   - std 4.85 pp (43.1–59.8), train acc 51 %.
   - 1.93 epoch, whiten_bias_epochs = 3'ün altında ve 169 adım (Ş6 muafiyeti).
   - Ön-kayıtlı ıraksama ölçütü (val < 0.02) tetiklenmedi, bu yüzden A S0'da düşmedi; S3'te elendi.
   - A @T std'si de yüksek: 1.16 pp, B'nin 3.2 katı.
   - Bilgi: A seçilseydi σ̂_d kuralı bu hücreyi F testinde ayırır ve n̂ = 6824 verirdi.
   - Makalede genişlik K-atamasının kısa bütçedeki etkisi "yıkıcı ve kararsız" diye, seed dağılımıyla birlikte raporlanmalı.
3. **Alt-toplamsallık ve bütçeyle küçülme (H05 × H08 / H09 etkileşimi):**
   - B − C @T = +0.62 pp. H09 ve H08'in H05'siz ölçülen marjinallerinin toplamı 0.94–1.21 pp (H09 ablasyon Δ_A +0.40 ya da H09 +0.67, artı H08 +0.544). Yani birleşim, toplamın kabaca yarısını veriyor.
   - Yıkıcı etkileşim görülmedi: B her G'de C'nin üstünde. Etkin head çarpanı 20 rejimi B'de zarar üretmedi; NLL ve ECE iyileşti.
   - Kazanç bütçeyle küçülüyor: +1.65 / +0.62 / +0.34. **2T'deki fark sınırda:** GA alt ucu +0.04, p 0.030, Holm-9 0.060, 10/15 seed pozitif.
   - R = B'nin 2T avantajını "küçük ve belirsiz" diye yazmak gerekir. Bu durum Â koşulunu etkilemiyor (Â +0.81).
4. **Genişlik 2T'de nötr ya da hafif pozitif:** A − B @2T +0.12 [−0.17, +0.40], A − C @2T +0.46 [+0.11, +0.81]. Kural T_94'ü birincil saydığı için seçim sonucunu değiştirmez.
   Ancak "genişlik zararlı" ifadesi **yalnız ½T ve T_94 için** geçerlidir. 2T'de B ile ayırt edilemiyor. Bu ifade makalede kapsamıyla birlikte yazılmalı.
5. **Determinizm:**
   - `H05_hl10` s900 sürüklenmesi 0.7206; tur 1–2'de üç kez 0.7210 ölçülmüştü (−2 görüntü; ±0.015 bandı içinde, B0 bit-aynı).
   - B@T s900 duman ile ön-uçuş arasında +0.24 pp fark var. Yani b512/head-lr varyantı bit-deterministik değil.
   - `orkestrasyon_durumu.md` 03:22'deki "sürüklenme kolu bit-aynı" ifadesi H05 için tam doğru değil. Düzeltme önerilir.
   - Eşleştirilmiş tasarım (aynı kuyruk, serpiştirilmiş) etkilenmiyor.
6. **"Görülmemiş" eşiğine yakınlık:** C@½T r = 0.1147, eşik 0.119'un %96'sı. Arıza imzası aranıp bulunmadı:
   - Param ve süre bantta.
   - Train acc 71.7 % > val 65.9 % (sızıntı imzası yok).
   - Vekil 26.78 s koşmuştu, yani yanlılık adayların aleyhine.
   - Doz-yanıt monoton: ½T'den 2T'ye Δ küçülüyor.
   Eşik tetiklenmediği için İNCELE yok.
7. **σ̂_d duyarlılığı (bilgi):** C'nin hücreleriyle kural n̂ = 45 > 40 verirdi (C@½T sd 0.50). Kural seçilen adayla işletildiği için bu değer resmî değil, yalnız raporlanır.
8. **Bütçe:** A aşaması 1.39 GPU-sa sürdü (plan 1.261, +10 %). Tur 4 toplamı 3.97 GPU-sa (plan ≈4.0) ✓.

## 8. σ̂_d kuralı (ON-KAYIT §5, mekanik; seçilen aday B) — `sigma_hucre_secilen.csv`

| Hücre | n | sd (pp) | F | p_F (tek yönlü) | eşik 0.05/6 |
|---|---|---|---|---|---|
| B0_ab94 @T_94 (100–104 ∪ 200–214) | 20 | 0.287 | 0.71 | 0.80 | 0.0083 |
| H03_ep0p5x @½T (200–214) | 15 | 0.425 | 1.88 | 0.042 | ✗ |
| H03_ep2x @2T (200–214) | 15 | 0.301 | 0.80 | 0.67 | ✗ |
| H11_B_g05 @26.21 (300–314) | 15 | 0.356 | 1.19 | 0.30 | ✗ |
| H11_B_g1 @52.42 (300–314) | 15 | 0.360 | 1.22 | 0.28 | ✗ |
| H11_B_g2 @104.84 (300–314) | 15 | 0.238 | 0.47 | 0.94 | ✗ |

- Anlamlı büyük hücre yok, bu yüzden havuz kullanılır: **s\* = 0.331 pp → σ̂_d = √2·s\* = 0.468 pp → n̂ = 36 ≤ 40 → K5 n = 40** (aşağı çekilmez).
  **n̂ > 40 DEĞİL** → kullanıcı bildirimi gerekmez.
- Güç (`guc_hesabi.guc_mc`, n=40, gerçek fark 0.3 pp, α_H = 0.05/9, MC 20 000): t-gücü 0.86, birleşik "Doğrulandı" gücü 0.50, birleşik %80 MDE **0.362 pp**.
- **n_uç = 69 değişmedi.** `muhur.n_uc_denetimi`, H03 hücreleriyle formülden 69 veriyor; tur 4 bu hücreleri değiştirmiyor.
- Ampirik eşleştirilmiş sd_d (300–314): B−C @T 0.34, @½T 0.67, @2T 0.55 pp. Kural eşleme kazancı varsaymıyor.

## 9. N_dev ve bütçe — `n_dev_tur4.json`, `butce_tur4.csv`

- **N_dev = 497** (`n_dev_say.py --baslangic 2026-10-19T07:35:00 --G 26.21 52.42 104.84`; açık uçlu ara sayım, bitiş yok). TUR4-PLAN §2 beklentisi ≈497 ✓.
  - Dökümü: 362 (tur 1–3) + 135 (tur 4).
  - **G dökümü ½T / T / 2T: 90 / 283 / 124** (plan 90/283/124 ✓). GPU-sa 1.52 / 6.82 / 5.23.
  - Geliştirme GPU-sa 13.57 (KAL2 ek-dahil 47 koşum, 0.96 GPU-sa).
  - Dışlanan: zaman öncesi 173, ön-uçuş seed 60, rc≠0 1, veri_degil 41. G atama dışı 0. Uyarı yok.
  - Mühürde `--bitis <mühür anı>` ile yeniden sayılmalı (`muhur.py hazirla` bunu yapar). Arada yeni koşum olmazsa sonuç aynı kalır.
- Tur 4 duvarı: `k4-tur4` 141 koşum 3.88 GPU-sa (analiz dışı s900/901: 0.15), duman 0.10. Toplam **3.97**.
  Aday başına (aşama 3) C 1.168 · B 1.168 · A 1.390. K4 toplamı (tur 1–4) ≈ 10.32 + 3.97 = **14.29 GPU-sa** (plan ≈14.4).
- Durma sayacı: seçilen adayın T_94'te B0 vekiline göre farkı +2.69 pp (≥ 0.3; eşleşmemiş). Sayaç 2/2 olmadı. Sıradaki adım zaten mühür (ON-KAYIT §9 birleşim istisnası).

---

## Yönetici özeti

1. H11 için 135/135 koşum geçerli: süre G ±%5, termal temiz, ıraksama 0. S0'da aday düşmedi.
2. **S2:** B − C @T_94 = **+0.621 pp [0.433, 0.810], p = 5.5e-6**, Â = +0.809 ≥ 0 → **cari = B**.
3. **S3:** A − B @T_94 = **−3.53 pp [−4.19, −2.87]**, Â = −5.75 → A geçmedi. Ayrıca "genişlik birleşimde zararlı" bulgusu yazılır (D ≤ −0.3, p 1.6e-8).
4. **R = B** = {head lr m=10, batch 512, lr 23.0, w=1} + Φ_T. Kart hipotezi **TUT**, genişlik hipotezi **ÖLDÜR**. **Birincil öngörüler (R = B, A reddedilir) tuttu.**
5. B'nin kazancı bütçeyle küçülüyor: ½T +1.65, T +0.62, 2T +0.34 (sınırda; Holm-9 0.06). Birleşim toplamsal değil (bileşen marjinallerinin ~yarısı). Yıkıcı etkileşim yok.
6. σ̂_d (B hücreleriyle) 0.468 pp → **n̂ = 36 ≤ 40 → K5 n = 40**. n_uç = 69 değişmedi. **N_dev = 497** (G 90/283/124).
7. Bayraklar: C@T ebeveyninin 0.32 pp altında (eşleşmemiş; vekil farkları ~0.3 pp belirsiz); A@½T kararsız (sd 4.85); B−C 2T'de sınırda;
   H05 s900 bit-aynılığı kayboldu (−0.04 pp, bant içinde); C@½T "görülmemiş" eşiğinin %96'sında (tetiklenmedi).

## Şefe öneriler

1. `muhur.py hazirla --aday B --tahlil sonuclar/tahlil-tur4.md` (bitiş = mühür anı). ON-KAYIT §3.2'nin H04 satırı şöyle yazılmalı:
   "K-ataması H11-A'da yanlışlandı (T_94 −3.53 pp, Â −5.75). Genişlik Φ_T'de reçete (w=1)." K5 ablasyonu: R − head lr, R − batch, R − lr (R − genişlik yok).
2. §10 madde 24'e şunlar eklenmeli:
   - C@T'nin ortak doldurucu nedeniyle 423 adım alması ve ebeveynine göre eşleşmemiş −0.32 pp farkı.
   - A@½T'nin ıraksama ölçütünü geçen ama kararsız rejimi.
   - H05 s900 sürüklenmesindeki −0.04 pp (bit-aynılık kaybı).
3. Makale: "genişlik zararlı" ifadesi ½T ve T_94 ile sınırlanmalı (2T'de A ≈ B). B'nin 2T avantajı "küçük, sınırda" diye yazılmalı.
   Bileşen-birleşim tablosunda toplamsal öngörüyle ölçülen değer yan yana verilmeli.

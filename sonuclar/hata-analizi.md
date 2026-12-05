# K3.5 Hata Analizi — airbench reçeteleri CIFAR-10 → CIFAR-100 (naif port B0)

*deney-tahlilci, mod 1 (hata-analizi), 2026-10-19, GPU'suz. Bütün sayılar koşum dosyalarından `scripts/hata_kirilim.py` ile
hesaplandı (yeniden üretim: `"$PY" scripts/hata_kirilim.py`; çıktı `sonuclar/hata-analizi/*.csv` + `ozet.json`). Kartlara ve ön kayda
dokunulmadı; öneriler yalnız bu raporda.*

**Girdi ve gizlilik beyanı.**
- **Okunan koşumlar:**
  - CIFAR-10 replikasyonu: `*_rep94_c10_s0..24` (n=25) ve `*_rep94muon_c10_s0..9` (n=10). Metrikleri CIFAR-10 resmî testinde, replikasyon protokolüyle hesaplanmış `test_*` alanları.
  - CIFAR-100 VAL (5k, train'den ayrılmış): `*_B0_{ab94,ab94muon,ab95v2,ab96faster,ab96}_s0..4` (n=5/kol), `*_B1_uzun_s0..2` (n=3) ve `*_KAL2_w*` (CIFAR-100, 47 koşum).
- **Analize alınmayanlar:** Ön-uçuş (900/901) ve duman koşumları analiz dışında. ab95 için yalnız `B0_ab95v2` kullanıldı; eski `B0_ab95`'in doğruluğu 4/5 seed'de v2 ile bit-aynı, süresi yapıntılı olduğu için kullanılmadı.
- **Hiç açılmayanlar:** Betik, dizin adında `tiny|in32|imagenet` geçen koşumları açmadan eler; Tiny/IN32 koşumlarının hiçbir alanı okunmadı. CIFAR-100 testine dokunulmadı.
- **coarse.pt kullanımı:** `data/hazir/cifar100/coarse.pt` dosyasından yalnız `fine_to_coarse` ve `coarse_classes` alındı. Dosya yüklenirken `test_coarse` da belleğe geldi, ama hiç kullanılmadı ve hemen silindi.
- **Süper-sınıf eşlemesinin kaynağı:** CIFAR-100'ün standart 20 kaba sınıfı, Krizhevsky 2009'da yayımlanan `cifar-100-python` dosyasının `coarse_labels` alanı. `veri_hazirla_cifar.py` bu eşlemeyi train/test'te tutarlı olarak doğruladı (sha256 `9c48c791…`, data_manifest.md satır 43). Her süper-sınıfta 5 ince sınıf var. Val'de her sınıftan tam 50 görüntü var (5 seed × 50 = süper-sınıf başına 1 250 tahmin).
- **Tutarlılık denetimleri:**
  - `preds.pt`'den yeniden hesaplanan sınıf doğrulukları `alt_grup` ile birebir aynı (betikte assert ile denetleniyor).
  - Yeniden hesaplanan ECE (15 kutu) `val_ece` ile aynı: ab94 0.2707 / 0.2707.
  - KAL2 `w1_b1024_t2_e9.9_s0` hücresinin iki koşumundan biri (`20261019-054703`, B2 varyant dosyası, varsayılan değerlerle) `B0_ab94_s0` ile bit-aynı çıktı: 0.6928 / notta 0.6830 / son-batch train 0.8008. Diğeri (`20261019-050012`) 0.6954 verdi; aynı-seed nondeterminizmi, bkz. §7. Varyant dosyası varsayılanlarda ebeveynle eşdeğer.

---

## 1. Kol bazında CIFAR-10 → CIFAR-100 düşüşü

### 1a. Ölçülen kol özeti (CIFAR-100 val; kaynak `sonuclar/hata-analizi/kol_ozet.csv`)

| Kol | n | val_acc ort ± std (pp) | %95 GA (t) | notta | TTA kazancı ± std | NLL | ECE | ort. güven | T_opt | NLL@T_opt | train (son batch) | T medyan (s) | adım | epoch | derleme |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0_ab94 | 5 | 69.48 ± 0.19 | [69.24, 69.71] | 67.69 | +1.78 ± 0.51 | 1.494 | 0.271 | 0.424 | 0.54 | 1.112 | 79.9 | 52.42 | 426 | 9.9 | hayır |
| B0_ab94muon | 5 | 66.81 ± 0.39 | [66.32, 67.29] | 64.96 | +1.85 ± 0.29 | 1.642 | 0.298 | 0.370 | 0.50 | 1.195 | 76.0 | 16.40 | 176 | 8 | evet |
| B0_ab95v2 | 5 | 74.54 ± 0.40 | [74.05, 75.03] | 72.81 | +1.73 ± 0.21 | 1.343 | 0.265 | 0.480 | 0.55 | 0.977 | 94.2 | 174.94 | 645 | 15 | hayır |
| B0_ab96faster | 5 | 74.97 ± 0.37 | [74.51, 75.44] | 73.37 | +1.60 ± 0.33 | 1.199 | 0.212 | 0.538 | 0.60 | 0.923 | 91.1 | 166.60 | 1935 | 45 | evet |
| B0_ab96 | 5 | 78.25 ± 0.38 | [77.78, 78.73] | 76.72 | +1.53 ± 0.23 | 1.115 | 0.222 | 0.561 | 0.62 | 0.844 | 95.7 | 638.57 | 1591 | 37 | hayır |
| B1_uzun (ResNet-18) | 3 | 75.65 ± 0.13 | [75.32, 75.98] | (tta 0) | 0 | 0.973 | 0.059 | 0.805 | 1.08 | 0.967 | — | 2349.06 | 70400 | 200 | evet |
| *CIFAR-10 test: rep94* | 25 | 93.99 ± 0.14 | [93.93, 94.05] | 93.32 | +0.67 ± 0.14 | 0.392 | 0.201 | 0.739 | 0.48 | 0.189 | 97.9 | 59.64 | 476 | 9.9 | hayır |
| *CIFAR-10 test: rep94muon* | 10 | 94.02 ± 0.12 | [93.94, 94.11] | 93.16 | +0.86 ± 0.16 | 0.402 | 0.208 | 0.733 | 0.47 | 0.189 | 97.6 | 19.57 | 200 | 8 | evet |

- **Sütunların anlamı:**
  - "TTA kazancı" = val_acc − val_acc_notta. Aynı koşum içinde ölçülür, yani eşleştirilmiştir.
  - "train (son batch)" = stdout'taki son epoch'un son batch'inin doğruluğu. Augmentasyonlu ve tek batch'lik (≈1024 örnek) bir ölçüm, kaba bir göstergedir. ab96 ve faster'da batch'e cutout uygulanıyor.
  - "T_opt": val NLL'yi en aza indiren sıcaklık. Örneklem-içi uydurulduğu için yalnız betimseldir.
  - "derleme": `torch.compile` açık mı (k3-derle kararı). Süreler bu yüzden kollar arasında doğrudan karşılaştırılamaz; bkz. §5c.
- **Tepe bellek (MB):** ab94 3626, muon 3678, ab95v2 3052, faster 2377, ab96 4862, B1 739.
- **Tahmini FLOP:** ab94 3.16e14, muon 2.56e14, ab95v2 1.21e15, faster 2.81e15, ab96 4.44e15, B1 3.00e16.

### 1b. Düşüş ve göreli hata (CIFAR-10 sütunu: ab94/muon bizim ölçümümüz, diğerleri literatür)

| Kol | CIFAR-10 test (kaynak) | CIFAR-100 val (n=5) | Düşüş (pt) | Hata C10 → C100 (%) | Hata çarpanı | Göreli hata / ab94 — C10 | Göreli hata / ab94 — C100 |
|---|---|---|---|---|---|---|---|
| ab94 | 93.99 (ölçülen, n=25) | 69.48 | −24.52 | 6.01 → 30.52 | **5.08×** | 1 | 1 |
| ab94muon | 94.02 (ölçülen, n=10) | 66.81 | −27.22 | 5.98 → 33.19 | **5.55×** | 0.995 | **1.087** |
| ab95 | 95.01 (README, n=200; KURULUM §4) | 74.54 | −20.47 | 4.99 → 25.46 | 5.10× | 0.831 | 0.834 |
| ab96faster | 96.00 (README, n=200) | 74.97 | −21.03 | 4.00 → 25.03 | **6.26×** | 0.666 | **0.820** |
| ab96 | 96.03 (README, n=400) | 78.25 | −17.78 | 3.97 → 21.75 | 5.48× | 0.661 | 0.713 |

**Okuma (ölçülmüş):**
- **Yalnız epoch/genişlik ölçekleyen kollar göreli hatada neredeyse aynen aktarılıyor.** ab94→ab95 hatayı CIFAR-10'da 0.831×, CIFAR-100'de 0.834× oranında azaltıyor. ab96'da kayıp küçük: 0.661×'e karşı 0.713×.
- **Kaybın asıl kaynağı CIFAR-10'a özgü "hız hileleri".**
  - Muon: CIFAR-10'da ab94'e eşit (0.995×), CIFAR-100'de %8.7 daha fazla hata (1.087×).
  - faster (vekil ağla veri filtreleme + derleme): CIFAR-10'da ab96'ya eşit (96.00 / 96.03), CIFAR-100'de ab96'dan −3.28 pt geride. Eşleştirilmiş GA [−3.65, −2.91], n=5. Hata çarpanı 6.26×.
- Uyarı (C10 karşılaştırma tabanı): ab95, ab96 ve faster'ın CIFAR-10 değerleri literatürden (A100, farklı torch sürümü). ab94 ve muon'da bizim replikasyonumuz literatürle 0.03 pt içinde tuttu (replikasyon_rep94*.md). Bu yüzden bu tabanı makul sayıyoruz, ama ölçülmüş değil.
- Uyarı (split farkı): CIFAR-10 sütunu resmî testten, CIFAR-100 sütunu train'den ayrılmış 5k val'den geliyor.

---

## 2. "CIFAR-10'da ab94 ≈ muon, CIFAR-100'de muon −2.7 pt" — ne kadar sağlam?

| Karşılaştırma | n | Ortalama fark (pp) | %95 GA | p (t) | Not |
|---|---|---|---|---|---|
| C100 muon − ab94, seed-eşli (0–4) | 5 | **−2.67** | [−3.31, −2.03] | 0.0003 | Seed farkları −2.24, −2.90, −3.08, −2.00, −3.12; 5/5 negatif |
| C100 muon − ab94, eşleşmesiz (Welch) | 5+5 | −2.67 | [−3.15, −2.19] | — | Seed eşlemesi kazanç sağlamıyor (§4) |
| C10 muon − ab94, seed-eşli (0–9) | 10 | +0.04 | [−0.09, +0.16] | 0.51 | Fark yok |
| Fark-farkı (C100 Δ − C10 Δ), Welch | 5 / 10 | **−2.70** | [−3.34, −2.07] | — | df ≈ 4.4 |

- **Derleme açıklama değil.** Aynı seed'de derleme muon doğruluğunu +0.24 pp değiştirdi: `DERLE_muon_evet_s900` 0.6724 / `hayir_s900` 0.6700 (n=1).
- **Muon'un bu makinedeki hız avantajının tamamı derlemeden geliyor.** Derlemesiz muon CIFAR-100'de 50.53 s sürüyor (`DERLE_muon_hayir_s900`, n=1); bu, ab94'ün 52.42 s'sinin 0.96×'ü. Yani eşit derleme koşulunda muon aşağı yukarı aynı sürede 2.7 pt daha kötü.
- **Muon'un varyansı arttı.** CIFAR-100 seed std'si 0.39 pp, CIFAR-10'da 0.12 pp: 3.2× (F=10.4, df (4, 9), p<0.01). ab94'te bu oran yalnız 1.33× (anlamlı değil).
- **Mekanizma ipuçları:**
  - *Adım sayısı:* Muon CIFAR-100'de yalnız 176 adım atıyor (batch 2000, drop_last). CIFAR-10'da 200, ab94'te 426. Bu, §6'daki "küçük batch = daha çok adım = daha iyi" sinyaliyle tutarlı.
  - *Açığın sınıflara dağılımı (sinif_kirilim.csv):* Kayıp zor sınıflarda yoğunlaşıyor. ab94 sınıf doğruluğu ile muon farkı arasındaki korelasyon r=+0.41. En kötü 25 sınıf toplam açığın %53'ünü taşıyor. Süper-sınıf bazında: small_mammals −12.3, people −7.6, aquatic_mammals −5.3, reptiles −3.7 pt. Tek artı: vehicles_1 +2.2 pt.
  - *Hata türü:* Süper-sınıf içi hata +1.37 pt, süper-sınıflar arası +1.30 pt arttı; iki türe de eşit yayılıyor.
- **Hüküm:** Bulgu, n=5'in izin verdiği ölçüde sağlam (GA sıfırdan 2 pt uzakta, 5/5 seed aynı yönde). Yine de "keşif" düzeyindedir; doğrulayıcı test yalnız K5'te yapılabilir.

---

## 3. Sınıf ve süper-sınıf kırılımı (CIFAR-100 val; `sinif_kirilim.csv`, `superclass_kirilim.csv`, `karisiklik_cift.csv`)

### 3a. Sınıf zorluğu gerçek ve kollar arasında tutarlı
- **Sınıf farkları gürültü değil.** ab94'te sınıf doğruluklarının (5 seed ortalaması) sınıflar arası std'si **14.4 pt**. Aynı ortalamanın seed gürültüsü (5-seed SE'lerinin karesel ortalaması) yalnız 1.7 pt.
  - ab94 dağılımı: 10 sınıf <%50, 25 sınıf <%60, 5 sınıf ≥%90.
  - ab96'da aynı sayılar 2 / 8 / 16.
- **İç güvenilirlik:** ab94'te seed {0,1} ile {2,3,4} ortalamalarının sınıf sıralaması Spearman ρ = 0.97.
- **Kollar arası tutarlılık:** Sınıf sıralamalarının Spearman ρ'su 0.88–0.97 (faster en farklı kol); süper-sınıf sıralamalarında 0.83–0.99.
- Uyarı: Her sınıfta yalnız 50 val görüntüsü var. Görüntü örnekleme belirsizliği sınıf başına yaklaşık ±6.5 pt; aynı görüntüler bütün kollarda kullanıldığı için kollar arası karşılaştırmayı bozmaz.

**En kötü 12 sınıf (ab94'e göre), 5-seed ortalaması, %:**

| Sınıf | Süper-sınıf | ab94 (±seed std) | muon | ab95v2 | faster | ab96 | B1 | ab94'te en sık karıştığı (aynı süper?) |
|---|---|---|---|---|---|---|---|---|
| seal | aquatic_mammals | 23.2 ± 3.0 | 19.2 | 40.4 | 50.8 | 47.2 | 36.7 | bear (hayır) |
| otter | aquatic_mammals | 26.4 ± 8.6 | 17.2 | 52.0 | 54.8 | 56.4 | 51.3 | seal (evet) |
| lizard | reptiles | 42.4 ± 1.7 | 29.6 | 49.2 | 52.0 | 55.6 | 52.0 | crocodile (evet) |
| mouse | small_mammals | 42.8 ± 4.4 | 28.0 | 56.0 | 58.4 | 64.0 | 63.3 | shrew (evet) |
| girl | people | 43.6 ± 4.3 | 24.8 | 48.8 | 42.0 | 49.2 | 51.3 | woman (evet) |
| bear | large_carnivores | 44.4 ± 3.6 | 34.0 | 65.2 | 60.4 | 66.8 | 59.3 | cattle (hayır) |
| bowl | food_containers | 46.4 ± 7.0 | 43.2 | 53.6 | 54.4 | 56.4 | 50.0 | plate (evet) |
| couch | household_furniture | 46.4 ± 4.3 | 44.8 | 60.0 | 68.0 | 64.0 | 64.0 | bed (evet) |
| rabbit | small_mammals | 48.4 ± 3.0 | 30.8 | 59.6 | 59.2 | 59.2 | 58.0 | kangaroo (hayır) |
| boy | people | 49.6 ± 1.7 | 42.8 | 56.4 | 50.0 | 55.6 | 48.7 | baby (evet) |
| crab | non-insect_invertebrates | 50.0 ± 1.4 | 56.0 | 57.2 | 61.6 | 72.8 | 68.7 | lobster (evet) |
| man | people | 52.4 ± 3.3 | 40.0 | 52.8 | 55.6 | 58.0 | 51.3 | woman (evet) |

- **En iyi sınıflar:** wardrobe 96.0, bicycle 93.2, chair 90.8, skunk 90.4, road 90.0, aquarium_fish 88.4. Bütün kollarda ≥%85.
- **Ek bütçenin kazancı zor sınıflara gidiyor.** ab94 sınıf doğruluğu ile ab96−ab94 farkı arasında r = −0.63. En kötü 25 sınıfın ortalama kazancı +13.4 pt, en iyi 25 sınıfınki +4.9 pt. En büyük kazançlar: otter +30, seal +24, crab +23, bear +22 pt.
- **Bütçe insan sınıflarını çözmüyor.** girl, boy ve man ab96'da da <%60; B1'de de öyle.

### 3b. Süper-sınıf: doğruluk ve hata türü (n = 5 seed × 250 görüntü = 1 250 tahmin/süper-sınıf/kol)

| Süper-sınıf | ab94 | muon | ab95v2 | faster | ab96 | B1 | ab94 kaba doğruluk | ab94 içi / arası hata (pt) | İç pay ab94 → ab96 |
|---|---|---|---|---|---|---|---|---|---|
| aquatic_mammals | **46.5** | 41.2 | 59.2 | 60.3 | 64.2 | 60.8 | 63.0 | 16.6 / **37.0** | 0.31 → 0.32 |
| people | **52.7** | 45.1 | 57.1 | 54.2 | 60.1 | 55.3 | 87.1 | **34.4** / 12.9 | 0.73 → 0.82 |
| small_mammals | 57.7 | 45.4 | 66.6 | 68.9 | 70.6 | 67.3 | 69.8 | 12.2 / 30.2 | 0.29 → 0.31 |
| reptiles | 57.9 | 54.2 | 63.0 | 66.6 | 68.4 | 64.9 | 67.1 | 9.2 / 32.9 | 0.22 → 0.21 |
| non-insect_invertebrates | 64.9 | 63.9 | 70.4 | 73.6 | 76.8 | 72.9 | 71.1 | 6.2 / 28.9 | 0.18 → 0.17 |
| fish | 66.3 | 63.9 | 71.4 | 68.2 | 73.0 | 72.7 | 75.2 | 8.9 / 24.8 | 0.26 → 0.26 |
| large_carnivores | 67.2 | 64.8 | 76.0 | 77.4 | 78.3 | 76.4 | 73.1 | 5.9 / 26.9 | 0.18 → 0.22 |
| large_omnivores_and_herbivores | 68.6 | 66.1 | 75.7 | 80.0 | 81.1 | 76.7 | 76.4 | 7.8 / 23.6 | 0.25 → 0.17 |
| insects | 70.0 | 67.7 | 71.5 | 73.3 | 76.2 | 71.6 | 77.0 | 7.0 / 23.0 | 0.23 → 0.34 |
| food_containers | 70.7 | 69.9 | 74.8 | 78.0 | 78.1 | 76.8 | 78.1 | 7.4 / 21.9 | 0.25 → 0.35 |
| trees | 71.5 | 71.8 | 75.4 | 69.7 | 78.6 | 77.2 | 94.4 | **22.9** / 5.6 | 0.80 → 0.79 |
| household_furniture | 74.3 | 73.8 | 81.4 | 83.4 | 82.7 | 83.9 | 87.8 | 13.4 / 12.2 | 0.52 → 0.57 |
| household_electrical_devices | 74.6 | 72.5 | 78.6 | 81.4 | 84.0 | 80.9 | 80.5 | 5.8 / 19.5 | 0.23 → 0.26 |
| flowers | 75.2 | 72.7 | 80.3 | 73.9 | 83.4 | 77.3 | 90.1 | 14.9 / 9.9 | 0.60 → 0.66 |
| fruit_and_vegetables | 75.3 | 73.8 | 77.9 | 77.9 | 82.6 | 82.3 | 84.7 | 9.4 / 15.3 | 0.38 → 0.44 |
| large_natural_outdoor_scenes | 77.8 | 76.1 | 79.8 | 77.1 | 81.3 | 80.0 | 89.8 | 12.0 / 10.2 | 0.54 → 0.51 |
| large_man-made_outdoor_things | 78.5 | 77.2 | 81.0 | 82.2 | 84.9 | 84.0 | 88.6 | 10.2 / 11.4 | 0.47 → 0.40 |
| vehicles_2 | 79.6 | 77.4 | 82.8 | 84.5 | 85.4 | 84.4 | 82.0 | 2.4 / 18.0 | 0.12 → 0.11 |
| vehicles_1 | 80.0 | 82.2 | 84.3 | 83.3 | 88.0 | 85.3 | 84.8 | 4.8 / 15.2 | 0.24 → 0.31 |
| medium_mammals | 80.2 | 76.4 | 83.6 | 85.5 | 87.1 | 82.3 | 82.2 | 2.0 / 17.8 | 0.10 → 0.11 |

**Kol düzeyinde süper-sınıf hata özeti (5 seed ort. ± std):**

| Kol | Kaba (20-sınıf) doğruluk | Süper-sınıf içi hata (örneklerin %'si) | Süper-sınıflar arası hata | Hatalar içinde iç pay |
|---|---|---|---|---|
| ab94 | 80.14 ± 0.52 | 10.67 ± 0.47 | 19.86 ± 0.52 | 0.350 ± 0.016 |
| muon | 78.85 ± 0.58 | 12.04 ± 0.29 | 21.15 ± 0.58 | 0.363 ± 0.011 |
| ab95v2 | 83.68 ± 0.25 | 9.14 ± 0.22 | 16.32 ± 0.25 | 0.359 ± 0.005 |
| faster | 85.32 ± 0.19 | 10.35 ± 0.25 | 14.68 ± 0.19 | 0.413 ± 0.005 |
| ab96 | 86.56 ± 0.26 | 8.30 ± 0.15 | 13.44 ± 0.26 | 0.382 ± 0.003 |
| B1 (n=3) | 84.69 ± 0.13 | 9.03 ± 0.08 | 15.31 ± 0.13 | 0.371 ± 0.003 |

**Okuma:**
- **Hata kütlesinin çoğu süper-sınıflar arası.** İç pay 0.35. Hatalar 99 yanlış sınıfa rastgele dağılsaydı bu pay 4/99 = 0.04 olurdu; gözlenen 8.7 kat daha yüksek, ama hataların 2/3'ü yine de süper-sınıflar arası.
- **Tek tek çiftlere bakınca tablo değişiyor.** En sık karışan 20 çiftin 16'sı süper-sınıf içi. Başlıcaları (seed başına karışma): girl↔woman 18.2, maple↔oak 14.4, dolphin↔whale 14.0, bed↔couch 13.0, baby↔boy 12.8, man↔woman 12.4. dolphin↔shark (13.8) süper-sınıflar arası. Yani iç-süper-sınıf hatası birkaç çiftte yoğunlaşıyor, arası hata ise çok sayıda çifte ince yayılmış.
- **İki ayrı hata modu var:**
  - (i) *İnce taneli, süper-sınıf içi:* people, trees, flowers, household_furniture. İç pay 0.52–0.80, kaba doğruluk %88–94.
  - (ii) *Kaba hayvan karışması, süper-sınıflar arası:* aquatic_mammals, small_mammals, reptiles, non-insect_invertebrates. Arası hata 29–37 pt.
- **Bütçe çoğunlukla mod (ii)'yi düzeltiyor.** ab94→ab96 kazancının 8.78 pt'sinin 6.42 pt'si (%73) süper-sınıflar arası hatanın azalmasından geliyor. Örnekler: aquatic +17.7, small_mammals +12.9 pt. İnce taneli modun kazancı küçük: people +7.4, trees +7.1 pt. Bu yüzden bütçe arttıkça iç pay yükseliyor (0.35 → 0.38; faster'da 0.41).
- **SIRALAMA koşulu tetiklenmedi.** "Hata süper-sınıf içinde yoğunsa H02/H05 yukarı" koşulu için iç pay 0.35'tir; ölçülen hata kütlesi süper-sınıf içinde yoğun değil.

---

## 4. Kalibrasyon (`kol_ozet.csv`, `guven_histogram.csv`)

**Bütün airbench kolları belirgin biçimde AZ GÜVENLİ.** B1 (label smoothing yok, 200 epoch) ise hafif aşırı güvenli.

| Kol (veri) | n | Ortalama güven − doğruluk | ECE₁₅ | T_opt | NLL → NLL@T_opt | Doğru tahminlerde medyan logit boşluğu | LS optimum boşluğu log(K(1−ε)/ε+1) |
|---|---|---|---|---|---|---|---|
| ab94 (C10 test) | 25 | −0.201 | 0.201 | 0.48 | 0.392 → 0.189 (−52%) | **3.65** | 3.71 (K=10) |
| muon (C10 test) | 10 | −0.208 | 0.208 | 0.47 | 0.402 → 0.189 | 3.63 | 3.71 |
| ab94 (C100 val) | 5 | **−0.271** | 0.271 | 0.54 | 1.494 → 1.112 (−26%) | **5.21** | **5.99** (K=100) |
| muon (C100) | 5 | −0.298 | 0.298 | 0.50 | 1.642 → 1.195 | 4.97 | 5.99 |
| ab95v2 (C100) | 5 | −0.265 | 0.265 | 0.55 | 1.343 → 0.977 | 5.34 | 5.99 |
| faster (C100) | 5 | −0.212 | 0.212 | 0.60 | 1.199 → 0.923 | 5.72 | 5.99 |
| ab96 (C100) | 5 | −0.222 | 0.222 | 0.62 | 1.115 → 0.844 | 5.62 | 5.99 |
| B1 (C100, LS yok) | 3 | **+0.049** | 0.059 | 1.08 | 0.973 → 0.967 | 11.03 | (LS yok) |

- **Logit boşluğunun tanımı:** TTA logitlerinde (en yüksek logit − diğerlerinin ortalaması), yalnız doğru tahminlerde medyan. PyTorch LS'in optimum boşluğu ise log(K(1−ε)/ε+1) (He 2019 §5.2; H02 kartı): ε=0.2 için K=10'da 3.71, K=100'de 5.99.
- **Güven histogramı (ab94, CIFAR-100, 5 seed havuzu):**
  - Tahminlerin %41.9'u <0.3 güvende.
  - Yalnız %5.2'si >0.9 güvende; bu kutunun doğruluğu %100.
  - 0.2–0.3 kutusunda doğruluk %60, güven %25.
- **Karşılaştırma histogramları:** CIFAR-10'da (seed 0) tahminlerin %46'sı 0.8–0.9 kutusunda yığılıyor; bu, LS tavanına (0.82) denk. B1'de tahminlerin %59.6'sı >0.9 güvende ve o kutunun doğruluğu %94.

**H02 için ipucu (ölçülmüş + yorum):**
1. **CIFAR-10'da LS hedefi doymuş.** Ölçülen boşluk 3.65; LS optimumu 3.71 (%98). Model güvenini LS'in koyduğu tavana kadar çıkarıyor.
2. **CIFAR-100'de LS hedefi doymamış.** ab94 boşluğu 5.21 < 5.99 (%87). Bütçe arttıkça boşluk optimuma yaklaşıyor (ab96 5.62, faster 5.72). *Yorum:* Kısa bütçede güveni sınırlayan şey LS'in kendisi değil, eksik uyum. LS tavanı ancak ab96 bütçesinde bağlayıcı hâle geliyor. Bu, ε'nin etkisinin bütçeye bağlı olduğunu düşündürüyor (H02×H03 etkileşimi).
3. **F3 öngörüsü (ε = 0.714) bu veriyle zayıflıyor.** F3'ün hedef boşluğu 3.71. Bu, CIFAR-100 modelinin ab94 bütçesinde zaten ulaştığı 5.21'in **altında**; yani F3 logitleri aktif olarak sıkıştırır ve az-güveni derinleştirir. Bu bir mekanizma tahminidir; ε=0.714'ün doğruluk etkisi ölçülmedi.
4. **Kalibrasyon NLL'nin büyük kısmını açıklıyor.** Az-güven bütün airbench kollarında ve iki veride de var; dolayısıyla CIFAR-100'e özgü değil, reçeteye ait (LS 0.2 + düşük logit ölçeği). Sıcaklık ölçekleme CIFAR-100 NLL'sini %26 düşürüyor (1.494 → 1.112).
5. **K4c tur tahlili uyarısı:** Herhangi bir ε veya head-lr değişikliği ECE'yi büyük oranda oynatır. "ECE bedeli" kırmızı bayrağı bu tabana göre (ECE 0.27, az-güven yönlü) yorumlanmalı. Ayrıca H05'in "aşırı güven" endişesi bu tabanda geçersiz: logit ölçeğinin artması ECE'yi *düşürür*.

---

## 5. Seed varyansı, σ_d ve güç (ON-KAYIT §5 `[MÜHÜR-ÖNCESİ: σ_d ölçümü ve n]`)

| Ölçü | Değer | n / df | Kaynak |
|---|---|---|---|
| ab94 run-std, CIFAR-100 | 0.188 pp | %95 GA [0.113, 0.562]; n=5 | B0_ab94_s0..4 |
| ab94 run-std, CIFAR-10 | 0.142 pp | n=25 (literatür 0.128, Tablo 4) | rep94 |
| CIFAR-100 / CIFAR-10 std oranı | ab94 **1.33×** (F=1.75, ns); muon **3.2×** (F=10.4, p<0.01) | — | — |
| Havuzlanmış run-std (5 airbench kolu, CIFAR-100) | **0.355 pp** | df=20; %95 GA [0.272, 0.513] | B0_* |
| Literatür beklentisi | ~0.2–0.3 pp | — | literatur-cipa §5.1 (DeVries ResNet-18 0.31; ResNet9 0.25) |
| Kollar arası seed-eşli fark std'si (10 çift) | ortalama 0.43, aralık 0.26–0.52 pp | n=5 | `ozet.json:ciftler_c100` |
| Seed indeksine göre kollar arası korelasyon | C100: ab94 ile diğer kollar −0.48 … −0.58 (n=5); C10 ab94~muon +0.34 (n=10) | — | — |

**Önemli tasarım bulgusu:** Farklı kollarda aynı seed indeksinin ortak bir rastlantısallık taşıdığına dair kanıt yok. Seed eşlemesi varyansı küçültmüyor, dolayısıyla σ_d ≈ √2·σ_run alınmalı. ON-KAYIT §5'teki seed-eşli t-testi yine geçerli, ama "eşleme gücü artırır" varsayımına dayanılmamalı.

**Önerilen σ_d ve n** (ön kayıt formülü: n = max(25, ⌈((t_{1−α_H/2} + t_{0.80})·σ_d/δ)²⌉), α_H = 0.05/9, δ = 0.3 pp; hesap `istatistik.seed_sayisi`):

| σ_d tanımı | σ_d (pp) | n | Not |
|---|---|---|---|
| **Kuralın harfi: "en kötü kol çifti"** (ab95v2 − ab94) | **0.52** | **43** | n=5'ten; tek yönlü %95 üst sınır 1.25 pp → n=231 (n=5 çok belirsiz) |
| √2 × havuzlanmış σ (0.355) | 0.50 | 40 | df=20, daha kararlı; σ'nın %95 üst sınırıyla (0.482) σ_d=0.68 → n=71 |
| √2 × σ_ab94 (0.188) | 0.27 | 25 | Taban 25 bağlayıcı; ab94'ün düşük std'si diğer kollardan anlamlı farklı değil (F≈4, df (4,4), ns) |

**Öneri (şefin kararı):**
- Mühür için **σ_d = 0.50 pp, n = 40** (havuzlanmış tahmin, kuralın "en kötü çift" ruhuna yakın). Kuralın harfi n=43 verir.
- K4'te 15-seed ebeveyn + kart koşumları gelince σ_d yeniden ölçülmeli (df ≥ 14) ve mühürde o değer kullanılmalı.
- Bütçe etkisi: n = 25 → 40 iken K5 CIFAR-100 maliyeti 1.6× olur (SIRALAMA §4 tahmini 7.5 → ≈12 GPU-sa @60 s).

**SIRALAMA §3 koşullu kuralı tetiklendi.** Koşul "σ_d > 0.4 pp ise doğrulama seed'leri 10 → 15"; havuzlanmış σ_d = 0.50, kol çiftleri ortalaması 0.43.
- K4 kartlarında n=10 ile %80 güçte en küçük saptanabilir etki (MDE): σ_d = 0.45 → 0.45 pp; σ_d = 0.50 → 0.50 pp. İkisi de δ = 0.3'ün üstünde.
- n=15'te MDE 0.35–0.39 pp, n=20'de 0.30–0.33 pp.
- Kartın varyantı ab94 kadar düşük varyanslıysa (σ_d = 0.27) n=10 yeterli olur (MDE 0.27). Bunu bilmiyoruz; önerimiz **15**.

---

## 6. Bütçe ve hız profili (`kol_ozet.csv`, `kal2_duyarlilik.csv`; KAL2 = tek seed, s0)

### 6a. Süre–doğruluk noktaları ve Pareto (CIFAR-100 val)

| Nokta | Süre (s) | FLOP | val_acc | n | Derleme | Pareto (ölçülen süre) |
|---|---|---|---|---|---|---|
| KAL2 w1 b512 e3 | 15.45 | — | 54.28 | 1 (+1 aynı-seed tekrar) | hayır | ✗ (muon baskın) |
| B0_ab94muon | 16.40 | 2.56e14 | 66.81 | 5 | **evet** | ✓ |
| KAL2 w0.75 e9.9 | 38.95 | — | 66.26 | 1+1 | hayır | ✓ (derlemesizler içinde) |
| B0_ab94 | 52.42 | 3.16e14 | 69.48 | 5 | hayır | ✓ |
| KAL2 w1.5 e9.9 | 101.6 | — | 73.72 | 1+1 | hayır | ✓ |
| KAL2 w2 e9.9 | 139.6 | — | 74.34 | 1+1 | hayır | ✓ |
| B0_ab96faster | 166.60 | 2.81e15 | 74.97 | 5 | **evet** | ✓ |
| B0_ab95v2 | 174.94 | 1.21e15 | 74.54 | 5 | hayır | ✗ (faster baskın; eşit FLOP'ta ise ab95 2.3× daha verimli) |
| B0_ab96 | 638.57 | 4.44e15 | 78.25 | 5 | hayır | ✓ |
| B1_uzun | 2349.06 | 3.00e16 | 75.65 | 3 | evet | ✗ (ab96 baskın) |

- **Ölçülen değerler:** ab94 → ab96 (aynı derleme koşulu) +8.78 pp [8.16, 9.40], n=5 seed-eşli, 12.2× süre. B0_ab96, B1'den +2.60 pp daha iyi ve 3.7× daha kısa.
- **Derleme bulanıklığı (kırmızı bayrak):** Kolların derleme durumu karışık; `--derle` yalnız muon, faster ve B1'de açık. Derlemesiz muon 50.53 s (n=1) ve sürede ab94'ü 0.96× ile ancak yakalıyor. Faster3ep'te derleme süreyi 0.45× yapıyor (k3-derle), yani derlemesiz faster tahminen ≈370 s olur. Bu yüzden süre eksenindeki Pareto sıralaması kısmen derleme yapıntısı; **FLOP ekseni derlemeden bağımsızdır** ve ab95'i faster'ın önüne koyar. K5'in birincil kolları (R/B0/B2 = ab94 ailesi) aynı derleme durumunda olduğu için ön kayıt bu bulanıklıktan etkilenmez; ama makaledeki "reçete Pareto'su" figürü derleme durumunu göstermeli.

### 6b. "Epoch bileşeni" kanıtı — KAL2 e3 → e9.9 (b1024, tta 2, s0; aynı-seed tekrarların ortalaması)

| Genişlik | e3 acc / süre | e9.9 acc / süre | Δ (pp) | Süre katı | pp / süre ikiye katlanması | Son-batch train acc, e3 → e9.9 |
|---|---|---|---|---|---|---|
| ×0.75 | 45.43 / 12.51 s | 66.26 / 38.95 s | +20.8 | 3.11× | 12.7 | 0.45 → 0.72 |
| ×1 | 51.27 / 16.63 s | 69.41 / 52.57 s | +18.1 | 3.16× | 10.9 | 0.54 → 0.80 |
| ×1.5 | 56.38 / 31.83 s | 73.72 / 101.6 s | +17.3 | 3.19× | 10.4 | 0.59 → 0.87 |
| ×2 | 59.91 / 43.82 s | 74.34 / 139.6 s | +14.4 | 3.19× | 8.6 | 0.63 → 0.92 |

**Genişlik ekseni (aynı epoch):**
- e3, w1 → w2: +8.6 pp, 2.64× süre → 6.2 pp/ikiye katlanma.
- e9.9, w1 → w1.5: +4.3 pp (4.5 pp/katlanma); w1 → w2: +4.9 pp (3.5 pp/katlanma); w0.75 → w1: +3.2 pp (7.3 pp/katlanma).

**Sabit sürede genişlik mi epoch mu (betimsel, n=1):**
- w0.75 e9.9 **66.3 @ 38.9 s**; w2 e3 **59.9 @ 43.8 s**. Daha kısa sürede epoch'a harcamak 6.4 pp daha iyi. ×0.75–×2 aralığında bütün e3 noktaları, aynı süredeki e9.9 noktalarının altında.
- Kısa bütçe bölgesinde (≤ T_94) **süreyi epoch'a harcamak genişliğe harcamaktan belirgin biçimde verimli**.
- ab94'ün ötesinde ölçülmüş saf bir epoch noktası yok: w1 için e > 9.9 koşulmadı. ab94 → ab95 karışık bir adım (epoch 15 + genişlik 128/384/384 + lr 10): +5.06 pp / 1.74 katlanma = 2.9 pp/katlanma. Aynı bölgede saf genişlik w1 → w1.5 4.5 pp/katlanma. **T_94'ün sağında epoch ile genişliğin göreli verimi henüz bilinmiyor; H03 eğrisi bu boşluğu dolduracak.**

**Eksik uyum göstergesi:**
- Son-batch train doğruluğu CIFAR-100 ab94'te 79.9; CIFAR-10'da 97.9 (n=25).
- train − val(notta) farkı CIFAR-100'de 12.2 pt, CIFAR-10'da 4.5 pt.
- Bütçe arttıkça train doğruluğu yükseliyor (ab95v2 94.2, ab96 95.7), fark da büyüyor (21.4 ve 19.0 pt).
- **Sınıflandırma:** ab94 bütçesinde *eksik uyum baskın* (train hatası 20 pt > genelleme farkı 12 pt). Ezber ikincil ama CIFAR-10'un 2.7 katı.

**Göreli ölçekte uyarı (H03 için kritik):** Bölüm 1b'deki göreli hata analizi, ab94 → ab95 bütçe ölçeklemesinin CIFAR-10 ile **aynı göreli hata azalmasını** verdiğini gösteriyor (0.831× / 0.834×). Mutlak pp kazancının büyük olmasının (CIFAR-100 +5.06, CIFAR-10 literatür +1.00) çoğu, CIFAR-100'deki 5.08× büyük hata ölçeğinden geliyor. Bkz. §8, H03.

---

## 7. KAL2 duyarlılık sinyalleri (betimsel; hepsi seed 0, **n=1** + aynı-seed tekrar)

**Gürültü tabanı (önce bu).** KAL2 her hücreyi aynı seed ile iki kez koştu. Sonuçlar bit-aynı değil (cudnn.benchmark nondeterminizmi).
- e3'te 19 çiftin farklarının karesel ortalaması 0.65 pp → tek koşum gürültüsü ≈ **0.46 pp**. 5 çift bit-aynı, en büyük fark 1.62 pp (w0.75 b1024 t2).
- e9.9'da 4 çiftte ≈ 0.13 pp.
- **Sonuç:** e3'teki n=1 karşılaştırmalarda ~1.3 pp'nin altındaki farklar okunmamalı.

### 7a. Cutout (w1, b1024, t2, e9.9, s0)

| | val_acc | notta | NLL | ECE | Son-batch train | Süre |
|---|---|---|---|---|---|---|
| c0 (2 aynı-seed koşum) | 69.54 / 69.28 | 67.76 / 68.30 | 1.502 / 1.498 | 0.273 / 0.272 | 0.802 / 0.801 | 52.62 / 52.51 s |
| **c12** | **64.62** | 62.96 | 1.578 | 0.229 | 0.681 | 52.58 s |
| Δ (c12 − c0 ort.) | **−4.79 pp** | −5.07 | +0.078 | −0.044 | −0.12 | ≈0 |

- Δ, gürültü tabanının (e9.9'da 0.13) ve ab94 seed std'sinin (0.19) 10 katından büyük; n=1 olsa da işareti güvenilir.
- Mekanizma ölçümle tutarlı: cutout train doğruluğunu 0.80'den 0.68'e indiriyor, yani eksik uyumu derinleştiriyor (Arazo 2021 Tablo 6 deseni).
- Uyarı: ab96 ve faster CIFAR-100'de cutout 12'yi 37–45 epoch'ta kullanıyor; bu ölçüm yalnız 9.9 epoch içindir.

### 7b. TTA düzeyi (b1024, e3; TTA kazancı aynı koşum içinde = eşleştirilmiş)

| Genişlik | t1 kazancı (2 koşum) | t2 kazancı (2 koşum) | t2 kazancı e9.9 (2 koşum) | TTA süresi t1 − t0 | TTA süresi t2 − t0 |
|---|---|---|---|---|---|
| ×0.75 | +0.62 / +0.64 | +1.24 / +1.96 | +1.76 / +2.08 | ≈0 s | 0.31 s |
| ×1 | +1.20 / +1.20 | +1.10 / +1.82 | +1.78 / +0.98 | 0.10 s | **0.49 s (T_94'ün %0.9'u)** |
| ×1.5 | +0.88 / +0.74 | +0.94 / +0.94 | +1.96 / +1.96 | 0.16 s | 0.85 s |
| ×2 | +0.88 / +0.78 | +0.90 / +1.40 | +1.74 / +1.74 | 0.27 s | 1.27 s |

- **B0 tam bütçede (n=5) t2 kazancı:** ab94 +1.78 ± 0.51 pp (%95 GA [+1.15, +2.42]). CIFAR-10'da +0.67 ± 0.14 (n=25; literatür +0.76, Tablo 4).
- **Mutlak ölçekte TTA CIFAR-100'de 2.7× daha değerli.** Göreli hatada ise daha az: hata %10.0 (C10) yerine %5.5 (C100) azalıyor.
- **TTA'nın süre maliyeti çok küçük.** t2'nin maliyeti ≈0.49 s. Bu süreyi epoch'a vermenin üst sınır değeri, e3 → e9.9 ortalama eğimiyle (0.50 pp/s, yerel eğimden büyük) yaklaşık 0.25 pp. TTA'nın getirisi (+1.78 pp) bunun yaklaşık 7 katı. **TTA süre tahsisi CIFAR-100'de de verimli.**

### 7c. Batch (sabit epoch e3, t2; lr parametrizasyonu örnek başına sabit: airbench toplam kayıp)

| Genişlik | b512 acc / süre / adım | b1024 | b2048 | Δ 512 − 1024 | Δ 2048 − 1024 |
|---|---|---|---|---|---|
| ×0.75 | 50.19 / 11.45 s / 261 | 45.43 / 12.51 s / 129 | 35.72 / 14.62 s / 63 | **+4.76** | −9.71 |
| ×1 | 54.28 / 15.45 s | 51.27 / 16.63 s | 40.16 / 18.57 s | **+3.01** | −11.11 |
| ×1.5 | 60.11 / 28.10 s | 56.38 / 31.83 s | 45.96 / 35.15 s | **+3.73** | −10.42 |
| ×2 | 63.07 / 39.47 s | 59.91 / 43.82 s | (uygunluk dışı) | **+3.16** | — |

- **Ölçülen:** Sabit epoch'ta b512, 2× adımı **daha az sürede** atıyor (bu GPU'da) ve +3.0 ile +4.8 pp kazandırıyor. Dört genişliğin dördünde de fark gürültü tabanının (~1.3 pp) üstünde. b2048 −10 pp. Bu, **adım açlığı** rejimine işaret ediyor: K=100'de ~10 epoch'ta güncelleme sayısı bağlayıcı.
- **Muon ile ilişki:** Muon'un 176 adımla en çok kaybeden kol olması bu yorumla tutarlı (bkz. §2).
- **Sınır:** Bu sinyal e3'te ölçüldü; e9.9'da (426 adım) ölçülmedi. Etkinin büyüklüğü T_94'te küçülebilir.

---

## 8. Ölçülmüş zayıflıklar (kapı: ≥2) ve hedefleyebilecek manipülasyon aileleri

| # | Zayıflık | Ölçülen sayı | Kaynak | Hedefleyebilecek aile (manipulasyon-kutuphanesi) |
|---|---|---|---|---|
| Z1 | **Bütçeye bağlı eksik uyum** | Son-batch train acc 79.9 (C10 97.9); e3 → e9.9 +18.1 pp (w1, n=1); ab94 → ab96 +8.78 pp [8.16, 9.40] (n=5); epoch verimi kısa bölgede genişliği geçiyor (eşit sürede +6.4 pp) | B0_ab94, rep94, KAL2 | A11 (epoch/çizelge: H03), A1 (lr: H08) |
| Z2 | **CIFAR-10'a göre ayarlanmış hız hileleri aktarılmıyor** | Muon −2.67 pp [−3.31, −2.03] (C10 +0.04 [−0.09, +0.16]); fark-farkı −2.70 [−3.34, −2.07]; faster − ab96 −3.28 [−3.65, −2.91] (C10 literatür −0.03); göreli hata 1.087× / 1.15× | B0_*, rep94* | A11 (optimizatör/adım: reçete düzeyi; tek-değişken kart değil) |
| Z3 | **Adım açlığı** (betimsel) | Sabit epoch'ta b512 +3.0 … +4.8 pp, ≤ aynı süre; b2048 −10 pp (n=1, gürültü tabanı 0.46) | KAL2 e3 | A1 (batch) — **kartı yok** |
| Z4 | **Kaba hayvan karışması + ince taneli insan sınıfları** | aquatic_mammals 46.5, people 52.7, small_mammals 57.7, reptiles 57.9 (her biri 1 250 tahmin); süper-sınıflar arası hata 19.9 pt (hataların %65'i); people iç payı 0.73 | preds.pt (B0_ab94 s0–4) | A11 (bütçe arası hatayı düzeltiyor), A5 (LS/kayıp: ince taneli), A3 |
| Z5 | **Belirgin az-güven** | ECE 0.271, güven − acc −27.1 pt, T_opt 0.54; NLL sıcaklıkla −%26; logit boşluğu 5.21 < LS optimumu 5.99 | preds.pt | A5 (LS, H02); A8 (sıcaklık; doğruluğu değiştirmez) |
| Z6 | **Seed varyansı CIFAR-10'dan büyük** | Havuzlanmış 0.355 pp (C10 ab94 0.142); muon 3.2×; σ_d ≈ 0.50 → K5 n≈40; K4 n=10'da MDE 0.45–0.50 > δ | B0_*, rep94 | (Tasarım: seed sayısı; A9 değil) |
| Z7 | **Kısa bütçede augmentation zararlı** | cutout 12 −4.79 pp (n=1; gürültü ×10) | KAL2 e9.9 c12 | A3 (H06 → ÖLDÜR beklenir) |

**Kapı: GEÇTİ** (7 ölçülmüş zayıflık; Z1, Z2, Z4, Z5 ve Z6 n≥5 seed ile ölçüldü).

---

## 9. Hipotez kartları (H01–H08): hata analiziyle tutarlılık

| Kart | Hata analizi mekanizmayı… | Beklenen etki ölçülen sinyalle tutarlı mı? | Kırmızı bayrak / not | Öncelik önerisi |
|---|---|---|---|---|
| **H03** epoch | **Destekliyor** (Z1: eksik uyum, epoch verimi > genişlik, e3 → e9.9 +18 pp) | Kartın mutlak eşiği tutarlılık sorusunu yanıtlayamıyor | **Ölçek yapıntısı.** Öldürme eşiği Δ(2×) > 0.64 + 0.3 pp mutlak pp üzerinden; CIFAR-100'ün hata ölçeği 5.08× büyük. Kayıpsız *göreli* aktarım bile (Tablo 4'ün −%10.7 hata/katlanması × 30.5) ≈ **+3.3 pp** öngörür ve kart TUT alır. ab94 → ab95'te göreli hata azalması C10 ile aynı (0.831 / 0.834). "Epoch bileşeni bozuldu" sonucu ölçek yapıntısı olabilir. → **H03b önerisi** (yeni kart; H03 değiştirilmez): göreli hata (Δerr/err) ya da log-odds ölçütü, ek olarak mutlak ölçüt. | **1 (kalır)**; eğri her durumda gerekli; H03b aynı koşumları kullanır (ek maliyet 0) |
| **H05** head lr | Zayıf destek (az-güven ve LS boşluğuna ulaşılamaması küçük logit ölçeğiyle tutarlı; muon'un ayrı head'i kaybediyor, ama tek değişken değil) | Yön (m > 1) çelişmiyor; büyüklük öngörülemiyor | Kartın "aşırı güven" yan-etki endişesi bu tabanda geçersiz (T_opt 0.54); ECE düşerse "bedel" sayılmamalı | 3 (kalır) |
| **H02** label smoothing | Karışık. (a) eksik uyum: nötr–zayıf destek; (b) F3: **zayıflıyor** (F3'ün hedef boşluğu 3.71 < ulaşılmış 5.21 → logit sıkıştırma). Süper-sınıf içi hata yoğun değil (iç pay 0.35) → SIRALAMA koşulu tetiklenmedi | \|Δ\| ≲ 0.6 pp ile çelişen ölçüm yok | ECE/NLL ε ile çok güçlü oynayacak (Z5); tur tahlilinde bayrak eşiği tabana göre okunmalı. ε × bütçe etkileşimi kuvvetli aday (boşluk ab96'da 5.62) | 2 (kalır) |
| **H08** global lr | Zayıf destek (eksik uyum + adım açlığı → daha büyük adım/lr yararlı olabilir); SIRALAMA koşul kuralı "eksik uyum → H08 yukarı" | ≈0 öngörüsü Z3 ile hafif gerilimde | — | **8 → 4–5 (yukarı)** |
| **H01** normalizasyon | Nötr (bu analiz normalizasyonu ayrıştırmıyor) | — | Ucuz kontrol kartı | 6 (kalır) |
| **H06** cutout | Kartın "negatif-sıfır" öngörüsünü **güçlü destekliyor** (c12 −4.79 pp; train acc −0.12) | Tutarlı; TUT olasılığı çok düşük | Yalnız c12 ölçüldü; c4/c8 belirsiz. Kartın n_c bilgisi (kuralın tek n_c adayı) için koşmak yine değerli, ama c12 seviyesi büyük olasılıkla bilgi taşımıyor | 5 → **6–7 (aşağı)**; tarama {4, 8} ile kısıtlanabilir (yeni kartla) |
| **H07** TTA düzeyi | Kartın TUT mekanizmasını (TTA süresi epoch'a verilmeli) **güçlü zayıflatıyor**. TTA t2 +1.78 pp, maliyeti ≈0.49 s → epoch eşdeğeri ≤0.25 pp | e_TTA belirgin pozitif beklenir → ÖLDÜR | **Eşik sorunu.** Kartın "görülmemiş kadar iyi" eşiği g ≥ +1.6 pp; ebeveyn B0 bunu zaten aşıyor (g = 1.78, GA [1.15, 2.42]) → kart koşulursa sahte İNCELE tetiklenir. → **H07b**: eşik CIFAR-100 tabanından (ör. 2 × 1.78). Kartın 20 süre koşumu büyük ölçüde gereksiz: TTA süresi KAL2'de 4 genişlik × t0/t1/t2 × 2 tekrar olarak ölçülmüş | 4 → **son (tur 3) ya da yalnız analiz** (ek eğitim yok; g, H03'ün notta'sından) |
| **H04** genişlik | Ham Δ > 0 öngörüsü tutarlı (e9.9'da +4.3 / +4.9 pp, n=1). Sınır fazlası e için: kısa bölgede epoch daha verimli → e ≤ 0 beklenir (zayıflatıyor), ama T_94'ün sağı ölçülmedi | Kısmen | w2 b1024 bellek açısından uygun (KAL2); ×2 maliyeti 2.66× T_94 | 7 (kalır) |

**Önerilen sıralama** (karar şefin; kart dosyaları değiştirilmedi):
- **Tur 1:** H03 (+ H03b ölçütü), H05, H02. Değişmedi.
- **Tur 2:** **H08** (yukarı), **N1-batch** (yeni, aşağıda), H01.
- **Tur 3:** H06 (aşağı; {4, 8} öncelikli), H04, H07 (yalnız analiz; eşiği H07b ile düzeltilmiş).
- **Doğrulama seed'leri 10 → 15** (§5; SIRALAMA koşul kuralı tetiklendi).

**Yeni kart önerileri** (kart YAZILMADI; hipotez-tasarimcisi için gerekçe):
1. **N1 — Batch 1024 → 512, sabit epoch** (A1/A11). Zayıflık Z3: KAL2 e3'te 4/4 genişlikte +3.0 … +4.8 pp, süre ≤ ebeveyn. Ebeveyn B0_ab94, tek değişken `opt.batch_size`. lr parametrizasyonu örnek başına (toplam kayıp), ayrıca ayar gerekmez. e9.9'da ölçülmedi, o yüzden etki küçülebilir. Bu kart B2 uzayındaki batch düğmesinin aktarımını da izole eder. Ucuz: süre ≈ T_94.
2. **H03b — H03'ün ölçütüyle göreli/log-odds ölçek** (yukarıda). Koşum gerektirmez; H03 verisi üzerinde ikinci karar kuralı.
3. **H07b — H07'nin "görülmemiş" eşiği CIFAR-100 tabanından** (g_B0 = 1.78 pp); süre verisi KAL2'den.
4. **Etkileşim adayları (tur 4+; SIRALAMA §3'teki yedek):**
   - ε × bütçe: LS tavanı ancak ab96 bütçesinde bağlayıcı (Z5).
   - cutout × bütçe: ab96/faster cutout'u 37–45 epoch'ta kullanıyor.
5. **Muon reçetesinin ayrıştırılması** (betimsel; tek değişken değil, ana hat dışında): adım sayısı (batch 2000 → 1000) ile muon kaybını açıklama girişimi. Z2'nin mekanizmasını makale için açıklar; R'ye girmez.

---

## 10. Kırmızı bayraklar ve sınırlılıklar
1. **Derleme bulanıklığı (süre ekseni):** muon, faster ve B1 derlenmiş; ab94, ab95 ve ab96 derlemesiz. Derlemesiz muon ≈ ab94 süresi. Kolların süre karşılaştırması ve Pareto figürü derleme durumunu göstermeli; FLOP ekseni ikincil olarak verilmeli.
2. **H07'nin eşiği ebeveyn tarafından aşılıyor** (g = 1.78 ≥ 1.6) → sahte İNCELE riski.
3. **H03'ün mutlak pp eşiği ölçek yapıntısına açık** (hata 5.08×) → "epoch bozuldu" iddiası göreli ölçekte desteklenmeyebilir.
4. **Seed eşlemesi varyansı düşürmüyor** (kollar arası korelasyon ≤ 0.34) → güç hesabı σ_d ≈ √2·σ ile yapılmalı.
5. **KAL2 aynı-seed tekrarları bit-aynı değil** (e3'te tek koşum gürültüsü 0.46 pp, en büyük fark 1.62 pp) → bütün KAL2 sinyalleri betimsel, n=1.
6. **Sınırlılıklar:** CIFAR-10 sütunu (ab95/ab96/faster) literatürden; train doğruluğu tek batch ve augmentasyonlu; sınıf başına 50 val görüntüsü (sınıf doğruluğunda ±6.5 pt örnekleme belirsizliği, kollar arasında ortak); T_opt ve ECE@T_opt örneklem-içi; e > 9.9'da saf epoch noktası yok.

---

## 11. Çıktı dosyaları
- **Ana rapor:** `sonuclar/hata-analizi.md`.
- **Kırılım CSV'leri** (`sonuclar/hata-analizi/`):
  - `kol_ozet.csv`: 8 satır (2 CIFAR-10 + 6 CIFAR-100 kolu).
  - `sinif_kirilim.csv`: 100 sınıf × 6 kol; ort/seed-std, en sık karışan sınıf, Δ'lar.
  - `superclass_kirilim.csv`: 20 × 6.
  - `kal2_duyarlilik.csv`: 47 KAL2 koşumu.
  - `karisiklik_cift.csv`: ab94/ab96/B1 için en sık karışan 20 çift.
  - `guven_histogram.csv`, `egitim_egri.csv`.
  - `ozet.json`: bütün istatistikler ve koşum id listeleri.
- **Betik:** `scripts/hata_kirilim.py`. K5'te kazanan için `--ek-kol 'R=_R_T94_s(\d+)$'` ile aynı kırılım "önce/sonra" olarak üretilir.

---

## 12. Yönetici özeti (10 satır)
1. **Kapı GEÇTİ:** 7 ölçülmüş zayıflık. Hepsi CIFAR-100 VAL ve CIFAR-10 replikasyonundan; hedef veri ve test açılmadı.
2. **Naif port düşüşü:** ab94 93.99 → 69.48 (−24.5 pt, hata 5.08×). ab95 göreli hatada CIFAR-10 ile birebir aynı ölçekleniyor (0.831 / 0.834); bütçe ölçekleme aktarılıyor.
3. **Asıl kayıp hız hilelerinde:** muon − ab94 = −2.67 pp [−3.31, −2.03] (n=5, 5/5 negatif); CIFAR-10'da +0.04 [−0.09, +0.16]; fark-farkı −2.70. faster − ab96 = −3.28 pp (CIFAR-10'da −0.03). Sağlam, ama keşif düzeyinde.
4. **Muon'un bu makinedeki hız avantajı tamamen derlemeden:** derlemesiz 50.5 s ≈ ab94 52.4 s. Süre-Pareto'su kollar arası derleme durumuna göre okunmalı (kırmızı bayrak).
5. **Eksik uyum baskın:** son-batch train acc 79.9 (CIFAR-10'da 97.9). e3 → e9.9 +18 pp. Eşit sürede epoch genişliği 6.4 pp geçiyor (KAL2, n=1). Sabit epoch'ta b512 +3.0 … +4.8 pp (adım açlığı; kartı yok → N1 önerisi).
6. **Sınıf/süper-sınıf:** sınıf std'si 14.4 pt (seed gürültüsü 1.7), kollar arası ρ 0.88–0.97. En zorlar aquatic_mammals 46.5 ve people 52.7. Hataların %65'i süper-sınıflar arası; bütçe kazancının %73'ü bu hatalardan geliyor, ince taneli insan/ağaç hataları kalıcı.
7. **Kalibrasyon:** bütün airbench kolları az güvenli (ECE 0.27, T_opt 0.54; B1 0.06). CIFAR-10'da logit boşluğu LS optimumunda (3.65 / 3.71), CIFAR-100'de altında (5.21 / 5.99) → F3 (ε=0.714) zayıflıyor.
8. **Varyans:** havuzlanmış run-std 0.355 pp (CIFAR-10'un 2.5 katı, muon'da 3.2×), seed eşlemesi kazanç sağlamıyor. Önerilen σ_d = 0.50 pp → K5 n = 40 (kuralın harfiyle 43). K4 doğrulama seed'leri 10 → 15 (SIRALAMA koşulu tetiklendi).
9. **Kartlar:** H03 destek ama mutlak eşiği ölçek yapıntısı → H03b. H07 zayıflıyor ve eşiğini ebeveyn aşıyor (1.78 ≥ 1.6) → H07b. H06 ÖLDÜR öngörüsü güçlü (c12 −4.8 pp). H08 yukarı, H02/H05 nötr–zayıf destek, H01/H04 nötr.
10. **Önerilen sıra:** tur 1 H03/H05/H02; tur 2 H08 + N1-batch + H01; tur 3 H06 {4, 8} + H04 + H07 (yalnız analiz). Kartlar ve ön kayıt değiştirilmedi.

# EK ÖN KAYIT (TASLAK, MÜHÜRSÜZ) — ImageNet32 içinde sabit n_c = 500'de K-taraması: K ∈ {50, 100, 200}

*Hazırlayan: deney-yürütücü (CPU; GPU koşumu yok), 2026-10-27; ŞEF KARARI (C) işlendi. Şef okur ve mühürler:
`"$PY" scripts/ek_muhur.py muhurle` → `sonuclar/muhur/EK-MUHUR-IN32.json` + `.txt` (bu dosya, veri dosyaları, sınıf listeleri,
`scripts/ek_*.py`, kalibrasyon kuyrukları ve çalışma anında kullanılan mühürlü kodun sha256'sı). **Mühürden önce hiçbir EK GPU koşumu
yoktur; bu mekanik olarak zorlanır:** her EK koşumu `scripts/ek_rakip_kos.py` üzerinden geçer; EK mühür yoksa ya da mühürlü bir dosya
değişmişse veri okunmadan rc=2 ile reddeder.*

## 0. Gerekçe, zamanlama, dürüstlük beyanı ve şef kararı (değiştirilmez)

- **Neden:** ana çalışmanın hedef genellemesi yalnız iki görülmemiş hedefe (Tiny-ImageNet32, ImageNet32-100) dayanıyor (olası hakem
  itirazı). Kullanıcı (2026-10-27) "riskli olacak her şeyi risk azalacak şekilde ayarla" ve "GPU'yu tam kullan" dedi; şef eki aynı alan
  (ImageNet32) içinde bir **K-taraması** olarak kurdu.
- **ŞEF KARARI (C) (2026-10-27):** sabit **n_c = 500**'de temiz K-taraması: **IN32-50@500, IN32-100@500 (yeni kol), IN32-200@500**.
  Gerekçe: K-etkisini n_c'den ayırmak eki kurmanın amacıdır; IN32-200 TAM veri 6 GB kartta uygulanamadığı için (§1.2) tavanlı IN32-200'ü
  tam IN32-50/IN32-100 ile karşılaştırmak (seçenek B) K = 200 ucunda K ile n_c'yi karıştırırdı. n_c = 500, K = 200'ün bellek-uygun
  tavanından (§1.2 kuralı) gelir ve üç veriye ortak uygulanır. Ek kazanç (betimsel, Holm dışı): IN32-100@500 ↔ ana IN32-100@≈1217
  karşılaştırması n_c etkisini gösterir.
- **Zamanlama (açık beyan):** bu ek ön-kayıt **ana mühürden (2026-10-25T08:07:10) SONRA ve K5 test sonuçları (H_P1–H_P9; Tiny ve
  IN32-100 dahil) görüldükten SONRA** yazıldı. Bu yüzden: (i) ana Holm-9 ailesi ve kararları DEĞİŞMEZ; bu ek ayrı bir aile kurar;
  (ii) R, B0 ve B2-aktarım ana ön-kayıttaki MÜHÜRLÜ tanımlarıyla koşar — hiçbir kural, katsayı, hiperparametre, seed ya da arama uzayı
  değiştirilmez/yeniden ayarlanmaz; (iii) **sonuç ne olursa olsun** (destek, ret, belirsiz, koşum hatası) makaleye girer; (iv) yeni
  hedeflerde R/B2-aktarım hiçbir değerlendirme görmez (hedef-val gizliliği ana §1 aynen).
- **Bilinen sonuçların tasarıma etkisi (beyan):** sınıf seçimi kuralı ve seed şef tarafından sonuçtan bağımsız sabitlendi (§1.1); n_c
  yalnız 6 GB bellek fizibilitesinden, önceden yazılmış mekanik kuralla çıkar (§1.2); doğruluk bilgisi kullanılmadı. Yine de n_c = 500'ün
  Tiny'nin n_c = 450'sine yakın olduğu ve R'nin K5'te Tiny'de güçlü, IN32-100'de (n_c ≈ 1217) daha zayıf çıktığının yazım sırasında
  bilindiği **beyan edilir**.
- **IN32-100@500 beyanı:** sınıfları CMC ImageNet-100 = ana K5'teki IN32-100 ile AYNI; test kümesi ana K5'te (başka kollar için)
  açılmış AYNI 5 000 test görüntüsüdür (`test.pt` bayt-özdeş, sha `2a6b3dc3…`). Bu kol yenidir; o test kümesine bakılarak hiçbir ayar
  yapılmadı ve yapılmaz. Eğitim kümesi ana IN32-100 eğitim havuzunun sınıf başına 550'lik seed'li alt kümesidir.

## 1. Veri

### 1.1 Sınıf seçimi (sabit kural; seçim serbestliği yok)
- Kaynak: ImageNet32×32 (Chrabaszcz, Loshchilov & Hutter 2017, arXiv:1707.08819), resmî box-filtreli npz (`data/raw/imagenet32/
  Imagenet32_{train,val}_npz.zip`; sha256 TFDS referansıyla eşleşti; IN32-100 ile aynı arşivler).
- Havuz = `map_clsloc.txt`'deki 1000 wnid'in sorted listesi − CMC ImageNet-100 = **900 sınıf**;
  `perm = numpy.random.default_rng(20261027).permutation(900)`; **IN32-200 = havuz[perm[:200]]**, **IN32-50 = havuz[perm[200:250]]**;
  **IN32-100@500 = CMC-100 listesi**. Üçü ikişer ikişer ayrık (denetlendi). Etiket sırası sorted(wnid). perm ilk 10: 282, 656, 366,
  263, 363, 680, 105, 196, 136, 87.
- Sınıf listeleri (sha256): `data/hazir/imagenet32_50/siniflar.txt` `e2dacb99…c588`; `data/hazir/imagenet32_100_n500/siniflar.txt`
  `d970e0c4…75aa9`; `data/hazir/imagenet32_200/siniflar.txt` `e88cfc4d…5abd` (tam değerler `data/EK-data_manifest-in32.md`).
- **Tiny-ImageNet ile sınıf kesişimi (beyan; kural gereği değiştirilmedi):** IN32-50 11, IN32-100 14, IN32-200 45 sınıf Tiny-200 ile
  ortak. Tiny görüntüleri de ImageNet'ten geldiği için aynı fotoğrafın farklı çözünürlükte iki hedefte bulunması mümkündür; hiçbir kolun
  eğitim/test ayrımını bozmaz ama hedeflerin bağımsızlığını kısmen azaltır → makalede yazılır; betimsel Tiny-dışı analiz §6.

### 1.2 Bölmeler, sabit n_c ve bellek
- **Alt örnekleme (mekanik, seed'li):** her veri için sınıf başına resmî train'den **550** örnek: `rng_alt =
  numpy.random.Generator(numpy.random.PCG64(numpy.random.SeedSequence(20261027, spawn_key=(K,))))`, K = 50 / 100 / 200 (ayrık akışlar);
  her sınıf c (etiket sırası) için idx_c (resmî sıra, artan) → `rng_alt.permutation(idx_c)[:550]`; birleşim resmî sırada.
- **Val:** bu 550'den sınıf başına 50, `veri_ortak.split_yaz` (seed 20261012; IN32-100 ile aynı kural) → eğitim **n_c = 500**.
  **Test:** resmî ImageNet32 val'in o sınıfları (sınıf başına 50; kilitli test, BİR KEZ). Hedef-val gizliliği: val yalnız
  `--dogruluk-gizle` kalibrasyon koşumlarında.
- **Bellek kuralı (n_c'nin kaynağı; doğruluk-kör):** K3 KAL2 ölçümleri (w1×b1024 ayrılan tepe: CIFAR-100 45k → 0.449·kart, Tiny 90k →
  0.740, IN32-100 122k → 0.904) eğitim görüntüsü başına ≈ 36–40 KB veriyor. TAM IN32-200 (245 819) ≈ 1.6–1.8·kart → uygulanamaz.
  n_c = K = 200 için izdüşümü ≤ **0.85·kart** kalan EN BÜYÜK 50-katı: 550 → 0.87 ✗; **500 → 0.81 ✓**; aynı n_c üç veriye uygulanır
  (IN32-50 ≈ 0.32, IN32-100@500 ≈ 0.48).
- **Ön-kayıtlı geri düşüş (mekanik):** EK kalibrasyonu (§3) IN32-200'de B0 hücresini (w1×b1024) bellek-uygun DEĞİL bulursa ÜÇ veri de
  sınıf başına 500 çekilerek (n_c = 450; IN32-200 Tiny ile özdeş tensör şekli) yeniden üretilir, kalibrasyon tekrarlanır, §9'a sapma
  yazılır. Başka geri düşüş yoktur; doğruluk görülerek n_c değiştirilmez.

| Veri | K | n_c | N eğitim | val | test (kilitli) | train.pt sha256 | test.pt sha256 |
|---|---|---|---|---|---|---|---|
| imagenet32_50 | 50 | 500 | 25 000 | 2 500 | 2 500 | `f6211a3cbc1fddca3607e34559d2bd073aaa42f7bc28280a3ee6e3e5cff3e0b1` | `5d0d30f2b6ab9406f12367cd42842f5a8825bd5425900eb1286ebc66cf67aad6` |
| imagenet32_100_n500 | 100 | 500 | 50 000 | 5 000 | 5 000 | `72c5fb2f5950a2639d6273bf379587c8fb4c4289e28792ac9e659aa63fc98563` | `2a6b3dc34a0e16947309fbdb21d2d730e5f864b62095ff5706605c3e32cc0034` (= ana IN32-100) |
| imagenet32_200 | 200 | 500 | 100 000 | 10 000 | 10 000 | `092baec6b66e7626b6cda87d4efb18803060a35876075824dedf5b8c773d298c` | `e62773c17222a8bd1fe0811a165b36a867c9b2978bda2fec36fe490486ccb91e` |

Split ve diğer dosya sha'ları, sızıntı denetimi (bayt-özdeş + dHash-64; IN32-100 ile aynı yöntem: test∩train bayt-özdeş 0 / 3 / 11;
dHash ≤ 4 %1.8 / %2.2 / %2.7) ve bellek izdüşüm tablosu: `data/EK-data_manifest-in32.md`.

## 2. Kollar (ana ON-KAYIT ile AYNI; hiçbir değişiklik yok)

| Kol | Tanım | IN32-50 | IN32-100@500 | IN32-200 |
|---|---|---|---|---|
| **R** | Mühürlü R = B: Ψ_K ∘ Φ_T (`r_hyp_uret.r_hyp`; a_m = 1, a_lr = 0.30103, K_b = 31.6, Ş1 m·lr/11.5 ≤ 40, w = 1, ε 0.2, TTA 2, cutout 0, translate 2, wd 0.0153, norm kaynak; H05 varyantı) → `geri_cekil` → Φ_T doldurucu (n_deger = test) | m 5, lr 18.67, B 512 | m 10, lr 23.0, B 512 | m 16.23 (Ş1), lr 28.34, B 512 |
| **B0** | Naif port airbench94, yalnız çıkış K, `--norm kaynak`, 9.9 epoch (T_94 tanımı); hyp yok | 1×1024 | 1×1024 | 1×1024 |
| **B2-aktarım** | CIFAR-100 T_94'te donmuş B2 (`sonuclar/b2/c100_T94/dondurulmus.json`, konfig 0e8e218e9343), yalnız çıkış K + hedefin T'siyle Φ_T (b2_aktarim kuralı; `etkin_params` geri çekilmesi) | 1×512 | 1×512 | 1×512 |

- R'nin tek girdisi (K, n_c, N, T); hedefte hiçbir değerlendirme görmez. T-parametrik R JSON'ları EK kalibrasyondan sonra
  `scripts/ek_r_hyp_uret.py` ile (`sonuclar/r_hyp/ek/R_<v>_params.json`); sha'ları kuyruk üretim özetine.
- **Not (beyan):** ana K5'te IN32-100 (N 121 689) R hücresi bellek nedeniyle 0.75×512'ye geri çekilmişti; IN32-100@500'de (N 50 000)
  istenen 1×512 hücresinin uygun çıkması beklenir → aynı kural farklı etkin hücre verebilir (kural değişmedi; sonuç kalibrasyondan).
- Bütün kollar derlemesiz, `--isinma --isinma-epoch 1 --isinma-birak`, `--bolum test --egitim-kumesi split`, `--konsol-maske`
  (hedef doğruluğu bütün EK kolları bitene dek maskeli), final koşumlarda `nan_kes` KAPALI (`{"nan_kes": false, "sabit_sn": 600}`).
- Bellek-uygunluk kuralı §3.1-Φ (eşikler 1.10 / 1.5 / 0.92; ölçülmemiş = uygun değil; ön-kayıtlı geri çekilme) AYNEN.

## 3. Kalibrasyon (EK; GPU, doğruluk-kör)
- Mühürlü `butce_kalibrasyon.json` (8671756e…) ve `hucre_uygunluk.json` DEĞİŞMEZ; t_adim(w, B) veri boyutundan bağımsız olduğu için
  mühürlü tablodan aynen alınır.
- Yeni ölçüm yalnız (a) bellek-uygunluk hücreleri ve (b) mühürlü tabloda olmayan t_sabit kaydı (IN32-50'nin n_deger = 2 500'ü) için:
  kuyruklar `ek-in32-50-kal`, `ek-in32-100n500-kal`, `ek-in32-200-kal`, her biri hücreler {1×1024, 1×512, 0.75×512, 0.75×1024} × tta 2
  × 3 epoch × 2 tekrar = 8 satır (seed 0; K3 KAL2 yoklama satırlarının aynısı: `airbench94_b2` varyantı, `--dogruluk-gizle`,
  `--isinma-birak`, val). Gerekli hücreler: B0 1×1024; R ve B2-akt 1×512; geri çekilme zinciri 0.75×512 → (1×1024, 0.75×1024).
- Uygunluk: `butce_doldurucu.uygunluk_tablosu` ile `^(KAL2_|EKKAL_)` koşumlarından (KAL2 ile AYNI yöntem ve eşikler).
  t_sabit(w, 2, 2500) = EKKAL koşumlarında medyan(egitim_sure_sn − t_adim_mühürlü·adım).
- **Kabul (mekanik):** her EKKAL koşumunda (sure_gecerli = 1) öngörü/ölçüm bağıl farkı ≤ %5; B0 hücresi uygun; gerekli hücreler ölçülmüş.
  Aksi → dosya `durum: RED`, kuyruk üreticileri rc=2 → DUR + şef (IN32-200 B0 için §1.2 geri düşüşü).
- Çıktı: `sonuclar/kalibrasyon/ek_<in32_50|in32_100n500|in32_200>_kalibrasyon.json` (`scripts/ek_kalibrasyon.py uydur`; üzerine yazmaz);
  doldurucu bunları `ek_veri_kayit` yamasıyla yalnız EK verileri için okur (mühürlü kayıtlar ezilmez).

## 4. Bütçe tanımları
- **T_94^{h}** = ana §4 tanımı: hedefte B0'ın ilk 5 FİNAL seed'inin (2000–2004, test koşumu, maskeli) `sure_gecerli = 1` medyan
  `egitim_sure_sn`'si. Bu koşumların doğruluğu final analizine B0 kolu olarak girer; hiçbir seçim için okunmaz.
- ±%5 bant, termal geçerlilik (`sure_gecerli = 0` → aynı seed/ayarla bir kez süre tekrarı; doğruluk orijinalden), GPU'da başka süreç yok,
  kuyruk `--paralel 1` — hepsi aynen.
- Beklenen (kalibrasyon öngörüsü): T_94^{in32_50} ≈ 29.5 s (238 adım), T_94^{in32_100n500} ≈ 58.9 s (476 adım), T_94^{in32_200} ≈
  118.8 s (961 adım).

## 5. Hipotezler (doğrulayıcı; kilitli test BİR KEZ) — TEK Holm ailesi, 6 test

| Id | Hipotez | Karşılaştırma | Veri |
|---|---|---|---|
| H_E1 | R, IN32-200@500'de B0'ı geçer | R − B0, seed-eşli test_acc | IN32-200 test, T_94^{in32_200} |
| H_E2 | R, IN32-200@500'de B2-aktarımı geçer | R − B2-akt | IN32-200 test |
| H_E3 | R, IN32-50@500'de B0'ı geçer | R − B0 | IN32-50 test, T_94^{in32_50} |
| H_E4 | R, IN32-50@500'de B2-aktarımı geçer | R − B2-akt | IN32-50 test |
| H_E5 | R, IN32-100@500'de B0'ı geçer | R − B0 | IN32-100 test (5 000), T_94^{in32_100n500} |
| H_E6 | R, IN32-100@500'de B2-aktarımı geçer | R − B2-akt | IN32-100 test |

- Test: iki yönlü eşleştirilmiş t (seed-eşli; kollar serpiştirilmiş); Wilcoxon + bootstrap %95 GA (10 000) raporlanır; karar t'ye göre.
- α = 0.05, Holm (6 test), **δ = 0.3 pp**; "Doğrulandı" ⇔ p_Holm < 0.05 ∧ ortalama fark ≥ δ ∧ GA alt > 0 (`istatistik.karar`, aynı).
  "p < 0.05 ama fark < δ" ayrı yazılır.
- n = 40 seed/kol, seed **2000–2039** (B0 2000–2004 T_94 kuyruğunda, 2005–2039 ana kuyrukta). **Kesme / ara bakış / erken durma YOK**;
  40 seed tamamlanır. Iraksayan koşum öldürülmez ve atılmaz.
- Analiz betiği koşumdan ÖNCE yazıldı ve mühüre girer: `scripts/ek_tahlil_in32.py` (bütün EK kuyrukları bitip `denetle` temizken bir kez).
- Güç (bilgi; ana §5 varsayımı σ_d ≈ 0.47–0.50 pp): n = 40, α_H = 0.05/6'da gerçek fark 0.3 pp için t-gücü ≥ %80 (ana §5: α/9, σ_d 0.468 → 0.86); birleşik
  "Doğrulandı" gücü gerçek fark δ'da ≈ 0.5 (yapısal, ana §5 notu). Küçük test kümeleri (IN32-50: 2 500) seed başına gürültüyü artırır.

## 6. İkincil (betimsel, Holm DIŞI, "post-hoc betimsel" etiketli)
- **Eşdeğerlik okuması:** her H_E için %95 GA ⊂ [−δ, +δ] ise "pratik eşdeğer (betimsel)"; karar değildir.
- **Alan-içi K eğilimi:** K ∈ {50, 100, 200} @ n_c 500 için R − B0 ve R − B2-akt ortalamaları ve log K'ye karşı OLS eğimi (3 nokta;
  yönlü hipotez YOK).
- **n_c etkisi:** IN32-100@500 ↔ ana K5 IN32-100@≈1217 (aynı sınıflar, aynı test görüntüleri; ayrı koşumlar, eşleşmemiş; yeniden koşulmaz).
- **Tiny-dışı alt küme:** Tiny-ortak sınıflar çıkarılmış sınıf-başı doğruluk ortalaması (metrics `alt_grup`).
- Süre/FLOP eşleşmesi, sure_gecerli oranı, geri çekilme sayıları, epoch/adım.

## 7. Kuyruklar ve sıra (şef başlatır; kademeli; GPU'da tek kuyruk)
1. `ek-in32-50-kal`, `ek-in32-100n500-kal`, `ek-in32-200-kal` (8'er satır, val, doğruluk gizli) → `ek_kalibrasyon.py uydur --veri ...` (§3).
2. `ek-in32-50-b0`, `ek-in32-100n500-b0`, `ek-in32-200-b0` (B0 2000–2004, test, maskeli) → `ek_k5_kuyruk_uret.py t-hedef`.
3. `ek-in32-50`, `ek-in32-100n500`, `ek-in32-200` (R + B2-akt 2000–2039, B0 2005–2039; seed-öncelikli serpiştirme; aşama 2 = her
   kolun ilk seed'i, aşama 3 = kalan). Beklentiler YALNIZ süre/termal/sonluluk içerir (test_acc kuralı YOK — hedef maskeli); doğruluk
   denetimi (sonlu, şans-üstü, tavan 0.816) yalnız bütün EK kuyrukları bitince `ek_k5_kuyruk_uret.py denetle --dogruluk` (GEÇTİ/İHLAL).
4. `ek_tahlil_in32.py` (bir kez).

## 8. Durma, sapma ve bütçe
- **Durma (yalnız mekanik):** EK mühür bozuk; kalibrasyon RED; süre bandı/termal ihlali (süre tekrarı); takılma (600 s ilerleme yok →
  aynı seed yeniden). Doğruluğa dayalı durma YOK. Bütçe aşımı EK kollarını KESMEZ (kullanıcıya bildirilir).
- Sapma: mühürden sonraki her değişiklik §9'a tarih + gerekçe ile; şef yeni sürümü `ek_muhur.py muhurle --ek-surum "<gerekçe>"` ile
  mühürler (eskisi korunur).
- **Bütçe tahmini (GPU-sa, duvar; K5 duvar ölçümlerinden satır ≈ T + 30–40 s):** kalibrasyon ≈ 0.35; IN32-50 120 satır × ≈ 60 s ≈ 2.0;
  IN32-100@500 120 × ≈ 95 s ≈ 3.2; IN32-200 120 × ≈ 160 s ≈ 5.3; tekrar payı ≈ 0.3 → **≈ 11.2 GPU-sa**. Şu ana dek `runs/` toplamı
  76.66 (+ şefin mek-head kuyruğu) → genel ≈ 88+ (~80 tavanının aşımı kullanıcı talimatına dayanır; makalede beyan).

## 9. Sapmalar (mühürden sonra)
- (yok)

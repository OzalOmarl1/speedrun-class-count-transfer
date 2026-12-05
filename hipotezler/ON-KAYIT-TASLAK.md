# MÜHÜRLÜ ÖN KAYIT — K3.5 + tur 2 + tur 4 öncesi (Ş1–Ş7) kararları ve H11 sonucu (R = B) işlendi; mühür `scripts/muhur.py muhurle` (şef, 2026-10-25; tarih-saat `sonuclar/muhur/MUHUR.json:zaman`, bu dosyanın sha256'sı `sonuclar/muhur/MUHUR.txt`)

# Ön Kayıt (iskelet) — Konu 2.6 "Do Speedrun Recipes Transfer?"

*Hazırlayan: hipotez-tasarimcisi (hafif mod, GPU'suz), 2026-10-12. İlk sürümler mühürsüzdü; mühür bilgisi §13'te. Mühür, kural
geliştirme (K4) bitip ilk FİNAL koşumundan ÖNCE yazılır (prompt §5.3 "Ön kayıt"). Taslak sürümlerde mühür-öncesi açık alan etiketiyle işaretlenen her alan
mühürden önce dolduruldu (revizyon 2026-10-25c). Mühürden sonra yapılan her değişiklik "sapma" olarak §10'a yazılır.*

*Revizyon 2026-10-25c (rakip-kurucu; yedek `ON-KAYIT-TASLAK.md.muhur_oncesi.bak`): MÜHÜR DEĞERLERİ işlendi. H11 resmî tahlili (`sonuclar/tahlil-tur4.md`, sha256 ad60e7ba…; `hipotezler/H11.md` Sonuç) ön-kayıtlı S0–S3 kuralıyla **R = B** seçti. `CUDA_VISIBLE_DEVICES="" muhur.py hazirla --aday B --tahlil sonuclar/tahlil-tur4.md` (2026-10-25T08:02:03, rc=0, uyarı yok) → `sonuclar/muhur/muhur_degerleri.json`. Bütün mühür-öncesi açık alanlar (§2.3, §3.1, §3.2, §5, §10-24, §13) bu değerlerle dolduruldu; işaret `[R-2026-10-25c]`. Yalnız CIFAR-100 val koşumlarına dayanır; hiçbir test kümesi ya da hedef-veri doğruluğu açılmadı. §11 değişmedi.*

*Revizyon 2026-10-25b (rakip-kurucu; yedek `ON-KAYIT-TASLAK.md.k5hazirlik_oncesi.bak`): K5 uygulama ŞEF KARARLARI (Φ_T n_deger = test, final koşumlarda nan_kes kapalı, hedeflerde `--konsol-maske`, betimsel T_95/T_96 5 seed) §10 madde 25'e ve §4'e işlendi; işaret `[R-2026-10-25b]`. Mühürden ÖNCE; hiçbir test kümesi ya da hedef-veri doğruluğuna dayanmaz.*

*Revizyon 2026-10-25 (rakip-kurucu; yedek `ON-KAYIT-TASLAK.md.tur4_oncesi.bak`): tur 4 (H11 birleşim kartı) öncesi ŞEF KARARLARI Ş1–Ş7
(`hipotezler/TUR4-PLAN.md` §6; **KULLANICI ÖN-ONAYI 2026-10-19: "önerilen kabul"**; şef uygulaması `orkestrasyon_durumu.md` 10-25 03:05) işlendi;
K4 bileşen sonuçları §3.2 tablosuna (H02, H06, H08 + Ş1/Ş3/Ş4 notları), K4 sapmaları §10 madde 24'e yazıldı; R üreticisi `scripts/r_hyp_uret.py`
(testler `scripts/testler/test_r_hyp_uret.py` 31/31). İşaret `[R-2026-10-25]`; döküm §16. H11 sonucuna bağlı alanlar (seçilen aday, N_dev, G payları,
σ̂_d / s\* / n̂, sha256) bu revizyonda mühür-öncesi açık alan olarak bırakıldı; revizyon 2026-10-25c'de dolduruldu. Bu revizyon hiçbir test kümesi ya da hedef-veri doğruluğuna dayanmaz.*

*Revizyon 2026-10-19b (rakip-kurucu; yedek `ON-KAYIT-TASLAK.md.tur2_oncesi.bak`): tur 2 öncesi ŞEF kararları 1–7 (18:26) +
KULLANICI kararları A–D (~22:10) işlendi; işaret `[R-2026-10-19b]`; döküm §15. Tur 1 tahlili `sonuclar/tahlil-tur1.md`.*

*Revizyon 2026-10-19 (rakip-kurucu; yedek `ON-KAYIT-TASLAK.md.k35_kullanici_oncesi.bak`): `hipotezler/ON-KAYIT-ONERILERI-K35.md`
önerileri ve `orkestrasyon_durumu.md` 08:21 ŞEF + 12:03 KULLANICI kararları işlendi. Değişen bölümler `[R-2026-10-19]` ile işaretli;
önerilerin kabul/ret dökümü §14. Bu revizyon hiçbir test kümesi ya da hedef-veri (Tiny/IN32) doğruluğuna dayanmaz (açılmadı).*

Bağlayıcı kaynaklar: `E:\yzmakaleuretimskill\IKINCI-CALISMA-PROMPT.txt` §4–§5; `konu.md` (bütçe); `orkestrasyon_durumu.md`
(17:13 araştırma sorusu inceltmesi; 21:25 kararları); `notlar/literatur-cipa.md`; `notlar/ikinci-hedef-veri-adaylari.md`;
`rakip/KURULUM.md`; `rakip/K3-PLAN.md`; `varyantlar/ortak/YAMALAR.md`; skill `deney-sozlesmesi.md` §K4–§K5.

---

## 0. Araştırma sorusu (17:13 inceltmesi; değiştirilmez)
Aktarım kaybı süre bütçesinin fonksiyonu mu? Kısa bütçede (airbench94 ölçeği, ~10 epoch) hangi bileşen bozuluyor ve bu
K (sınıf sayısı) ile n_c (sınıf başına eğitim örneği) ile nasıl değişiyor? K ve n_c'ye dayalı ÖN-KAYITLI bir uyarlama kuralı R,
sabit-süre bütçesinde ve süre–doğruluk Pareto'sunda B0/B1/B2'yi geçer mi? R, seçimde hiç kullanılmamış Tiny-ImageNet32 ve
ImageNet32-100'de sınanır.

Konumlandırma (dürüst): airbench96 CIFAR-100'de ayarsız 79.27% / 79.76% (arXiv:2404.00498v2 Ek B Tablo 5) → uzun bütçede
aktarım çalışıyor. airbench94 ölçeğinde CIFAR-100 sonucu literatürde BULUNAMADI (literatur-cipa §3.1-3). Boşluk kısa bütçe.

## 1. Veri, bölmeler ve (K, n_c) noktaları

| Veri | Rol | K | n_c (eğitim, val ayrıldıktan sonra) | N eğitim | Seçim kümesi | Kilitli test |
|---|---|---|---|---|---|---|
| CIFAR-10 | Yalnız replikasyon + kaynak çıpa (reçete değerleri) | 10 | 5000 (replikasyonda tam 50k) | 50 000 | YOK (seçim yapılmaz) | resmî test (replikasyon protokolü, literatürle aynı) |
| CIFAR-100 | Seçim/geliştirme | 100 | 450 | 45 000 | train'den seed'li 5k val (seed 20261012; `data/splits/cifar100_val.json`) | resmî test 10k — K5'te BİR KEZ |
| Tiny-ImageNet-200 → 32×32 (box) | 2. hedef (K ekseni) | 200 | 450 | 90 000 | train'den 50/sınıf val — **seçimde KULLANILMAZ** | resmî val 10k = test, BİR KEZ |
| ImageNet32-100 (Chrabaszcz box; CMC ImageNet-100 sınıf listesi) | 2. hedef (n_c ekseni) | 100 | 1216.9 = N/K (kurala giren tanım; dengesiz: min 704 / medyan 1250 / max 1250 — K2, data_manifest) | 121 689 | train'den 50/sınıf val — **seçimde KULLANILMAZ** | resmî val 5k = test, BİR KEZ |

- **Tanımlanabilirlik uyarısı (tasarımı belirleyen gözlem):** CIFAR-10 (K=10, n_c=5000) → CIFAR-100 (K=100, n_c=450)
  geçişinde log(K oranı) = log 10 = +2.30, log(n_c oranı) = log 0.09 = −2.41; N≈sabit olduğu için iki eksen neredeyse
  eş-doğrusal. **Yalnız bu iki noktadan bir hiperparametrenin K'ye mi n_c'ye mi bağlı olduğu ayırt edilemez.** Çözüm (§3.2):
  her bileşenin sürücü değişkeni (K ya da n_c) mekanizmaya göre ÖNCEDEN atanır; Tiny (yalnız K değişir) ve ImageNet32-100
  (yalnız n_c değişir) bu atamaları ayrı ayrı yanlışlanabilir kılar. Ek olarak (KARAR 4, 2026-10-12): CIFAR-10 n_c=450 kalibrasyon noktası (K=10, n_c=450; yalnız seçim tarafında) — CIFAR-100 ile aynı n_c'de yalnız K değişir (§12-A).
- Normalizasyon/whitening istatistikleri yalnız eğitim alt kümesinden (V5); whitening'in "ilk 5000" görüntüsü val içermez (port P1).
- Test eğitim kümesi (21:25 KARAR): BİRİNCİL `--egitim-kumesi split` (seçimdeki 45k / hedeflerde train−val); `tam` yalnız betimsel ikincil.
- Yakın-kopya (Barz & Denzler 2020: CIFAR-100 testinin %10'u): ciFAIR-100 görüntüleri KULLANILMAZ (lisans yazılı değil); yalnız yakın-kopya test indisleri (bizim dHash ≤4 listemiz + ciFAIR'in yayımlanan kopya listesi) çıkarılarak K5 SONRASI duyarlılık analizi (şef, 2026-10-14; §12-D).
- **Hedef-val gizliliği (şef kararı 2026-10-19; mekanik):** hedef verilerde (Tiny-ImageNet32, ImageNet32-100) val koşumu YALNIZ
  (a) `rakip_kos.py --dogruluk-gizle` ile (kalibrasyon / bellek yoklaması: doğruluk hiçbir çıktıya yazılmaz, yalnız şans-üstü
  `saglik_ok` bool'u) ya da (b) B2-hedef'in "yalnız konsol maskesi" kipiyle (`b2_tpe --veri <hedef>` zorunlu kip; rakip_kos
  `--konsol-maske`) koşulur. (b)'de hedef val doğruluğu YALNIZ B2-hedef sürücüsünün optuna DB'sinde ve koşum `metrics.json`
  dosyalarında bulunur; `denemeler.csv`, `dogrulama.csv`, `dondurulmus.json`, `durum` çıktısı, stdout/progress maskelidir.
  Şef ve R'nin geliştirilmesi/kararları bu dosyaları OKUMAZ; B2-hedef dondurması ve aktarım yalnız etkin parametreleri
  (`params` = `params_etkin`) okur. `b2_aktarim.py` hedef veride `--bolum val` üretmez (rc=2). Hedef doğruluğu yalnız K5'te test
  kilidi açılınca, bütün kollar için birlikte açılır.

## 2. Kollar (rakipler ve yöntem)

### 2.1 B0 — naif port (21:25 KARAR)
`varyantlar/ortak/airbench94.py` (legacy/airbench94 + P0–P7), **yalnız çıkış katmanı K sınıf**, `--norm kaynak` (CIFAR-10 sabitleri),
hyp override yok. **B0 @ ½T_94 / 2T_94 (ŞEF Ş2, KULLANICI ÖN-ONAYI 2026-10-19) `[R-2026-10-25]`:** reçete + Φ_T doldurucu (R ve B2 ile AYNI
kural; CIFAR-100'de E = 4.826 / 19.850, `butce_doldurucu.py hesapla --T 26.21 | 104.84 --genislik 1 --batch 1024 --tta 2`); B0 @ T_94 = 9.9
epoch (tanım). Hedeflerde B0 @ T_94^hedef = 9.9 epoch (T_94^hedef'in tanımı §4). σ̂_d vekil hücreleri (H03 0.5× / 2×) §5'teki gibi kalır. Pareto noktaları için aynı ilkeyle `airbench95.py` / `airbench96.py` portları (B0_ab95, B0_ab96).
**Uyarı:** `scripts/rakip_kos.py` CIFAR-10 dışı veride varsayılan olarak `egitim` normalizasyonu seçer → B0 ve B0-köklü bütün
K4 kartları `--norm kaynak`'ı AÇIKÇA vermelidir. `rakip/K3-PLAN.md` §2'deki "`--norm egitim` varsayılan" ifadesi 21:25 kararıyla
çelişiyor → şef K3 öncesi düzeltmeli.

### 2.2 B1 — standart ResNet-18 (21:25 KARAR; K3-PLAN §3)
`uoguelph-mlrg/Cutout@287f934e` ResNet18(num_classes=K) (DeVries & Taylor 2017; airbench Tablo 5'teki 77.54/78.04 bu kod).
- Uzun-bütçe referansı: 200 epoch, batch 128, Nesterov SGD m=0.9, wd 5e-4, lr 0.1, MultiStep [60,120,160] γ=0.2, crop+flip; **3 seed**;
  yalnız doğruluk (süresi raporlanmaz). Çıpa 77.54 ± 0.31 (test, 50k).
- Sabit-saniye kolu B1@T: ısınma + 50 adımlık kalibrasyonla adım süresi t̂ → N = ⌊(T − t_eval)/t̂⌋ adım, **bütçe-farkında lineer
  azalma** (Li, Yumer, Ramanan 2020, ICLR); CUDA-event birikimi T'yi aşarsa kesilir; final değerlendirme zamanlanan bölgede
  (TTA'sız — standart reçete). Basamaklı çizelgeyi ortadan kesmek (saman adam) YAPILMAZ. MultiStep'in [0.3,0.6,0.8]·N oranlı hâli ikincil kol.
- Protokol farkları (B1'e de verilen hızlandırmalar): veri GPU'da, AMP fp16, channels_last, eğitim-alt-kümesi normalizasyonu.

### 2.3 B2 — eşit HPO bütçesiyle ayarlanmış airbench (en önemli rakip)
- **Bütçe tanımı (sayım):** N_dev = K3.5'ten mühüre kadar BİZİM tarafımızda CIFAR-100 val üzerinde değerlendirilen bütün
  (konfigürasyon × seed) koşumları — B0-K4 ebeveyn koşumları, bütün kart seviyeleri, kural-adayı koşumları, ön-uçuş HARİÇ
  (seed 900–901 analize girmez) ama tekrar koşumları DAHİL. K3'ün B0 kalibrasyon koşumları (her iki tarafa ortak bilgi) iki tarafta da sayılmaz.
  **İstisna — KAL2 (ŞEF KARARI 2026-10-19; cömertlik yönü) `[R-2026-10-19]`:** K3 KAL2 kalibrasyonunun CIFAR-100 val koşumları
  (`^KAL2_`, 47 koşum, seed 0, `k3-kal2`) "kalibrasyon" amaçlıydı ama doğrulukları K3.5'te okundu ve kart tasarımını değiştirdi (H06 c12
  seviyesinin çıkarılması, H09'un yazılması, H07b gerekçesi, H04 notu); B2 bu bilgiye erişmedi → bu koşumlar N_dev'e, geliştirme
  GPU-saatine ve G atamasına **sıradan geliştirme koşumu gibi EKLENİR** (aşağıdaki "N_dev sayım kuralı" ek-dahil maddesi).
  Sayaç: `gunluk/deney-gunlugu.md` bütçe sayacı + `kosum.py durum` dökümü; mühürde sayı yazılır (ara sayım 2026-10-19, K4 öncesi: 47 = yalnız KAL2 ek-dahil, 0.964 GPU-sa;
  plan ≈ 497 = tur 1 170 + KAL2 47 + tur 2 90 + tur 3 55 + H11 135; geliştirme GPU-sa plan ≈ 13.7; G payları plan 90 / 283 / 124) `[R-2026-10-25]`.
  **MÜHÜR DEĞERİ `[R-2026-10-25c]`:** **N_dev = 497** (`n_dev_say.py --baslangic 2026-10-19T07:35:00 --bitis 2026-10-25T08:02:03 --G 26.21 52.42 104.84`; KAL2 ek-dahil 47 koşum / 0.964 GPU-sa; tekrar 0; süre-geçersiz 0); geliştirme GPU-sa **13.57**; G dökümü ½T/T/2T 90 / 283 / 124 koşum (1.52 / 6.82 / 5.23 GPU-sa, ölçekli); `b2_tpe.py pareto-pay` (tavan, taban 70): pay **90 / 283 / 124** (toplam 497, taban_ek 0), deneme (N−50)/2 = 20 / 117 / 37; aktarım G: yok. `sonuclar/muhur/n_dev.json` sha256 b2f0f03c… Dökümü 362 (tur 1–3, KAL2 dahil) + 135 (H11). **B2 planı** (`muhur_degerleri.json:b2_plan`; sıra §2.3 KARAR c): `c100_T94` pay 283, 117 deneme, `--gpu-sa-hedef 6.818` ÖNCE; `c100_T94x05` 90 / 20 / 1.521 ve `c100_T94x2` 124 / 37 / 5.232 (T_94 donmuşu ikinci başlangıç); B2 tahmini ≈ 13.59 GPU-sa (≥ geliştirme 13.57). **Ara sayım tur 1 sonu `[R-2026-10-19b]`** (`n_dev_say.py
  --baslangic 2026-10-19T07:35:00 --G 26.21 52.42 104.84`; `sonuclar/tahlil-tur1.md` §7): **N_dev = 217** = K4 tur 1 170 (B0 20, H03 75, H05 40,
  H09 20, ablasyon 15) + KAL2 ek-dahil 47; geliştirme GPU-sa 5.72; G dökümü ½T 45 / T 123 / 2T 49 koşum (0.72 / 2.96 / 2.04 GPU-sa).
- **Cömertlik kuralı:** N_B2 = N_dev **ve** B2'nin GPU-saati ≥ geliştirmenin GPU-saati olacak şekilde (ikisinden büyüğü) deneme eklenir.
  Gerekçe: kart koşumlarımızın bir kısmı (epoch ×3, genişlik ×2) T_94'ten pahalı; yalnız sayı eşitlemek B2'ye daha az GPU-saati verir.
- **Arama uzayı** (kuralın dokunabildiği her düğmeyi kapsar → B2 kısıtlanmaz; merkez = reçete değeri):

| Anahtar | Aralık | Dağılım |
|---|---|---|
| `opt.lr` (1024 örnek başına) | [11.5/4, 11.5×4] | log-düzgün |
| `opt.momentum` | [0.6, 0.95] | düzgün |
| `opt.weight_decay` | [0.0153/4, 0.0153×4] | log-düzgün |
| `opt.bias_scaler` | [16, 256] | log-düzgün |
| `opt.label_smoothing` | [0, 0.75] | düzgün (He 2019 sabit-boşluk öngörüsü 0.714'ü kapsar) |
| `opt.whiten_bias_epochs` | {0,1,2,3,4,5} | kategorik |
| `opt.batch_size` | {512, 1024, 2048} — K3 teşhisi (2026-10-19, `sonuclar/k3-kal-teshis.md`): 2048 w≤1.5'te uygun, **w2×2048 bellek-uygun DEĞİL** → §3.1 bellek-uygunluk kısıtı + ön-kayıtlı geri çekilme (uzay tablosu değişmez; etkin hücre geri çekilir). **KAL2 uygunluk tablosu (K3, `sonuclar/kalibrasyon/hucre_uygunluk.json`, `^KAL2_`; DOLDURULDU `[R-2026-10-19]`):** CIFAR-100 12/12 hücreden 11 uygun — yalnız w2×b2048 UYGUN DEĞİL (teşhis T10 dışlaması); Tiny-ImageNet32: b2048'de w ≥ 1 UYGUN DEĞİL (w1: ayrılan 0.951·kart; w1.5: örnek-başı 4.97×; w2: CIFAR'dan kalıtım), diğer 9 hücre uygun; ImageNet32-100: YALNIZ w0.75×b512, w0.75×b1024, w1×b1024 uygun (w1×b1024 = B0 reçetesi, ayrılan 0.904·kart), diğer 9 hücre (c) ayrılan tepe ≥0.92·kart / (b) örnek-başı / kalıtım ile uygun değil (w1.5×b2048 yoklaması 900 s'de kesildi → "ölçülmemiş = uygun değil") | kategorik |
| `aug.translate` | {0,1,2,3,4} | kategorik |
| `aug.cutout` (yama gerekir, H06) | {0,4,8,12} | kategorik |
| genişlik çarpanı (`net.widths` üçü birden) | {0.75, 1, 1.5, 2} | kategorik |
| `net.scaling_factor` | [1/36, 4/9] | log-düzgün |
| `net.batchnorm_momentum` | [0.3, 0.9] | düzgün |
| `net.tta_level` | {0,1,2} | kategorik |
| son-katman lr çarpanı (yama gerekir, H05) `[R-2026-10-19b]` | **[0.25, u]**, **u = max(10, 2·m\*, m_max_test)** (ŞEF KARARI 2026-10-19b, cömert seçenek (b)). m\* = R'nin CIFAR-100'de kullanacağı head-lr çarpanı (H05 ÖLDÜR → 1; H05 TUT + H05b ÖLDÜR → 10; H05b TUT → H05b'nin doğrulanmış seviyesi); m_max_test = K4'te CIFAR-100'de bir seviyenin BÜTÜN seed'lerinde ıraksamasız sınanmış en büyük m (H05b koşulursa ≤ 80). Formül H05b koşulmadan ÖNCE yazıldı; uygulama B2 başlamadan ve mühürden önce: `b2_tpe.py ara --head-lr-m-yildiz m* --head-lr-m-max-test m_max_test` (varsayılan = eski [0.25, 10]; parametreler `ayarlar.uzay_parametreleri`'ne yazılır, sürdürmede farklıysa rc=2; ½T/2T aramaları ve B2-hedef AYNI m*/m_max_test ile). Örnek: m\*=10, m_max_test=80 → u = 80. **K4 değerleri `[R-2026-10-25]`:** H05 TUT + H05b ÖLDÜR → **m\* = 10**; H05b m80 ön-uçuşta ıraksadı (seviye düştü), m40 bütün seed'lerde ıraksamasız → **m_max_test = 40** → **u = max(10, 20, 40) = 40**; `b2_tpe.py uzay --head-lr-m-yildiz 10 --head-lr-m-max-test 40` kuru çalıştırma (2026-10-25) rc=0, `uzay_ozeti` **8c23ee5be6b5afec** (mühür anında yeniden çalıştırılıp yazılır). B2-hedef Tiny: `--hedef-genislet R_tiny_params.json` ile u değişmez (2·θ_R^Tiny = 32.5 [B/A, Ş1] ya da 40 [C] ≤ 40; lr 28.34 ∈ [2.875, 46]) → uzay özeti aynı; `--kapsama` rc=0 (C/B/A üçü için kuru). Kesin dosya seçilen adayla (R = B) `[R-2026-10-25c]`: Mühür anı (`b2_tpe.py uzay --head-lr-m-yildiz 10 --head-lr-m-max-test 40`): u = 40, uzay_ozeti **8c23ee5be6b5afec** (kapsama R_cifar100: tam, rc=0); B2-hedef Tiny `--hedef-genislet R_tiny_params.json`: uzay_ozeti 8c23ee5be6b5afec (kapsama R_tiny: tam, rc=0). Dosyalar `sonuclar/muhur/b2_uzay_c100.json`, `b2_uzay_tiny.json` (sha256 MUHUR.txt). IN32 R_in32 değerleri CIFAR-100 uzayında da kapsanıyor (kapsanmayan yok). | log-düzgün |
| normalizasyon | {kaynak, egitim} | kategorik |
| `opt.train_epochs` | **serbest değil**: ortak "bütçe doldurucu" (§3.1-Φ) T'yi dolduracak epoch'u hesaplar | — |

- **Algoritma (öneri): Optuna TPE** (`TPESampler(multivariate=True, seed=<sabit>, n_startup_trials=20)`; budama YOK).
  Gerekçe: karışık (sürekli+kategorik) ~15 boyutlu uzayda, yüzlerce deneme ölçeğinde TPE'nin rastgele aramadan güçlü olduğu
  raporlanır (Bergstra ve ark. 2011, NeurIPS "Algorithms for Hyper-Parameter Optimization"; Akiba ve ark. 2019, KDD "Optuna");
  rastgele arama (Bergstra & Bengio 2012, JMLR 13:281–305) daha zayıf rakip olurdu → rakibi güçlendiren seçim TPE.
  Budama kapalı: budama aynı sayımda daha çok konfigürasyon denetir ve "deneme" birimini bulanıklaştırır.
- **Başlangıç bilgisi eşitliği:** deneme 0 = B0 reçetesi (`enqueue_trial`); kuralın sahip olduğu CIFAR-10 çıpası B2'ye de verilmiş olur.
- **Prosedür (bizim tarama→doğrulama düzenimizin aynası):** (1) her deneme = konfigürasyon × 2 seed (ortalama val_acc; seed bloğu
  3000+); (2) en iyi 10 konfigürasyon 5 taze seed'le yeniden (50 değerlendirme, N_B2'ye sayılır); (3) 7-seed ortalaması en yüksek
  konfigürasyon donar. Deneme sayısı = (N_B2 − 50)/2.
- **Seçim ölçütü:** CIFAR-100 val `val_acc`, AYNI süre bütçesinde (bütçe doldurucu; ölçülen medyan süre T'nin ±%5'inde değilse
  deneme geçersiz → yeniden kalibrasyon). Seçimden sonra K5'te R ile AYNI n seed final (§5; planlama n = 40; ½T_94/2T_94'te H_P5 için n_uç = 69, seed 1000–1068 `[R-2026-10-19b]`).
- **Pareto bütçeleri:** N_B2, bütçe ızgarası G'nin noktalarına bizim geliştirme koşumlarımızın G'ye dağılımıyla AYNI oranda bölünür
  (her geliştirme koşumu ölçülen süresine en yakın G noktasına atanır).
  KARAR (şef, 2026-10-14, B2-KURULUM §6-6): (a) payı 0 < pay < 70 olan G noktasında pay **70'e yükseltilir** (taban; toplam N_dev'i
  aşabilir — fazlalık rakip lehine ve raporlanır); (b) payı 0 olan G noktasında arama yapılmaz, CIFAR-100 T_94'te donmuş B2 konfigürasyonu
  bütçe doldurucuyla o G'ye taşınır (R'nin Φ_T aktarımıyla simetrik); (c) ½T_94 ve 2T_94 aramaları T_94 araması BİTTİKTEN sonra koşar ve
  T_94'te donmuş B2 konfigürasyonu, B0'dan sonra ikinci başlangıç denemesi olarak eklenir (bilgi eşitliği: R de ½T/2T'de T_94 geliştirmesinden
  öğrenilmiş bilgiyi kullanır). Gerekçe: taslak prosedürü (2-seed tarama + 10×5 doğrulama) <70'te kurulamaz; payı kısmak rakibi zayıflatır.
- **Seed düzeni (şef, 2026-10-14, B2-KURULUM §6-3):** bütün B2 denemeleri ORTAK 3000/3001, doğrulama 3100–3104 — bizim tarama 100–104 /
  doğrulama **200–214** `[R-2026-10-19: KULLANICI KARARI (1), 10 → 15]` ortak-seed düzenimizin aynası (eşleşmiş sıralama, konfigürasyonlar arası
  seed gürültüsü ortak). B2 prosedürü (en iyi 10 konfigürasyon × 5 taze seed) DEĞİŞMEZ; aynalık sayım düzeyinde korunur (N_B2 ≥ N_dev; bizim
  doğrulamamızın 15 seed'e çıkması N_dev'i büyütür → B2'nin deneme sayısı da otomatik büyür).
- **N_dev sayım kuralı (şef, 2026-10-14, B2-KURULUM §6-2):** `runs/*` içinde `.done rc=0` ve `metrics.val_acc` olan, CIFAR-100 val
  (`meta.json`: veri=cifar100, bolum=val), K3.5 başlangıcından mühüre kadar başlamış koşumlar; seed 900–901 (ön-uçuş), K3 B0 seed 0–4,
  `KAL_*`, `B2_*` ve `R_FINAL*` HARİÇ; `-tekrar` DAHİL; rc≠0 sayılmaz. Geliştirme GPU-saati = aynı kümenin `.done:sure_sn` toplamı.
  Mekanik sayaç `scripts/n_dev_say.py` (çıktı: sayım + G-nokta süre listesi → `b2_tpe.py pareto-pay`).
  Ek (2026-10-14): K3 B0 tekrarları (`k3-b0-tekrar`) ve `B1_*` HARİÇ; `sure_gecerli≠1` koşumlar N_dev/GPU-saatine SAYILIR ama G atamasından
  dışlanır (termal askı süreyi şişirir; oran >%10 → uyarı). Her G noktasında B2 GPU-saati hedefi = `gpu_sa_olcekli` (toplam geliştirme
  GPU-saati, G'ye atanan süre oranında; G'den dışlanan koşumların saati de B2'ye verilir — cömertlik yönü). Pay-0 noktalarında taşıma `scripts/b2_aktarim.py`.
  **Ek-dahil kuralı (ŞEF KARARI 2026-10-19; mekanik, `n_dev_say.VARSAYILAN_EK_DAHIL = ("^KAL2_",)`, varsayılan AÇIK) `[R-2026-10-19]`:**
  varyantı `^KAL2_` olan koşumlar zaman penceresinin BAŞLANGICINDAN ve `^KAL2_` ad-deseni dışlamasından MUAF tutulur ve SAYILIR; diğer
  bütün kurallar aynen uygulanır (bitiş sınırı, ön-uçuş seed'i, `.done rc=0`, `meta` veri=cifar100 + bolum=val, `val_acc` var, test kilidi)
  → Tiny/IN32 KAL2 satırları `veri_degil`, rc≠0 yoklama sayılmaz; K3 B0 seed (0–4) kuralı bu koşumlara uygulanmaz (seed 0 kalibrasyon
  seed'i, kuyruk `k3-kal2`). Ek-dahil koşumlar N_dev'e (+1/koşum), geliştirme GPU-saatine (`.done:sure_sn`) ve G atamasına (kendi
  `egitim_sure_sn`'leriyle, log-en yakın G, `sure_gecerli=1` — `b2_tpe.pareto_pay` ile AYNI kural) sıradan geliştirme koşumu gibi
  girer; `n_dev.json:ek_dahil_n / ek_dahil_gpu_sa` ayrıca raporlanır. Ara sayım (2026-10-19, `--baslangic 2026-10-19T07:35:00`, K4 öncesi):
  **47 koşum, 0.964 GPU-sa; G = {26.21, 52.42, 104.84} s'ye 30 / 13 / 4** (e3 koşumları ≈16–30 s → ½T_94). Etki: ½T_94 payı (SIRALAMA §4
  planında 60 → taban 70) KAL2'nin 30 koşumuyla büyür; K4+B2 ≈ 28.2 → ≈29.2 GPU-sa (tavan 30; 2026-10-19b'den beri ~31, §4). `--ek-dahil-yok` yalnız denetim içindir
  (eski kural); mühür sayımı varsayılanla yapılır. Testler: `scripts/testler/test_n_dev.py` D sınıfı (21/21).
- **İkinci hedeflerde B2 (öneri: iki ayrı kol):**
  - **B2-aktarım (BİRİNCİL, zorunlu):** CIFAR-100'de donmuş B2 konfigürasyonu, yalnız çıkış K sınıf + hedefin T'siyle bütçe doldurucu.
    Kural R ile simetrik: ikisi de hedefte SIFIR değerlendirme kullanır → H_P8/H_P9 adil.
  - **B2-hedef (İKİNCİL, üst referans):** hedefin kendi val'inde TPE. Eşit bütçe (N_dev değerlendirme × hedef başına ~2–2.7× maliyet)
    iki hedefte ≈ 2×N_dev×(2–2.7)×T_94 GPU-saati → K5 tavanını (eski 20 GPU-sa; 2026-10-12 hesabı) tek başına aşar (SIRALAMA.md hesabı).
    KARAR (şef, 2026-10-12, KARAR 3): yalnız Tiny-ImageNet32'de, bütçe = min(N_dev eşdeğeri, 8 GPU-sa), "eşit bütçe değil /
    azaltılmış" etiketiyle İKİNCİL; ImageNet32-100'de B2-hedef YOK. R'nin B2-hedefe karşı
    ön-kayıtlı hipotezi YOK (betimsel: "hedefe özgü HPO ne kazandırır").
    **Bütçe yeri (KULLANICI KARARI (3) 2026-10-19) `[R-2026-10-19]`:** B2-hedef Tiny (≤ 8 GPU-sa) toplam ~75 GPU-sa tavanının İÇİNDE, K5 kalemiyle
    birlikte (§4 "Bütçe tavanı" satırı). Yalnız konsol-maske kipiyle (§1 hedef-val gizliliği).
    **Uzay genişletmesi (ŞEF KARARI 2026-10-19b; mekanik, mühürde) `[R-2026-10-19b]`:** B2-hedef Tiny uzayı = CIFAR-100 B2 uzayı (aynı u) + R'nin Tiny'de
    üreteceği değerleri (mühürdeki Tiny hyp JSON'u, θ_R^Tiny) kapsayacak genişletme: log düğmede θ aralık dışındaysa [min(alt, θ/2),
    max(üst, 2θ)], head-lr'de her zaman üst = max(u, 2θ); label_smoothing'de üst = max(0.75, min(0.95, θ + 0.05)); kategorik değer
    seçeneklerde olmalı, diğer düz düğmeler aralıkta olmalı (değilse kural tanımsız → rc=2, şef). Kod: `b2_tpe.uzay_kur(...,
    hedef_genislet=θ_R^Tiny)` / `b2_tpe.py ara --hedef-genislet <R_tiny_params.json>`; mühür denetimi `b2_tpe.py uzay ... --kapsama
    <R_tiny_params.json>` (rc=0 ⇔ kapsıyor). B2-aktarım etkilenmez (donmuş CIFAR-100 konfigürasyonu; `ek_baslangic_yukle` donmuş
    dosyanın kendi uzay parametreleriyle doğrular). Testler `test_b2_istat.py` J sınıfı.

### 2.4 R — uyarlama kuralı
Biçim §3'te; son hâli mühürde. R'nin tek girdisi (K, n_c, N, T); hedefte hiçbir değerlendirme görmez.

## 3. Uyarlama kuralının BİÇİMİ (aday aileler; son hâl mühürde)

### 3.1 İki katman: R(K, n_c, T) = Ψ_{K,n_c} ∘ Φ_T
- **Φ_T — bütçe katmanı (serbest katsayısı YOK; yazarların CIFAR-10 ayarı):** airbench94/95/96 reçete ailesi aynı (K=10, n_c=5000)
  noktasında farklı bütçeler için ayarlanmış (KURULUM.md §4 tablosu: epoch 9.9/15/37; lr 11.5/10/9; wd 0.0153/0.0153/0.012;
  translate 2/2/4; cutout 0/0/12; genişlik 64-256-256 / 128-384-384 / 128-384-512). Φ_T: T için süresi ≤ T olan en büyük aile üyesinin
  mimarisi + şablonu; epoch sayısı **bütçe doldurucu** ile E = (T − t_sabit)/t_epoch(konfig, N) (t_sabit = whitening init + TTA süresi,
  t_epoch = K3/K4 ölçümlerinden kalibre edilmiş birim süre; B2 ile ORTAK fonksiyon). Çizelge şekli reçetedeki gibi adım-oranlı
  (ısınma %23, lineer iniş, lookahead α ∝ (t/T)³) → bütçe-farkında (Li ve ark. 2020).
  **Bu katman, augmentation/lr'nin BÜTÇEYLE değişimini veriden değil, yazarın kendi CIFAR-10 reçetelerinden alır** — böylece
  (K, n_c) katsayıları bütçe etkisiyle karışmaz.
- **Φ_T kalibrasyonu ve bellek-uygunluk kısıtı (şef kararı 2026-10-19; `rakip/K3-KAL-TESHIS.md` §D, sonuç `sonuclar/k3-kal-teshis.md`;
  B2, B2-aktarım, R ve kartlar için AYNI, mekanik):**
  *Ölçüm iskelesi düzeltmesi.* K3 kalibrasyonunda köprümüzün (port P6) ısınma koşusunun veri tensörlerini ölçülen koşum boyunca
  GPU'da tuttuğu (CIFAR ≈1.2 GiB, Tiny ≈2.4 GiB) ve 6 GB kartta Windows WDDM sistem-belleği taşmasına yol açtığı bulundu (yavaş
  fazda güç 28–34 W; epoch paritesine bağlı 3.5× yavaşlama; teşhis T02'de süreç paylaşılan belleği +376 MB). Rakibin kendi
  `__main__`'inde bu durum yoktur. Teşhis (ön-kayıtlı eşiklerle): ısınma yerellerini bırakmak (`--isinma-birak`) CIFAR w2 b1024'te
  tek/çift oranını 3.48 → 1.00, süreyi 80.1 → 43.7 s'ye indirdi; Tiny w1.5/w2 normal hıza döndü; cudnn.benchmark sebep değil;
  CIFAR w1 normal hücre değişmedi (16.57 vs 16.56 s; **T_94 = 52.42 s geçerli**). Bütün airbench kolları (B0, B2, B2-aktarım, R,
  kartlar, kalibrasyon) ısınma yerellerini ölçülen koşumdan önce bırakarak koşturulur (sayısal sonuç değişmez; CPU'da bit-bit
  doğrulandı). Bütçe doldurucu kalibrasyonu bu ayarla BAŞTAN yeniden ölçülür (`KAL2_*`; Tiny w1 hücresi −%1.4 değiştiği için
  karışık sürüm kullanılmaz) ve yalnız `egitim_sure_sn ≤ 1.5·2·T_94 = 157.3 s` koşumlarından uydurulur (`uydur --maks-sure 157.3`).
  *Bellek-uygunluk kuralı (eşikler KAL2'den ÖNCE sabit; `butce_doldurucu.UYGUNLUK_ESIK`).* Bir (veri, genişlik, batch) hücresi KAL2
  koşumlarında (a) tek/çift epoch ms/adım medyan oranı > 1.10, (b) örnek-başı adım süresi aynı genişliğin (her iki veri) en hızlı
  hücresinin 1.5 katından büyük ya da (c) ayrılan tepe bellek ≥ 0.92·kart ise **uygun değildir**; ölçülmemiş hücre uygun sayılmaz;
  küçük veride uygun olmayan hücre, ölçülmemişse daha büyük veride de uygun değildir (kalıtım). Teşhisle önceden dışlanan: CIFAR
  w2×b2048 (T10: 1254 ms/adım > 822, ayrılan tepe 6196/6141 MB). Tablo `butce_doldurucu.py uydur --uygunluk-desen '^KAL2_'` ile
  kalibrasyon dosyasına gömülür; uygun olmayan hücrenin ölçümü uydurmaya girmez. **Ön-kayıtlı geri çekilme** (B2 TPE, B2-aktarım,
  R, kartlar — `KalibrasyonTablosu.geri_cekil`): önerilen hücre uygun değilse (1) aynı batch'te bir alt genişlik (azalan sırayla
  ilk uygun), (2) yoksa batch 1024'te aynı ya da alt genişlik. B2 TPE'de amaç fonksiyonu f(geri_çekil(x)) olur (budama/eleme yok;
  `user_attrs.params_etkin/geri_cekilme`). Çıkarılan hücreler, geri çekilme sayıları ve B0_ab95'in düzeltilmiş süresi raporlanır.
  *IN32-100 notu `[R-2026-10-19]`:* uygunluk tablosuna göre IN32-100'de w1×b512 uygun DEĞİL (ayrılan 0.925·kart) → batch kaynaklı bir
  b512 önerisi ön-kayıtlı sırayla (aynı batch'te alt genişlik önce) **w0.75×b512** verir, yani genişliği de değiştirir. Öneri (a): kural
  KAL2'den ÖNCE kayıtlıydı ve doğruluk-kör de olsa şimdi değiştirmek tasarım ayarı gibi görünür → sıra DEĞİŞMEZ; mühürde IN32 etkin
  hücresi açıkça yazılır. **ÇÖZÜLDÜ (ŞEF + KULLANICI (C) 2026-10-19b `[R-2026-10-19b]`): (a) — kural aynen.** Tiny'de w1×b512 uygun.
- **Ψ_{K,n_c} — veri katmanı:** yalnız K4'te tek-değişkenli kartı **TUT** alan bileşenler (bozulma ≥ 0.3 pp, p<0.05, taze seed'de)
  kurala girer (cimrilik ilkesi); diğerleri reçete değerinde kalır.
  Genel aile: θ_c(K, n_c, T) = θ_c^{Φ_T} · (z_c / z_c^{src})^{a_c}, z_c ∈ {K, n_c} **mekanizmayla önceden atanır**, z_c^{src} CIFAR-10 değeri.
  Tek serbest katsayı a_c, iki noktadan TAM belirlenir: a_c = log(θ̂*_c / θ_c^{src}) / log(z_c^{C100} / z_c^{src}), θ̂*_c = CIFAR-100'de
  taze seed'lerle doğrulanmış en iyi seviye (kart). Ayrık bileşenler (TTA düzeyi, normalizasyon kaynağı) için kural ayrık seçimdir.

### 3.2 Bileşen → aday fonksiyon ailesi → sürücü değişken (öneri; mühürde kesinleşir)

| Bileşen (kart) | Sürücü (önceden atanan) | Aday aileler | Literatür dayanağı | Hedef öngörüsü (yanlışlanabilir) |
|---|---|---|---|---|
| Label smoothing ε (H02) | **K** | F1 sabit (a=0); F2 güç yasası ε = 0.2·(K/10)^a (a CIFAR-100'den); **F3 sabit logit-boşluğu ε = K/(K+40)** (katsayısız: CIFAR-10'daki ε=0.2'nin hedef dağılımında verdiği optimum logit boşluğu log(K(1−ε)/ε+1)=log 41 korunur → K=100: 0.714, K=200: 0.833) | He ve ark. 2019 (arXiv:1812.01187) §5.2 optimum logit boşluğu (K=1000, ε=0.1 → ≈9.1); Müller ve ark. 2019 Tablo 2 (CIFAR-100 ResNet-56 0→0.1: +0.6); ε'nin K ile ölçeklendiği doğrudan çalışma BULUNAMADI (literatur-cipa §5) | Tiny'de ε, CIFAR-100'den FARKLI (F2/F3 ekstrapolasyon); ImageNet32-100'de AYNI. **K4 SONUCU `[R-2026-10-25]`: H02 ÖLDÜR** (şef ham; resmî tahlil tur 2+3 kesinleştirir): tarama (n=5, vs B0) ε 0 −0.81 · 0.05 −0.13 · 0.1 +0.01 · 0.3 −0.26 · 0.5 −0.32 · **0.714 −2.48 (F3 YANLIŞLANDI)**; doğrulama ε=0.1 −0.217 pp [−0.479, 0.044] (n=15). → **F1, a = 0, ε = 0.2** her veride (Tiny ve IN32'de 0.2; yukarıdaki "Tiny'de FARKLI" öngörüsü F2/F3 içindi, düştü). "TUT − LS" zorunlu birleşim adayı TETİKLENMEDİ |
| Son-katman lr çarpanı m_h (H05, H05b) `[R-2026-10-19b]` | **K** | m_h = (K/10)^a; **a mekanik:** H05 ÖLDÜR → a = 0; H05 TUT ve H05b ÖLDÜR → **a = 1** (m\* = 10; katsayısız "m ∝ K"); H05b TUT → a = log₁₀(m\*_H05b). **Ekstrapolasyon koruması (ŞEF ONAYI 2026-10-19b):** hedefte m_h = min((K/10)^a, m_kararlı), m_kararlı = K4'te CIFAR-100'de bir seviyenin bütün seed'lerinde (≥5) ıraksamasız görülen en büyük m (yalnız kararlılık bilgisi, doğruluk değil; a > log m_kararlı / log 20 iken bağlar, ör. m_kararlı = 80 → a > 1.46). Bağlarsa ayrıca raporlanır. B2-aktarım etkilenmez. **K4 + ŞEF Ş1 `[R-2026-10-25]` (KULLANICI ÖN-ONAYI 2026-10-19):** H05 TUT (m=10: +2.41 [2.21, 2.62], n=15), H05b ÖLDÜR (m20 −0.41, m40 −3.36 vs m=10, n=5; m80 ön-uçuşta ıraksadı) → **a = 1, m_kararlı = 40**. Koruma **ETKİN çarpan** üzerinde uygulanır: **m·lr/lr_src ≤ m_kararlı** (lr_src = 11.5) — m_kararlı lr = 11.5'te ölçüldü, kararlılık mutlak head adımına bağlı (ölçülmüş kararlı mutlak head lr 460, çöken 920); yalnız kararlılık bilgisi. Global lr da K ile büyüdüğünden (H08) Tiny B/A'da m = 40·11.5/28.34 = **16.23** (mutlak 460; literal okuma m=20 → 567, sınanmamış bölge); Tiny C (lr 11.5) m = 20 (bağlamaz); CIFAR-100 ve IN32'de iki okuma aynı (m=10). Metin netleştirmesi lr bileşeni TUT aldıktan sonra yapıldı → §10-24 | kaynak yok — keşif. Mekanizma (türetilmiş): her sınıf satırı pozitif gradyanı örneklerin ~1/K'sından alır | Tiny'de m_h ↑ (a=1 → 20), IN32-100'de aynı (m\*) |
| Augmentation yoğunluğu (cutout boyutu, H06) | **n_c** (bütçe etkisi Φ_T'de) | s = s^{Φ_T} · (n_c/5000)^b | Cubuk ve ark. 2020 (RandAugment §4.1: optimum büyüklük eğitim kümesi büyüdükçe artar); Arazo ve ark. 2021 (BMVC) Tablo 6: ResNet-18 CIFAR-100 10 epoch'ta ek augmentation zararlı (RICAP −6.81, RandAugment −15.02, mixup −2.76 pp); airbench96 cutout CIFAR-100 +0.49 (40 ep) | IN32-100'de (n_c ↑) daha güçlü; Tiny'de CIFAR-100 ile aynı. **K4 SONUCU `[R-2026-10-25]`: H06 ÖLDÜR** (tarama, kart kuralı max Δ̄ ≤ 0; doğrulama koşulmadı): s=4 −0.72, s=8 −2.12 pp vs B0 100–104 (n=5) → **cutout 0; Ψ'ye GİRMEZ → R'de n_c terimi YOK**. IN32-100 (yalnız n_c değişir) R'nin "n_c'ye uyarlama gerekmez" öngörüsünün sınavı olur; yukarıdaki "IN32'de daha güçlü" öngörüsü düştü |
| Global lr (H08) `[R-2026-10-19b]` | **K** (ŞEF KARARI 2026-10-19b, §12-I ÇÖZÜLDÜ; H08 verisi GÖRÜLMEDEN, H08 kuyruğu başlamadan; tur 1 sonuçlarının bilindiği beyanıyla). Alternatif n_c ataması mühürde "atama-değiştirme kontrolü" olarak yazılır. Gerekçe (`ON-KAYIT-ONERILERI-TUR2.md` m.3): T_94'te eksik-uyum rejimi → optimum adımı optimizasyon tarafı belirler; iki optimizasyon kanalı (gradyan gürültü ölçeği McCandlish 2018; softmax eğriliği p(1−p), olasılık kütlesinin K ile yayılması) K'ye bağlı; batch (H09) ve head-lr (H05) de K'ye atanmıştı (iç tutarlılık). Önceki "n_c önerilir" notu K3.5 öncesiydi (2026-10-12) | lr = lr^{Φ_T} · (K/10)^{a_lr}; H08 ÖLDÜR → a_lr = 0; H08 TUT → a_lr = log(lr̂\*/11.5)/log 10. Tiny lr = 11.5·20^{a_lr}; IN32-100 lr = lr̂\* (alternatif n_c: Tiny = lr̂\*, IN32 = 11.5·(1216.9/5000)^{a'}) | Chrabaszcz ve ark. 2017: optimum lr aralığı çözünürlük/genişlik boyunca "does not change much"; McCandlish ve ark. 2018: zor veri → büyük gürültü ölçeği | a≈0 beklenir. **K4 SONUCU `[R-2026-10-25]`: H08 TUT** (şef ham; kart kuralı ≥ +0.3 & p < 0.05): tarama (n=5, vs B0) ×0.5 −2.14 · ×0.71 −1.08 · ×1.41 +0.07 · ×2 +0.40; doğrulama **lr×2 = 23.0: +0.544 pp [0.397, 0.691]** (n=15, t = 7.9) → "a≈0" öngörüsü YANLIŞLANDI; **a_lr = log₁₀(23/11.5) = 0.30103**. Tiny lr = 11.5·20^0.30103 = **28.34**, IN32 lr = **23.0** (alternatif n_c ataması: Tiny 23.0, IN32 11.5·0.24338^−0.2879 = 17.28; koşulmaz). **Sınırlama (beyan):** en iyi seviye ızgara KENARI (×2); ızgara genişletilmedi (H05b'nin aksine genişletme kartı yazılmadı) → lr̂\* alttan sınırlı bir tahmin olabilir |
| Genişlik (H04) | **T** (Φ_T) varsayılan; H04 sınır-fazlası TUT alırsa **K** | çarpan w = (K/10)^a | kaynak yok (izole); airbench Tablo 4 1.5×ep+1.5×gen birleşik +0.96 (C10, TTA'lı) | — **K4 `[R-2026-10-25]`:** H04 TUT (ön; sınır fazlası w2 ≈ +1.73 pp @ sabit 9.9 ep, 141 s; tahlilci kesinleştirir) → ön-kayıtlı atama **K**, a_w = log₁₀2 = 0.30103; **ŞEF Ş4 (KULLANICI ÖN-ONAYI 2026-10-19):** ızgara {0.75, 1, 1.5, 2}, ızgara üstü → **2** (kalibre üst sınır; Tiny 20^0.301 = 2.46 → 2), ara değer → log-en-yakın ızgara noktası (`r_hyp_uret.izgara_kirp`; üç veride ara değer oluşmaz); ardından uygunluk geri çekilmesi (IN32 → 0.75×512). Genişliğin K-ataması H11'de **aday A** olarak sınanır (birincil öngörü: A reddedilir). Sonuç `[R-2026-10-25c]`: H11'de **A seçilmedi** (S3: D̄_T(A − B) = −3.53 pp [−4.19, −2.87], p 1.6e-8; Â −5.75; `sonuclar/tahlil-tur4.md` §3) → **K-ataması yanlışlandı, genişlik Φ_T'de reçete (w = 1)**. Kartın ek bulgusu: "genişlik (K-ataması) sabit bütçede birleşimde zararlı" — kapsamı YALNIZ ½T_94 ve T_94 (2T'de A − B = +0.12 [−0.17, +0.40], ayırt edilemez). K5 ablasyonunda R − genişlik YOK. |
| Epoch (H03) | **T, N** (Φ_T doldurucu) | serbest değil | airbench Tablo 4; Arazo 2021 Tablo 6; Li 2020 | — |
| TTA düzeyi (H07) | **T** (süre payı) | ayrık: {0,1,2} | airbench Tablo 4 (+0.76, C10) | K'dan bağımsız varsayım |
| Normalizasyon (H01 — **İPTAL**, KULLANICI KARARI (A) 2026-10-19b `[R-2026-10-19b]`) | — (kart koşulmaz; R'de reçete değeri `--norm kaynak` kalır; B2 uzayındaki `norm` boyutu DEĞİŞMEZ) | — | KURULUM §5-#10 | — |
| Batch (H09) `[R-2026-10-19]` | **K** (yalnız aşağıdaki koşul sağlanırsa; alternatif n_c ataması mühürde yazılır) | ayrık {512, 1024} (2048 KAL2 e3'te −10 pp ve b2048 hücreleri kısıtlı; b256 ölçülmedi = uygun değil) | McCandlish ve ark. 2018 (kritik batch, karmaşık veri → büyük gürültü ölçeği; rakip öngörü); KAL2 e3 b512 +3.0…+4.8 pp (n=1) | Koşul (H09 sonucundan ÖNCE yazıldı): H09 TUT **VE** koşullu ablasyon (b512 @ 9.9 epoch) Δ_A ≥ 0.3 pp, p < 0.05 → Ψ'ye girer (görev zorluğu → adım sayısı). Δ_A < 0.3 → kazanç bu GPU'nun örnek-başı hızından → batch Ψ'ye GİRMEZ, Φ_T'de yazar reçetesi (1024) kalır; B2 bu avantajı kendi uzayında kullanabilir (raporlanır). ŞEF KARARI (6) 2026-10-19: ayrıntı yalnız H09 TUT olursa ele alınır; IN32-100 geri çekilme notu §3.1. **K4 + ŞEF Ş3 `[R-2026-10-25]`:** H09 TUT (+0.67 [0.48, 0.87], n=20) VE ablasyon Δ_A = +0.40 ≥ 0.3, p = 0.0027 → **koşul SAĞLANDI**, batch Ψ'ye girer (beyan: Δ_A GA alt ucu 0.16 < 0.3, marj sınırda). Ayrık eşik **K_b = √(10·100) = 31.6** (log-orta nokta; (10, 100] aralığındaki her K_b iki hedefte aynı sonucu verir → sonuç-etkisiz): K ≥ K_b → 512 (CIFAR-100, Tiny, IN32 → 512; IN32 etkin hücre geri çekilmeyle 0.75×512) |
| Whitening, optimizatör | değişmez (kart yok; whitening etiketsiz → K'dan bağımsız varsayım) | — | airbench §3.1–3.2 | — |

- **Atama-değiştirme kontrolü (ikincil, keşif):** mühürde her TUT bileşen için ALTERNATİF atamanın (K↔n_c) öngördüğü hedef değeri de
  yazılır; hedeflerde iki atamanın R'si de koşulmaz (bütçe), ama K5 ablasyonunda tek bileşen için betimsel kıyas yapılabilir `[ŞEF]`.
- **Serbest katsayı sayısı:** |C_TUT| üs + ayrık seçimler (≤ ~6). Hepsi YALNIZ CIFAR-100 val'de (CIFAR-10 çıpası reçete değeriyle
  birlikte iki nokta) sabitlenir; ikinci hedeflerde HİÇ ayarlanmaz, hedef val'i hiçbir karar için okunmaz.
- **Etkileşim riski:** tek-boyutlu taramalar etkileşimi kaçırır → kural adayı birleşimi, G'nin her noktasında (15 taze seed, 300–314
  `[R-2026-10-19]`) val'de sınanır; birleşim ebeveyninden kötüyse en zayıf bileşen çıkarılır (sayım N_dev'e girer).
  **LS × head-lr (ŞEF KARARI 2026-10-19b) `[R-2026-10-19b]`:** H02 (ε) ve H05/H05b (m) aynı mekanizmayı (logit ölçeği/güven) hedefler. İkisi de TUT
  alırsa birleşim kartının ≤3 adayından biri ZORUNLU olarak "TUT bileşenler − LS" (ε = 0.2), diğeri "bütün TUT bileşenler"dir. Seçim
  300–314 seed'lerinde T_94 ortalamasıyla; fark < 0.3 pp ise cimrilik gereği LS'siz aday seçilir. Ön-kayıtlı öngörü: birleşimde LS'nin
  katkısı H02'nin B0 üzerindeki D_H02'sinden küçük olur. **[R-2026-10-25] TETİKLENMEDİ** (H02 ÖLDÜR; ε = 0.2 bütün adaylarda).
  **Birleşim kartı = H11 `[R-2026-10-25]`** (H10 id'si ε × bütçe tetikleyicisine ayrılmıştı, tetiklenmedi → **H10 emekli**, ŞEF Ş7): iç içe adaylar
  C = {H05} ⊂ B = {H05, H09, H08} ⊂ A = {H05, H09, H08, H04}, G = {26.21, 52.42, 104.84} s × seed 300–314 (135 koşum), seçim H11 §3 (S0–S3;
  T_94'te D̄ ≥ +0.3 pp ∧ p < 0.05 ∧ log-T yamuk Â ≥ 0). C = ebeveyn kolu (H05_hl10) 300–314'te yeniden koşulur; **B0 300–314'te KOŞULMAZ
  (ŞEF Ş5)** — seçim adaylar arası eşleştirilmiş, B0'a farklar vekil hücrelerle (B0_ab94 n=20; H03 0.5× / 2× n=15) eşleşmemiş ve betimsel.
  **A @ ½T_94 (E 1.93, 169 adım < min_adim 261; whiten_bias_epochs 3'ten kısa) satırı için min_adim kuralı UYGULANMAZ (ŞEF Ş6)**;
  Φ_T doldurucu reddederse (T ≤ t_sabit ya da uygun hücre yok) satır DUR + şef (`r_hyp_uret.py` rc=2).
- **Φ_T birim-süre kalibrasyonu (DOLDURULDU `[R-2026-10-19]`):** `sonuclar/kalibrasyon/butce_kalibrasyon.json` (KAL2, `--isinma-birak`,
  `uydur --maks-sure 157.3 --uygunluk-desen '^KAL2_'`; 78 ölçüm, bağıl RMS %0.57, maks %2.6, serbestlik 43, negatif t_sabit yok; uygun
  olmayan 7 koşum atıldı; sağlık: T_94 → w1 b1024 E = 9.834, beklenen 52.44 s) — sha256 `8671756ecceed6895b87e6494a7d11ddc6a945f058c23647c1012d095384b56d`;
  uygunluk tablosu `hucre_uygunluk.json` sha256 `0b82e28a7f1915b802b1bf2992a81151184caaa90ee652e7218ebfae46d52e0c` (2026-10-19). Mühürde
  hash'ler yeniden doğrulanır; değişmişse yeniden kalibrasyon gerekçesiyle §10'a yazılır. B2, B2-akt, R ve kartlar AYNI dosyayı kullanır.
  **Ara doğrulama 2026-10-25 `[R-2026-10-25]`:** iki dosyanın sha256'sı yukarıdakilerle AYNI (değişmedi); kalibrasyona gömülü uygunluk tablosu
  `hucre_uygunluk.json` ile hücre hücre aynı (36 hücre; `test_r_hyp_uret.py` F sınıfı). Mühür anındaki son doğrulama `[R-2026-10-25c]`: `butce_kalibrasyon.json` 8671756e… (ön-kayıttakiyle AYNI); `hucre_uygunluk.json` 0b82e28a… (ön-kayıttakiyle AYNI); gömülü uygunluk tablosu `test_r_hyp_uret.py` F sınıfıyla denetlendi (2026-10-25, mühür hazırlığında yeniden koşuldu: 31/31 OK).
- **R'nin son hâli (MÜHÜR DEĞERİ `[R-2026-10-25c]`; R = B):** R(K, n_c, N, T) = Ψ_K ∘ Φ_T, bütün sürücüler **K**, n_c terimi yok. m = min((K/10)^1, 40·11.5/lr) · lr = 11.5·(K/10)^0.30103 · B = 512 (K ≥ K_b = 31.6) · w = 1 (genişlik Φ_T'de reçete) · ε 0.2, TTA 2, cutout 0, translate 2, wd 0.0153, norm `kaynak` · ardından `geri_cekil(veri, w, B)` · E(T) = (T − t_sabit)/t_epoch (Φ_T doldurucu, tta 2). **a_c:** a_m = 1, a_lr = 0.30103 (a_w kullanılmaz). Hedeflerin T'si mühürden SONRA ölçüleceği için JSON'lar T-parametriktir (`phi.T = null`; `params` = B2 uzayının 15 anahtarı):
  CIFAR-100 (K 100): m 10, lr 23.0, 1×512 (geri çekilme yok), t_sabit 0.9530 s, t_epoch 4.8495 s, 87 adım/epoch; Tiny (K 200): m_literal 20 → **16.23** (Ş1 koruma bağladı; mutlak head lr 460), lr 28.34, 1×512, t_sabit 1.8618 s, t_epoch 9.7548 s, 175 adım/epoch; IN32-100 (K 100): m 10, lr 23.0, istenen 1×512 → **etkin 0.75×512** (geri çekilme (1)), t_sabit 0.7267 s, t_epoch 9.8996 s, 237 adım/epoch. t_sabit örnekleri val boyuyla (K5'te n_deger = test, §10-25a). **Atama-değiştirme kontrolü (n_c ataması, KOŞULMAZ):** CIFAR-100 m 10 / lr 23.0 / B 512; Tiny m 10 / lr 23.0 / B 512; IN32 m 3.86 / lr 17.27 / B 512.
- **R'nin biçimi — aday düzeyinde SABİT (H11 §1; ŞEF Ş1/Ş3/Ş4/Ş6) `[R-2026-10-25]`:** R(K, n_c, N, T) = Ψ_K ∘ Φ_T, kaynak çıpası airbench94
  (lr 11.5, B 1024, m 1, w 1, ε 0.2, TTA 2, cutout 0, translate 2, wd 0.0153, norm `kaynak`). Bütün sürücüler **K**; **n_c terimi yok**.
  m = min((K/10)^1, 40·11.5/lr) [A, B, C] · lr = 11.5·(K/10)^0.30103 [A, B; C: 11.5] · B = 512 ⇔ K ≥ 31.6, aksi 1024 [A, B; C: 1024] ·
  w = clip_ızgara((K/10)^0.30103) [yalnız A; B, C: 1] · ardından `geri_cekil(veri, w, B)` · E = Φ_T doldurucu (`epoch_doldur`, tta 2, n_deger).
  Kaynak: K=10 → airbench94 AYNEN (Ψ; Φ_T T_94'te 9.834 ep, −%0.7). Üretici **`scripts/r_hyp_uret.py`** (`uret`, `hepsi` → R_cifar100 /
  R_tiny / R_in32_params.json T-parametrik: E(T) = (T − t_sabit)/t_epoch; `params` = B2 uzayının 15 anahtarı); testler
  `scripts/testler/test_r_hyp_uret.py` **31/31** (K=10 sınır koşulu; H11 §1a tablosu C/B/A × G; C@T_94 hyp_etkin = tur 1 `H05_hl10` koşumununki,
  train_epochs hariç; H11 §1b tablosu Tiny @106.78 / IN32 @143.23; Ş1/Ş3/Ş4/Ş6; B2 kapsama). Aday değerleri (T örnekleri yalnız gösterim):

  | Veri | Aday | m (Ş1) | lr | w×B istenen → etkin | E @T (adım) |
  |---|---|---|---|---|---|
  | CIFAR-100 @52.42 | C / B / A | 10 / 10 / 10 | 11.5 / 23.0 / 23.0 | 1×1024 / 1×512 / 2×512 (geri çekilme yok) | 9.834 (423) / 10.613 (924) / 4.061 (354) |
  | Tiny @106.78 | C / B / A | 20 / **16.23** / **16.23** | 11.5 / 28.34 / 28.34 | 1×1024 / 1×512 / 2×512 (Ş4: 2.46 → 2) | 9.908 (863) / 10.756 (1883) / 4.121 (722) |
  | IN32-100 @143.23 | C / B / A | 10 / 10 / 10 | 11.5 / 23.0 / 23.0 | 1×1024 / 1×512 → **0.75×512** / 2×512 → **0.75×512** (A ≡ B) | 9.907 (1169) / 14.395 (3412) / 14.395 (3412) |

  **Seçilen aday (MÜHÜR DEĞERİ `[R-2026-10-25c]`):** **R = B** = {H05, H09, H08} (H11 §3 S0–S3, tahlil sonuclar/tahlil-tur4.md); a_c: m 1.00000, lr 0.30103; bütün sürücüler K, n_c terimi yok; Ş1 etkin koruma m·lr/11.5 ≤ 40. R JSON'ları (`r_hyp_uret.py hepsi --aday B --cikti-dir sonuclar/r_hyp`): `R_cifar100_params.json` 75bfc770…, `R_tiny_params.json` c161f35d…, `R_in32_params.json` 41bd6faf…. CIFAR-100 @G: E 5.2081 / 10.6128 / 21.4221, adım 454 / 924 / 1864. Tam sha256: `R_cifar100_params.json` `75bfc770e87ede0b2597b26591167f37d53aa5151d46f5b837f074601e2a173d`; `R_tiny_params.json` `c161f35d73b64c92850bb8f3852d684bb5942d1465cceddd989642654b45317c`; `R_in32_params.json` `41bd6faf1a40ed1d054396f0795f6ad83f8973be97a0f0346d4d6067e0c38cd6`.

## 4. Bütçe tanımları
- **T_94** = CIFAR-100 val'de B0_ab94'ün geçerli (`sure_gecerli=1`) koşumlarının MEDYAN `egitim_sure_sn`'si (K3; ≥5 seed).
  T_95, T_96 aynı tanımla B0_ab95 / B0_ab96'dan. Hedef veride T_94^{hedef} = mühürden SONRA hedefte B0'ın ilk 5 final seed'inin
  medyan süresi (yalnız süre; bu koşumların doğruluğu final analizine B0 kolu olarak girer, hiçbir seçim için okunmaz).
  **K3 ölçümleri (DOLDURULDU `[R-2026-10-19]`; runs/ metrics.json'dan yeniden hesaplandı, 5/5 `sure_gecerli=1`):**
  **T_94 = 52.42 s** (B0_ab94 s0–4; K3-KAL-TESHIS T01 ile `--isinma-birak` altında değişmediği doğrulandı: 16.57/16.56 s) → G =
  {**26.21, 52.42, 104.84**} s; **T_95 = 174.94 s** (`B0_ab95v2` s0–4, `--isinma-birak`; eski `B0_ab95` 227.8 s köprü yapıntısıyla şişkin,
  yalnız tarihsel); **T_96 = 638.57 s** (B0_ab96 s0–4; teşhiste anomalisiz). Betimsel: B0_ab94muon 16.40 s, B0_ab96faster 166.60 s (ikisi
  DERLEMELİ — §8; süreleri legacy kollarla doğrudan kıyaslanmaz).
- **Bütçe uyumu:** bir kolun ölçülen medyan süresi T'nin ±%5'i içinde olmalı; değilse doldurucu yeniden kalibre edilir ve kol
  yeniden koşulur (finalden önce). ~~İkincil analiz: eşit-FLOP karşılaştırması~~ → **ZORUNLU FLOP ekseni (ŞEF KARARI 2026-10-19)
  `[R-2026-10-19]`:** bütün süre–doğruluk Pareto figür ve tablolarında (i) her noktanın derleme durumu (§8) işaretlenir, (ii) aynı noktalar
  `flop_tahmini` ekseninde eş-panel olarak ZORUNLU raporlanır, (iii) süre ekseninde Pareto üyeliği iddiası yalnız AYNI derleme durumundaki
  kollar arasında yapılır. Karar istatistikleri (§5) değişmez. (Örnek, K3: FLOP ekseninde ab95v2 1.21e15 < faster 2.81e15; süre ekseninde
  tersi — derleme yapıntısı.)
- **Bütçe tavanı (KULLANICI KARARI (3) 2026-10-19; `konu.md`) `[R-2026-10-19]`:** toplam **~75 GPU-sa** (eski 60). Dağılım (SIRALAMA §4 ek-yük
  modeli o(E) ≈ 30 + 0.75·E s): K3 fiilî ≈ 12.7; K4 + B2 ≤ 30 (tahmin ≈ 28.2, KAL2 ek-dahil ile ≈ 29.2; o tarihte tavan değişmedi — 2026-10-19b: ~31, aşağıdaki madde); K5 (n = 40) ≈ 24.2
  + B2-hedef Tiny ≤ 8 → ≈ 32.2; toplam ≈ 74.1 (KAL2 ile). Aşım bildirimi eşiği 75. B2'nin bütçesi hiçbir durumda KISILMAZ (§11 yasaklar).
  Epoch-içi değerlendirme ek-yük azaltmak için KAPATILMAZ (ŞEF KARARI 2026-10-19; protokol sabit kalır, §8).
- **Bütçe güncellemesi (KULLANICI KARARLARI A/B ~22:10 + ŞEF 6, 2026-10-19b) `[R-2026-10-19b]`:** **K4 + B2 tavanı 30 → ~31 GPU-sa** (H05b koşulur,
  H01 İPTAL — −0.50 geliştirme, −0.50 B2 aynası); **genel tavan ~75 → ~80 GPU-sa** (konu.md, yedek `.tur2_oncesi.bak`).
  **Tur 1 gerçek maliyeti 5.51 GPU-sa** (194 koşum) — durdurulan ilk `k4-tur1` denemesi (9 koşum, 0.248) ve `k4-h05-kontrol` (1 koşum, 0.023)
  DAHİL (ŞEF KARARI 6; plan 5.24; `sonuclar/tahlil-tur1.md` §7). Bu iki kalem N_dev'e girmez (ön-uçuş/analiz dışı) ama K4 bütçe sayacına
  ve tavan denetimine GİRER. Projeksiyon (SIRALAMA §4 / TUR2-PLAN §3 ek-yük modeli): K4 + B2 en kötü ≈ 30.4 (öneri 30.9 − H01 1.0 +
  H05b dahil), beklenen ≈ 29.1 → ~31 içinde. Aşım sırası değişmez: (1) yedek kaldırılır, (2) birleşim kartı 3 → 2 aday; B2 KISILMAZ.
  Genel: K3 ≈ 12.7 + K4/B2 ≤ 31 + K5 (n = 40) ≈ 24.2 + **H_P5 G-uç ek seed'leri ≈ 3.4** (§5; B0 + B2 × {½T, 2T} × 29 ek seed × (59.8 +
  149.7) s) + B2-hedef Tiny ≤ 8 ≈ **79.3** (≤ ~80).
- **Pareto ızgarası G:** KARAR 1 (2026-10-12): birincil G = {½·T_94, T_94, 2·T_94}, **n seed (§5; planlama 40 — KULLANICI KARARI (3))**; T_95/T_96 BETİMSEL (≤10 seed). Gerekçe (eski not, tarihsel — 2026-10-12 hesabı; n ve tavan §4/§5'te güncel): 17:13 kararı "airbench94 → 95 → 96 ölçeği" diyor; 25 seed × 4 kol ×
  T_96 (≈15×T_94, K3-PLAN tahmini) yalnız T_96 için ≈25 GPU-sa → K5 tavanı (20) aşılır. Öneri: **G = {½·T_94, T_94, 2·T_94}**
  (birincil, 25 seed); T_95/T_96 noktası K3'ün B0_ab95/ab96 (5 seed, val) + R@T_96 5 seed val ile BETİMSEL (bütçeye bağımlılık
  sorusunun uzun ucu; literatürde Tablo 5 zaten var).
  **K5 betimsel T_95/T_96 (ŞEF KARARI 2026-10-25b) `[R-2026-10-25b]`:** kol başına **5 seed (1000–1004)**, CIFAR-100 test ("≤10 seed" kuralı içinde; genel ~80 GPU-sa tavanı gereği). Kollar `scripts/k5_kuyruk_uret.py` `k5-cifar100-betimsel` (B0_ab95 @T_95 = 174.94 s, B0_ab96 @T_96 = 638.57 s, reçete portları); R @T_95/T_96 üretilmez (Φ_T'nin aile seçimi r_hyp_uret'te yok — açık nokta, betimsel). Holm dışı; bütçe aşımında **İLK kesilecek kalem** budur (ön-kayıtlı kollar ASLA kesilmez) — §10-25d.

## 5. Birincil hipotezler (doğrulayıcı; yalnız K5'te, kilitli test BİR KEZ)

**Neden val değil test:** CIFAR-100 val (5k) geliştirmede yüzlerce kez kullanılır (N_dev ≈ 520–560 = SIRALAMA §4 K3.5 planı 475–510 + KAL2 ek-dahil 47 `[R-2026-10-19]`). 5k val'in
örnekleme SE'si %70 doğrulukta √(0.7·0.3/5000) ≈ 0.65 pp — seçim iyimserliği bu ölçekte ve iki tarafta EŞİT DEĞİL (B2 TPE
~200 konfigürasyondan seçer, R birkaç adaydan). Bu yüzden doğrulayıcı karşılaştırma kilitli test üzerinde; val'deki taze-seed
karşılaştırması ikincil (§6).

| Id | Hipotez | Metrik | Karşılaştırma | Veri / bütçe |
|---|---|---|---|---|
| H_P1 | R, sabit süre T_94'te B2'yi geçer | test_acc (TTA dahil, kolun kendi tta düzeyi) | R − B2, seed-eşli | CIFAR-100 test, T_94 |
| H_P2 | R, T_94'te B0'ı geçer | test_acc | R − B0 | CIFAR-100 test, T_94 |
| H_P3 | R, T_94'te B1@T_94'ü geçer | test_acc | R − B1@T_94 | CIFAR-100 test, T_94 |
| H_P4 | R'nin süre–doğruluk eğrisi B2'ninkinin üstündedir (Pareto) | A(R,B2) = G üzerinde log-T yamuk ortalaması: A = Σ_i ½(Δ_i+Δ_{i+1})·log(T_{i+1}/T_i) / log(T_max/T_min), Δ_i = acc_R(T_i) − acc_B2(T_i); seed başına hesaplanır | A > 0 | CIFAR-100 test, G |
| H_P5 `[R-2026-10-19: KULLANICI KARARI (4)]` | Aktarım kaybı bütçeyle azalır (GÖRELİ hata ölçeğinde) | **Birincil:** Λ_rel(T) = (err_B0(T) − err_B2(T)) / err_B0(T), err = 1 − test_acc (B2 = kuraldan bağımsız ayarlı referans; "ayarla giderilebilen hata payı"); seed başına r_s(T) = (err_B0,s − err_B2,s)/err_B0,s (aynı seed indeksi; H03b ile aynı tanım), d_s = r_s(½T_94) − r_s(2T_94); marj **δ_rel = 0.3 pp / 30.52 % = 0.00983** (sabit; K3 B0_ab94 val ortalama hatası — test verisinden hesaplanmaz). **İkincil (rapor, Holm dışı, karar değil):** pp hâli Λ(T) = acc_B2(T) − acc_B0(T), Λ(½T_94) − Λ(2T_94) | d̄ > 0 (karar §5 "Doğrulandı" kuralı, δ yerine δ_rel; `istatistik.aile_analizi` hipotez-başı `delta`) | CIFAR-100 test, G uçları |
| H_P6 | R, Tiny-ImageNet32'de B0'ı geçer | test_acc | R − B0 | Tiny test, T_94^{Tiny} |
| H_P7 | R, ImageNet32-100'de B0'ı geçer | test_acc | R − B0 | IN32-100 test, T_94^{IN} |
| H_P8 | R, Tiny'de B2-aktarımı geçer | test_acc | R − B2-akt | Tiny test |
| H_P9 | R, IN32-100'de B2-aktarımı geçer | test_acc | R − B2-akt | IN32-100 test |

- **Test:** iki yönlü eşleştirilmiş t-testi, seed-eşli farklar (aynı seed indeksi her kolda; kollar koşum sırasında serpiştirilir
  → zaman/termal kayması eşleşir). Duyarlılık: Wilcoxon işaretli sıra + bootstrap %95 GA (10 000 yeniden örnekleme) raporlanır;
  KARAR t-testine göre. Çıkarım eğitim rastlantısallığı üzerinedir, sabit test kümesine koşulludur (makalede yazılır).
- **α = 0.05; Holm ailesi:** KARAR 2 (2026-10-12) **tek aile = H_P1…H_P9 (9 test)** (en tutucu; en küçük eşik 0.05/9 ≈ 0.0056).
  (KARAR 2 ile kapandı; tarihsel alternatif:) iki aile (F1 = CIFAR-100: H_P1–H_P5; F2 = hedefler: H_P6–H_P9) — katkı (iii) ve (iv) ayrı iddialar.
- **Pratik marj δ = 0.3 pp** (konu.md durma kuralıyla aynı ölçek). "Doğrulandı" ⇔ Holm-düzeltilmiş p < 0.05 **VE** ortalama fark ≥ δ
  **VE** %95 GA alt sınırı > 0. Yalnız p<0.05 ama fark < δ → "istatistiksel olarak anlamlı, pratik marjın altında" (ayrı yazılır).
- **Seed sayısı (güç kuralı):** n = max(25, ⌈((t_{1−α_H/2} + t_{0.80})·σ_d / δ)²⌉), σ_d = K3/K4'te ölçülen seed-eşli fark std'si
  (en kötü kol çifti), α_H = 0.05/9. Not: CIFAR-100 run-std'si için literatürde airbench değeri
  BULUNAMADI; ResNet-18 0.31 pp (DeVries, 5 koşum) yalnız bağlam (literatur-cipa §5.1).
  **K3 ölçümü ve planlama değeri (DOLDURULDU `[R-2026-10-19]`; `sonuclar/hata-analizi.md` §5):** havuzlanmış run-std (5 airbench kolu,
  CIFAR-100 val) σ = 0.355 pp (df = 20, %95 GA [0.272, 0.513]); seed eşlemesi varyansı düşürmüyor (kollar arası korelasyon ≤ 0.34) →
  **σ_d (planlama) = √2·0.355 ≈ 0.50 pp → n = 40** (KULLANICI KARARI (3) 2026-10-19: K5 kol başına n = 40). Kuralın harfi ("en kötü çift",
  ab95v2 − ab94, n = 5) 0.52 → 43 verirdi; o çift K5'te yok ve n = 5'in %95 üst sınırı 1.25 pp (bilgisiz) → planlamada havuzlanmış tahmin.
  **Mühürde yeniden ölçüm kuralı (mekanik):** K4 bitince hücre run-std'leri s_c, df ≥ 14 olan şu hücrelerden hesaplanır: B0 ailesi @G
  (T_94: `B0_ab94` 100–104 ∪ 200–214; ½T_94 / 2T_94: H03'ün 0.5× / 2× epoch seviyeleri, 200–214) ve kural adayı (birleşim kartının mühüre
  giden adayı) @G (300–314). s* = bu hücrelerin havuzlanmış std'si; ancak bir hücrenin varyansı havuzun geri kalanından tek yönlü F
  testiyle anlamlı büyükse (p < 0.05/hücre sayısı) s* = o hücrenin std'si ("en kötü" ilkesi, muon'daki 3.2× gibi). σ̂_d = √2·s*
  (eşleme kazancı varsayılmaz); n̂ = formül(σ̂_d). **Karar:** n̂ ≤ 40 → **n = 40** (kullanıcının onayladığı bütçe; K4 varyansı görüldükten
  sonra n'i AŞAĞI çekmek araştırmacı serbestliğidir, yapılmaz); n̂ > 40 → mühürden ÖNCE kullanıcıya bildirilir: n̂'ye çıkmak (bütçe
  aşımı) ya da n = 40'ta kalıp δ'daki gücü beyan etmek — seçim mühüre yazılır, K5 koşumları başladıktan sonra n değişmez (§9).
  **MÜHÜR DEĞERİ `[R-2026-10-25c]` (σ̂_d, s*, hücre listesi, n̂, kesin n):** Mühür (H11 R = B): hücre std'leri (pp): B0_ab94 @T_94 (100–104 ∪ 200–214) 0.287 (df 19, F 0.71, p 0.799); H03_ep0p5x @½T_94 (200–214) 0.425 (df 14, F 1.88, p 0.0422); H03_ep2x @2T_94 (200–214) 0.301 (df 14, F 0.80, p 0.666); H11_B_g05 @26.21 (300–314) 0.356 (df 14, F 1.19, p 0.3); H11_B_g1 @52.42 (300–314) 0.360 (df 14, F 1.22, p 0.276); H11_B_g2 @104.84 (300–314) 0.238 (df 14, F 0.47, p 0.94). F eşiği 0.05/6: anlamlı büyük hücre yok → s* = 0.331 pp (havuz) → σ̂_d = 0.468 pp → n̂ = 36 → **n̂ = 36 ≤ 40 → n = 40 (aşağı çekilmez)**. **Kesin n = 40** (n̂ ≤ 40 → kullanıcı bildirimi gerekmez). Güç (`sonuclar/tahlil-tur4.md` §8; n = 40, σ_d 0.468, gerçek fark 0.3 pp, α_H = 0.05/9, MC 20 000): t-gücü 0.86, birleşik "Doğrulandı" gücü 0.50, birleşik %80 MDE 0.362 pp. Duyarlılık (bilgi; resmî DEĞİL, kural seçilen adayla işletildi): C hücreleriyle n̂ 45, A hücreleriyle n̂ 6824.
  **Ara değer (tur 1 sonu; `sonuclar/tahlil-tur1.md` §5) `[R-2026-10-19b]`:** hücreler B0_ab94 @T_94 (n=20) s = 0.287 pp; ½T_94 ≈ H03 0.5× (26.78 s) s = 0.425;
  2T_94 ≈ H03 2× (104.83 s) s = 0.301; F testi ½T hücresi p = 0.039 > 0.05/3 → havuz: **s\* = 0.338 → σ̂_d = 0.478 pp → n̂ = 37 ≤ 40 →
  K5 n = 40** (aşağı inilmez). Kural adayı hücresi (birleşim kartı 300–314) henüz yok → mühürde eklenip kural yeniden işletilir.
  **Mühürde işletildi `[R-2026-10-25c]`:** seçilen adayın (B) @G hücreleri (300–314, df 14) eklendi → yukarıdaki mühür değeri (6 hücre, anlamlı büyük hücre yok, s* 0.331 havuz, σ̂_d 0.468, n̂ 36, **n = 40**). n_uç denetimi (H03 0.5×/2× 200–214): err 0.3853 / 0.2748, sd 0.425 / 0.301 pp → sd(d_rel) 0.02193 → formül 69 → **formül 69 ≤ 69 → n_uç = 69 (aşağı çekilmez)**. `[R-2026-10-25]`
  **Güç doğrulaması (`scripts/guc_hesabi.py` → `sonuclar/guc/guc_n40.json`; Monte Carlo 20 000, istatistik.py'nin kendi fonksiyonları;
  α_H = 0.05/9 Holm'un en sıkı basamağı → alt sınır):** formül n(σ_d) = 25 (0.27) · 27 (0.40) · 33 (0.45) · **40 (0.50)** · 43 (0.52) ·
  48 (0.55) · 56 (0.60) · 71 (0.68). n = 40, σ_d = 0.50, gerçek fark 0.30 pp'de t-testinin gücü **0.796** (formülün hedefi %80 ✓).
  **Dikkat — birleşik "Doğrulandı" kuralının gücü daha düşüktür:** p_Holm < 0.05 VE ortalama ≥ δ koşulu, gerçek fark tam δ'da yaklaşık
  yazı-tura (0.50); %80 birleşik güç için gerçek fark **≥ 0.37 pp** gerekir (n = 25'te 0.41 pp); GA koşulu bağlayıcı değil (0/300). Kural
  DEĞİŞMEZ (δ gevşetilmez, §11); makalede "δ'yı aşan etkiyi doğrulama gücü" bu MDE ile raporlanır. H_P4 (A = ¼Δ₁ + ½Δ₂ + ¼Δ₃, sd ≈ 0.31 pp)
  birleşik MDE 0.34 pp. **H_P5 (göreli) güç sınırı:** d_s'nin sd'si planlamada ≈ 0.0228 (dört bağımsız kol-hücresi; err_B0 ½T ≈ 0.42,
  2T ≈ 0.26 varsayımı) → δ_rel = 0.00983 için formül n = 74; **n = 40'ta birleşik MDE_rel ≈ 0.0138** (T_94 ölçeğinde ≈ 0.42 pp eşdeğeri);
  gerçek fark δ_rel'de güç ≈ 0.40. H_P5 bu nedenle "büyük bütçe bağımlılığını saptar, δ_rel düzeyindekini kaçırabilir" diye beyan edilir;
  desteklenmemesi §11'deki "bütçeden bağımsız" yorumuna ancak GA üst sınırı < δ_rel ise götürür (aksi hâlde "belirsiz").
  **H_P5 G-uç seed sayısı n_uç (KULLANICI KARARI (B) 2026-10-19 ~22:10) `[R-2026-10-19b]`:** ölçülmüş tur 1 değerleriyle (err_B0 ½T 0.385 / 2T 0.275 —
  H03 0.5×/2×, n=15; hücre run-std'leri 0.425 / 0.301 pp; B2 hücre varyansı B0'ınkine eşit varsayımı) d_s'nin sd'si 0.0220 →
  `scripts/guc_hesabi.py --hp5-olcum 0.385 0.275 0.00425 0.00301` (→ `sonuclar/guc/guc_hp5_tur1.json`; MC 20 000): formül (t-gücü %80,
  α_H = 0.05/9, δ_rel = 0.00983) **n_uç = 69** — t-gücü n=69'da 0.800, n=66'da 0.778 (s\* havuzuyla 66 çıkar; hücreye özgü std'ler
  H_P5'in gerçek hücreleri olduğu için 69 seçildi), n=40'ta 0.467. Birleşik "Doğrulandı" gücü gerçek fark δ_rel'de n=69'da da ≈ 0.51
  (yapısal; §5 not), %80 birleşik MDE_rel ≈ 0.0121 (n=40'ta 0.0135). **Kapsam (§5 H_P5 tanımına göre):** YALNIZ H_P5'e giren kollar —
  **B0 ve B2, ½T_94 ve 2T_94 noktalarında** — 69 seed; T_94 noktası ve diğer bütün kollar (R dahil; R H_P5'e girmez) n = 40'ta kalır.
  **Seed bloğu:** CIFAR-100 final bloğunun devamı, **1000–1068** (ilk 40 = 1000–1039 bütün kollarla ORTAK; ek 1040–1068 yalnız B0/B2 @½T,
  2T) — diğer bloklarla çakışmaz (K4 100–399, ön-uçuş 900–901, hedef 2000+, B2 arama 3000+). **H_P4** (A, seed başına üç G noktası
  gerektirir) yalnız ortak 1000–1039 seed'lerinde hesaplanır; 1040–1068 yalnız H_P5'e (ve betimsel tablolara) girer. n_uç mühürde
  AŞAĞI çekilmez; mühürde kural adayı / B2 hücreleri ölçülebilirse ve formül > 69 verirse kullanıcıya bildirilir (§5 n kuralıyla aynı).
- **Seed blokları (çakışmaz) `[R-2026-10-19]`:** K3 B0 0–4 · ön-uçuş 900–901 (analize girmez) · K4 tarama 100–104 · **K4 doğrulama 200–214**
  (KULLANICI KARARI (1), SIRALAMA §3 koşullu kuralı σ_d > 0.4) · K4 ek/kural 300–399 (**birleşim kartı 300–314**) · B2 arama 3000+ ·
  **K5 CIFAR-100 final 1000–(1000+n−1)** (n = 40 → 1000–1039; **H_P5 kolları B0/B2 @½T, 2T: 1000–1068** `[R-2026-10-19b]`) · K5 hedef final
  2000–(2000+n−1) (2000–2039).

## 6. İkincil (betimsel / keşif) analizler — Holm dışı, "keşif" etiketli
- CIFAR-100 val taze-seed (1000+) karşılaştırmaları (R vs B2/B0) — test açılmadan önce.
- Bileşen bozulma tablosu D_c (katkı i) + optimum kayması log(θ̂*/θ^src) (kartlar H02–H09, H03b, H05b, H07b; H01 İPTAL `[R-2026-10-19b]`).
  **Göreli ölçek sütunu ZORUNLU `[R-2026-10-19]`** (CIFAR-100 hatası CIFAR-10'un 5.08 katı; ab94→ab95 göreli hata oranı C10 0.831 / C100 0.834 —
  hata-analizi §1b): her kart için Δ (pp) **ve** Δ/err̄_B0 (göreli; err̄_B0 = ebeveynin 200–214 ortalama hatası). Epoch bileşeninin
  ("epoch bozuldu mu") BİRİNCİL kararı H03b (göreli: r_2× vs r_C10 = 0.1068, δ_rel = 0.3/err̄_B0); H03'ün mutlak kararı "mutlak ölçek"
  sütununda. H03b ve H07b ek koşumsuz analiz kartlarıdır, K4 tur kotasına (≤3 kart/tur) SAYILMAZ (ŞEF KARARI 2026-10-19).
- **Kalibrasyon tabanı `[R-2026-10-19]`:** bütün airbench kolları CIFAR-100'de az-güvenli (ECE 0.21–0.30, T_opt 0.50–0.62; B1 0.06; hata-analizi
  §4). ECE değişimleri tabana göre yönlü okunur: az-güvenli tabanda ECE düşüşü bedel değildir; bayrak yalnız güven − doğruluk > 0'a geçiş
  ya da ECE artışı > 0.05. Doğru tahminlerde medyan logit boşluğu (LS optimumuna oran) raporlanır. Sıcaklık ölçekleme yalnız betimsel
  (val'de uydurulur; testte T uydurulmaz).
- `egitim_sure_sn` ortalama/medyan/min (yalnız oran), epoch, `ornek_gecis`, `flop_tahmini`, `param_sayisi`, `gpu_bellek_tepe_mb`.
- Kalibrasyon (`*_nll`, `*_ece`), süper-sınıf (CIFAR-100 20 kaba sınıf) alt-grup doğrulukları; yakın-kopya indisleri çıkarılmış test alt kümesinde duyarlılık analizi (ciFAIR görüntüleri kullanılmaz).
- B2-hedef (yapılırsa), `--egitim-kumesi tam` sonuçları, eşit-FLOP analizi, T_95/T_96 betimsel noktaları.
- Atama kontrolü: hedeflerde K-atanmış ve n_c-atanmış bileşenlerin öngörü/gerçek uyumu (yalnız betimsel; hedef val'i yine okunmaz,
  test sonrasında R'nin tek-bileşen ablasyonuyla değil, mühürdeki öngörüyle yorumlanır).

## 7. Ölçekleme disiplini (M8): duman / ön-uçuş / tam
- **Aşama 1 duman:** 1 seed, mekanik (NaN, şans üstü, bellek); analize girmez.
- **Aşama 2 ön-uçuş:** seed 900–901; `kuyruk/<ad>.beklenti.json`'a karşı otomatik kapı (aralık, tavan 0.793 → İNCELE; farklı seed farklı sonuç).
- **Aşama 3 tam `[R-2026-10-19]`:** K4 kartları 5 (tarama) + **15** (doğrulama, 200–214) seed; ebeveyn B0_ab94 20 koşum (100–104 ∪ 200–214,
  bütün kartlarca paylaşılır); birleşim kartı 15 taze seed (300–314); K5 final n (planlama 40; §5) seed/kol; ½T_94/2T_94'teki H_P5
  kolları (B0, B2) n_uç = 69 (§5) `[R-2026-10-19b]`. K4 durma kuralı tetiklense bile birleşim kartı koşulur (§9) `[R-2026-10-19b]`.
- Beklenti dosyaları koşumdan ÖNCE yazılır (M1); sonradan değiştirilmez.

## 8. Süre protokolü (prompt §5.3; köprü `scripts/rakip_kos.py`)
- CUDA event; zamanlanan bölge = rakibin kendi bölgeleri (whitening init + eğitim epoch'ları + final TTA); epoch-içi değerlendirme,
  veri yükleme, model kurulumu, derleme HARİÇ. Veri GPU'da önceden yüklü. Epoch-içi değerlendirme (zamanlanan bölge DIŞINDA) bütün
  kollarda koşulmaya devam eder; duvar-saati ek yükünü (~0.75 s/epoch) azaltmak için KAPATILMAZ (ŞEF KARARI 2026-10-19 — protokol K3'le
  aynı kalır) `[R-2026-10-19]`.
- Aynı süreçte, ölçümden önce rastgele etiketli ısınma koşusu (`--isinma`; derlemesiz betikte `--isinma-epoch 1`) ve ısınma
  yerelleri ölçülen koşumdan ÖNCE bırakılır (`--isinma-birak`, rakip `__main__` semantiği; şef kararı 2026-10-19, §3.1).
  Bu tarihten sonra üretilen bütün rakip_kos komutları (k3_kuyruk_uret birak=True kuyrukları, b2_tpe, b2_aktarim, kart iskeletleri,
  R final) bayrağı taşır; `meta.json:isinma_birak` ile denetlenir. **Varsayılan AÇIK (KULLANICI KARARI (2) + şef #2, 2026-10-19;
  tutarlılık denetlendi `[R-2026-10-19]`):** `rakip_kos.py` bayraksız da bırakır (`--isinma-birak` geriye uyum için etkisiz kabul edilir);
  eski köprü davranışı yalnız `--isinma-tut` ile (tarihsel K3 kayıtlarının yeniden üretimi; ikisi birlikte rc=2). Önceki K3 kayıtları (rep94, B0, KAL_*) tarihsel; B0_ab95 yeniden
  koşuldu (`B0_ab95v2`), diğer B0 kolları teşhiste anomalisizdi (düz epoch süreleri, ≥ 60 W).
- Her ölçüm öncesi `nvidia-smi --query-compute-apps` → başka süreç varsa `sure_gecerli=0`; kuyruk `--paralel 1`.
- Termal: P25 `termal_log.csv` penceresi (`scripts/termal_denetim.py`) → `DURAKLATILDI`/`PIL` ya da kapsama boşluğu ⇒ `sure_gecerli=0`;
  doğruluk geçerli, **süre için aynı seed/ayarla bir kez yeniden koşum**; süre analizinde yalnız `sure_gecerli=1`.
- **Derleme (DOLDURULDU; ŞEF KARARI 2026-10-19, fiilî K3 kararı 2026-10-18 19:19) `[R-2026-10-19]`:** derleme kararı bütün kollara
  AYNI DEĞİLDİR. `torch.compile` (`--derle`; derleme süresi zamanlanan bölge dışında) YALNIZ airbench94_muon, airbench96_faster ve B1
  (ResNet-18) kollarında; airbench94/95/96 legacy portlarında — **B0, B2, B2-aktarım, R, bütün K4 kartları, KAL/KAL2 kalibrasyonu** —
  derleme YOK. K5 birincil kolları (R, B0, B2, B2-akt) aynı (derlemesiz) koşulda → H_P1, H_P2, H_P4–H_P9 etkilenmez; B1@T derlemeli
  (B1 lehine, rakip lehine asimetri) → H_P3 muhafazakâr. Ölçülen etki: derlemesiz muon 50.53 s ≈ ab94'ün 0.96×'i (derlemeli 16.40 s);
  faster'da derleme süreyi ≈0.45× yapıyor (hata-analizi §2, §6a) → süre ekseninde kol sıralaması kısmen derleme yapıntısı → §4 ZORUNLU
  FLOP ekseni + Pareto üyeliği yalnız aynı derleme durumunda. Sapma §10 madde 12.
- Raporlama: yalnız aynı makinedeki oranlar (RTX 4050 Laptop, turbo kapalı, Dengeli); ortalama + medyan + min; donanımdan bağımsız
  epoch / örnek-geçiş / FLOP her satırda. A100 mutlak süreleriyle kıyas YOK.

## 9. Durma kuralları ve test kilidi
- **K4 durma:** ardışık 2 turda en iyi kural-adayı val_acc'ında (T_94, taze seed) Δ < 0.3 pp → mühür + K5; ya da tur ≤ 8; ya da
  K4+B2 GPU-saati **~31**'e ulaşırsa (konu.md; KULLANICI (A) 2026-10-19b, eski 30). Kart düzeyi: kartın öldürme kuralı (M9) — "biraz daha" yok.
  **Birleşim istisnası (ŞEF KARARI 2026-10-19b; konu.md'ye de yazıldı) `[R-2026-10-19b]`:** durma kuralı (ya da tur/bütçe tavanı) tetiklenirse kalan KART
  turları iptal edilir; R'yi kuran birleşim kartı (o ana kadar TUT alan bileşenlerle) YİNE koşulur — R'nin tanımı ve σ̂_d / n_uç hücreleri
  (§5) onu gerektirir — ardından mühür. Birleşimden önceki turlarda "kural-adayı val_acc Δ" = o turun TUT kartlarının en iyi doğrulama Δ̄'sı
  (B0'a göre, T_94). Tur 1 denetimi: en iyi +2.41 pp (H05_hl10) → sayaç 0/2 (`sonuclar/tahlil-tur1.md` §8).
- **İsteğe bağlı durma YOK:** final seed sayısı mühürde sabit; ara bakışla erken bitirme/uzatma yapılmaz.
- **Görülmemiş kadar iyi:** kısa bütçede (≤2·T_94, airbench94 mimarisi) CIFAR-100 val ≥ 0.793 → İNCELE (sızıntı/protokol);
  ≥ 0.816 → neredeyse kesin hata (beklenti.json tavanı; airbench96 Tablo 5 ve WRN-28-10 81.2–81.6). Global tavan 0.793 DEĞİŞMEZ
  (≤2·T_94'te K3'te gözlenen en yüksek nokta: KAL2 w1.5 e9.9 73.72 @101.6 s).
- **Kart eşiği taban denetimi `[R-2026-10-19]`:** her kartın "görülmemiş kadar iyi" (İNCELE) eşiği, ebeveynin K3'te ölçülmüş CIFAR-100
  değerinin %95 GA üst sınırının ÜSTÜNDE olmalıdır (H07'nin eşiği 1.6 pp < ebeveyn g = 1.78 idi → kart koşulmadan kapandı, H07b). Denetim
  kart onayından ve kuyruğa yazılmadan önce yapılır; eşik tabanın altındaysa kart yeni id ile düzeltilir (kart üstü değiştirilmez).
- **K4 tur kotası `[R-2026-10-19]`:** tur başına ≤3 KOŞUMLU kart; H03b ve H07b (ek koşumsuz analiz kartları) kotaya SAYILMAZ (ŞEF KARARI 2026-10-19).
- **Replikasyon kapısı KIRMIZI** → K4 açılmaz (R4).
- **Test kilidi:** `rakip_kos.py --bolum test` CIFAR-10 dışı veride `WS/sonuclar/TEST_KILIDI_ACIK` yoksa rc=3. Kilit yalnız mühür +
  B2 bitişi + bütün final konfigürasyonları donduktan sonra, tek oturumda açılır; bütün kollar (R, B0, B1, B2, B2-akt) aynı seed
  bloğuyla; `--egitim-kumesi split` (birincil). Sonuç ne olursa olsun yazılır; test sonrası arama yapılırsa beyan edilir (D1).
- Döngü boyunca hiçbir `metrics.json`'da `test_` anahtarı bulunmaz (şef Grep denetimi), CIFAR-10 replikasyonu hariç.

## 10. Beyan edilecek sapmalar (şimdiden bilinenler)
1. Donanım: RTX 4050 Laptop 6 GB, turbo kapalı; mutlak süre kıyası yok (KURULUM §5-#1).
2. torch 2.11 (yazar 2.1.2/2.4.x); derleme kararı (§8).
3. Her seed ayrı süreç + tohumlanmış RNG + her betikte ısınma (rakipte legacy'de ısınma yorum satırı).
4. CIFAR-100'de eğitim 45k (val ayrıldı); Tablo 5 50k ile.
5. Tablo 5'in airbench96'sı makale sürümü (40 ep); bizim legacy port 37 ep — B0_ab96 Tablo 5'in replikasyonu DEĞİLDİR.
6. airbench96_faster `whiten_bias_epochs` dondurması tetiklenmiyor (rakip davranışı korundu).
7. B1'e verilen hızlandırmalar (GPU veri, AMP, channels_last) ve bütçe-farkında çizelge.
8. Pareto ızgarasının 94→96 yerine {½,1,2}·T_94 olması (§4; şef kararına bağlı).
9. Köprü (port P6) ısınma yerellerini ölçülen koşum boyunca tutuyordu → WDDM taşması; düzeltme `--isinma-birak` bütün airbench
   kollarına (§3.1, §8). B0_ab95'in ilk ölçümü (228 s) bu yapıntıyla ≈ +%30 şişkindi → `B0_ab95v2` ile yeniden; kalibrasyon KAL2.
10. Bellek-uygunluk kısıtı: 6 GB kartta uygun olmayan (veri, genişlik, batch) hücreleri bütün kollar için ön-kayıtlı geri çekilmeyle
   değiştirilir (§3.1); rakip yazarlarının A100'ünde bu kısıt yoktur.
11. **Hedef-val maruziyeti (dürüstlük kaydı; `orkestrasyon_durumu.md` 2026-10-19 04:53):** K3 KAL-hedef kalibrasyon koşumları
   (Tiny-ImageNet32, kısa 3-epoch, dört genişlikte süre ölçümü) gizleme yokken `val_acc` yazdı ve şef 02:20'deki teşhis sırasında
   bu değerleri konsolda gördü (kuyruk BİTTİ bildirimi; ayrıca `sonuclar/beklenti-k3-kal-hedef-asama*.md` kapı raporlarında).
   Hiçbir karar bunlara dayanmadı: R'nin katsayıları yalnız CIFAR-100'den (§3.1), genişlik/batch uzayı ve kalibrasyon süre
   ölçümlerinden; değerler bu belgede tekrarlanmaz. Sonrası için önlem §1 "hedef-val gizliliği" (KAL2-hedef bütün satırları
   `--dogruluk-gizle`); ImageNet32-100 val doğruluğu hiç açılmadı.
12. **Derleme kararı bütün kollara aynı uygulanmadı `[R-2026-10-19]`** (§8): muon, faster ve B1 derlemeli; legacy ab94/95/96 portları
   (B0, B2, B2-akt, R, kartlar) ve KAL/KAL2 derlemesiz. K5 birincil kolları aynı (derlemesiz) koşulda → H_P1, H_P2, H_P4–H_P9 etkilenmez;
   B1@T derlemeli (rakip lehine asimetri) → H_P3 muhafazakâr. Süre-ekseni Pareto iddiaları yalnız aynı derleme durumunda; FLOP ekseni zorunlu (§4).
13. **Aynı-seed tekrarlar bit-aynı değil `[R-2026-10-19]`** (cudnn.benchmark; KAL2 e3'te tek koşum gürültüsü ≈0.46 pp, e9.9'da ≈0.13 pp;
   B0_ab95v2'de 4/5 seed bit-aynı, s1 −0.16 pp). Deterministik kip hız protokolüyle çeliştiği için açılmadı; bu gürültü seed varyansına dahildir.
14. **H07 kartı koşulmadan kapandı `[R-2026-10-19]`** ("görülmemiş" eşiği 1.6 pp ebeveyn tarafından aşılıyordu: K3 g = +1.78, GA [+1.15, +2.42])
   → H07b (ek koşumsuz analiz, eşik 3.56 pp, tta=1 seviyesi yok). **H06'nın ızgarası** KAL2 c12 ölçümüne (val, n=1, −4.79 pp) dayanarak
   {4, 8}'e daraltıldı — val tabanlı tasarım kararı; bu bilgi B2'ye N_dev ek-dahil kuralıyla dengelendi (§2.3).
15. **K4 doğrulama seed'leri 10 → 15 (200–214) `[R-2026-10-19]`** — SIRALAMA §3'te 2026-10-12'de önceden yazılmış koşullu kural
   (σ_d > 0.4 pp) K3.5'te tetiklendi (havuzlanmış σ_d 0.50); KULLANICI KARARI (1) 2026-10-19. Birleşim kartı 10 → 15 taze seed (300–314).
16. **K5 seed sayısı ve bütçe tavanı `[R-2026-10-19]`:** K5 kol başına n = 40 (σ_d planlama 0.50; ilk istemin "≥25" tabanı aşıldı, güç kuralı
   gereği); toplam bütçe tavanı 60 → ~75 GPU-sa; B2-hedef Tiny (≤8) bu tavanın içinde (KULLANICI KARARI (3) 2026-10-19; `konu.md`).
17. **H_P5 birincil metriği göreli hata `[R-2026-10-19]`** (KULLANICI KARARI (4) 2026-10-19; mühürden ÖNCE): pp farkı ½T_94'teki büyük
   hata ölçeği yüzünden yalnız ölçekten pozitif çıkabilirdi (KAL2 w1: e3 %48.7, e9.9 %30.6 hata). pp hâli ikincil rapordur; Holm ailesi,
   α ve test sayısı değişmez.
18. **KAL2 CIFAR-100 val bilgisi N_dev'e eklendi `[R-2026-10-19]`** (ŞEF KARARI; +47 koşum, +0.964 GPU-sa, G'ye 30/13/4) — kalibrasyon
   amaçlı koşumların doğrulukları K3.5'te okunup kart tasarımında kullanıldığı için B2 lehine (§2.3 ek-dahil kuralı).
19. **H05 ızgarası sonuç görüldükten sonra genişletildi (H05b) `[R-2026-10-19b]`:** H05'in ön-kayıtlı tarama ızgarasının ({0.25…10}) optimumu kenarda
   (m=10, monoton) çıktı; ızgara tur 1 SONUCU GÖRÜLDÜKTEN SONRA H05b kartıyla {20, 40, 80}'e genişletildi. Sınırlama: karar kuralı koşumdan
   önce sabitlendi, cimrilik yönü m=10'da (a=1); koşumlar N_dev'e girer; B2'nin head_lr_mult üst sınırı H05b'den ÖNCE yazılmış formülle
   (u = max(10, 2·m*, m_max_test)) genişletilir (§2.3).
20. **H05 kartının "görülmemiş" tavanı ön-uçuşta gerçek etkiyle aşıldı `[R-2026-10-19b]`** (+2.53 pp, n=2 > kaynaksız +2.0); denetim (veri/bütçe/varyant/
   metrik + GPU m=1 kontrolü, ebeveynle birebir) temiz; kuyruk H05 tavanı durdurucu olmayan kipte yeniden başlatıldı (`k4-tur1-v2`;
   `sonuclar/beklenti-ihlali.md`). Durdurulan ilk deneme (9 koşum) + kontrol koşumu bütçeye DAHİL (§4), analiz dışı.
21. **Global lr sürücüsü tur 1 sonuçları bilinirken atandı `[R-2026-10-19b]`** (K; H08 verisi yok, H08 koşulmadan; gerekçe K3.5 tanısına ve önceden
   yazılmış H05/H09 atamalarına dayanır — §3.2, §12-I).
22. **H01 (normalizasyon kontrol kartı) iptal edildi `[R-2026-10-19b]`** (KULLANICI (A); bütçe — H05b'ye yer). Normalizasyon R'de reçete değerinde
   (`kaynak`); D_c tablosunda H01 satırı "koşulmadı" olarak yazılır; B2 uzayı değişmez.
23. **H_P5 kolları için ayrı seed sayısı (n_uç = 69, ½T/2T'de B0 ve B2) `[R-2026-10-19b]`** (KULLANICI (B); mühürden önce, K5 başlamadan; §5). Genel bütçe
   tavanı ~80 GPU-sa, K4 + B2 ~31.
24. **K4 sapmaları (tur 2–4 öncesi) `[R-2026-10-25]`** (kaynak `hipotezler/TUR4-PLAN.md` §3 m.6, `orkestrasyon_durumu.md` 10-19 22:31 → 10-25 03:05):
   a. **H05b m = 80 ön-uçuşta ıraksadı** (s900/s901 rc=95, adım 129'da val 0.011; dumanda s900 0.4268 idi) → kart kuralıyla seviye TAMAMEN düştü
      (seed seçimi yok); tarama m20 −0.41, m40 −3.36 (vs m=10, n=5) → H05b ÖLDÜR, m\* = 10 (a = 1), m_max_test = m_kararlı = 40 (B2 u = 40, §2.3).
      Seçici `h05b-sec` `--dus` bayrağı olmadan "EKSİK" dedi; şef kart kuralıyla ÖLDÜR verdi; tur 3 üreticisine `--dus` eklendi (aynı sonuç).
      **Usul düzeltmesi (resmî tahlil tur 2–3, 2026-10-25):** m80, ön-uçuşta GENEL beklenti kapısıyla (val < 0.05 @ adım ≥ 129) kesildi; kartın duman
      ıraksama ölçütü (NaN ya da val < 0.02) tetiklenmedi (duman 0.427, NaN yok) → "ıraksadı" yerine "ilk 3 epoch şans düzeyinde kaldı; seviye usul
      kararıyla düştü". Karar etkisi yok (max D̄ m20'de −0.41; m80 duman tam koşusu m=10'a göre −29.4 pp).
   b. **Sürüklenme bandı ±0.006 → ±0.015** (TUR2-PLAN §2 a2'; tur 1 karşı kollarına göre s900 tekrarı): k4-tur2-v2 başlamadan, koşum ÖNCESİ şef
      revizyonu; sonraki bütün turlarda üretici varsayılanı.
   c. **H04 sabit 9.9 epoch** (Φ_T doldurucu YOK; süre değişir) ve karar ölçütü **"sınır fazlası"** (H03 epoch eğrisine log-süre enterpolasyonu;
      tur 3 öncesi şef kararı). H04 süre değiştirdiği için durma sayacına (§9) sayılmadı.
   d. **H06 taramada ÖLDÜR** (kart kuralı max Δ̄ ≤ 0; doğrulama koşulmadı) → cutout 0, R'de n_c terimi yok.
   e. **H02 ÖLDÜR, H08 TUT, H09 Ψ koşulu sağlandı** — kararlar tur 2 doğrulamasının şef ham hesabıyla (n=15) verildi; resmî tahlil (tur 2+3)
      kesinleştirir; tahlil şef hamından farklı karar verirse H11'den ÖNCE §10'a yazılır. **H09 marj beyanı:** Δ_A = +0.40, p = 0.0027 ama
      GA alt ucu 0.16 < 0.3. **Izgara kenarı beyanı:** H08'in en iyi seviyesi (lr×2) ve H04'ün w\* = 2'si ızgara kenarındadır; ızgaralar genişletilmedi.
   f. **H10 emekli (ŞEF Ş7):** SIRALAMA §5'te ε × bütçe tetikleyicisine ayrılmıştı; tetiklenmedi (H02 ÖLDÜR; H03 2× logit boşluğu 5.28 < 5.69);
      id yeniden kullanılmaz; birleşim kartı **H11**.
   g. **H11 tasarım kararları Ş1–Ş6 (ŞEF; KULLANICI ÖN-ONAYI 2026-10-19 "önerilen kabul"; uygulama 2026-10-25 03:05):** **Ş1** ekstrapolasyon
      koruma metni (§3.2 head-lr; "m ≤ m_kararlı") **lr bileşeni TUT aldıktan sonra** etkin çarpan m·lr/11.5 ≤ 40 olarak netleştirildi — yalnız
      kararlılık bilgisi (mutlak head lr 460 kararlı / 920 çöktü), doğruluk değil; etkisi yalnız Tiny B/A: m 20 → 16.23. **Ş2** K5'te B0 @ ½T/2T
      epoch'u = Φ_T doldurucu (§2.1). **Ş3** K_b = 31.6 (sonuç-etkisiz). **Ş4** Tiny w 2.46 → 2 (ızgara üstü; yalnız A). **Ş5** 300–314'te B0 kolu
      yok (§3.2). **Ş6** A @ ½T min_adim muafiyeti (§3.2).
   h. **H11 yazılırken bütün bileşen sonuçları biliniyordu (M1):** birleşim adayları ve beklentileri ölçülmüş tek-bileşen değerlerinden türetildi;
      hiçbir birleşim koşumu yapılmamıştı; seçim kuralı (H11 §3) koşumdan önce sabit. R'nin biçimi tek-bileşen kartlarının ön-kayıtlı kurallarından
      MEKANİK çıkar (a_c iki noktadan), ama hangi bileşenlerin aday kümesine gireceği bu bilgiyle yazıldı.
   i. **Uygulama ayrıntıları (r_hyp_uret.py, mühürden önce sabit):** clip_ızgara ara değer kuralı = log-en-yakın ızgara noktası (ön-kayıtlı üç
      veride ara değer oluşmaz); CIFAR-10 (yalnız K=10 sınır koşulu testi) için bellek-uygunluk vekili CIFAR-100 hücreleri (aynı tensör şekli ve N);
      R'nin hyp JSON'u H05 varyantıyla (`varyantlar/H05_headlr/airbench94_headlr.py`) koşulur, cutout anahtarı yoktur (= 0).
   j. **Oturum kesintisi (dürüstlük kaydı):** 2026-10-20 03:17 → 2026-10-25 03:05 arası oturum/kullanım sınırı; P25 termal bekçisi 10-20 10:48'den
      itibaren ölüydü, 10-25 03:02'de yeniden başlatıldı. Bu aralıkta HİÇBİR koşum yoktu (k4-tur3 10-20 03:17'de bitmişti) → hiçbir koşumun
      `sure_gecerli`'si etkilenmedi.
   **Tur 4 (H11) — mühür hazırlığı 2026-10-25 `[R-2026-10-25c]`** (kaynak `sonuclar/tahlil-tur4.md` §3–§9, `hipotezler/H11.md` Sonuç, `muhur_degerleri.json:tur4`):
   k. **C @T ebeveyni `H05_hl10`'dan −0.32 pp** (C 71.62 vs tur 1 H05_hl10 71.94; EŞLEŞMEMİŞ, Welch [−0.52, −0.13], p 0.002). Olası nedenler ayrıştırılamıyor: ortak Φ_T doldurucu C @T'ye 423 adım verdi (E 9.834; H05_hl10 426 adım, 9.9 ep — şef kararı (1) 10-25 03:22), seed bloğu farkı (300–314 vs 100–214), küçük determinizm kayması (m). Seçimi etkilemez (seçim tamamen 300–314 içinde seed-eşli). Sonuç: **B0'a göre vekil (eşleşmemiş) farklar ≈ 0.3 pp blok/protokol belirsizliği taşır** (C − B0 @T +2.07, ön-kayıtlı aralık [+2.2, +2.6]'nın altında); makaledeki "vs B0" sayıları K5'te B0 taze ve eşli koşulana dek betimseldir.
   l. **A @ ½T kararsız rejimde:** 51.48 ± **4.85** pp (43.14–59.84; aynı G'de C 65.88, B 67.54), train acc %51, E 1.93 (< whiten_bias_epochs 3), 169 adım (Ş6 min_adim muafiyeti; Φ_T doldurucu reddetmedi, süre 26.01 s [25.99–26.26] bant içinde; dumanda epoch-1 alt_sinir kesmesi olmadı). Ön-kayıtlı ıraksama ölçütü (NaN ya da val < 0.02; en düşük 0.4314) tetiklenmedi → A **S0'da düşmedi, S3'te elendi**. A @T sd 1.16 pp (B'nin 3.2 katı). Makalede genişlik K-atamasının kısa bütçedeki etkisi "yıkıcı ve kararsız" diye seed dağılımıyla raporlanır.
   m. **Düzeltme — "sürüklenme kolu bit-aynı"** (`orkestrasyon_durumu.md` 10-25 03:22) H05 için tam doğru değil: `H05_hl10_surukleme` s900 0.7206, tur 1–2'de üç kez 0.7210 (−0.04 pp; ±0.015 bandı içinde). B0_ab94 sürüklenmesi 0.6920 bit-aynı. B @T s900 duman ile ön-uçuş arasında +0.24 pp → b512/head-lr varyantı bit-deterministik değil. Eşleştirilmiş tasarım (aynı kuyruk, serpiştirilmiş) etkilenmez.
   n. **B − C 2T'de sınırda:** +0.34 pp [+0.04, +0.64], p 0.030, **Holm-9 0.060** (reddedilmez), 10/15 seed pozitif; kazanç bütçeyle küçülür (½T +1.65 → T +0.62 → 2T +0.34). **Birleşim toplamsal değil:** B − C @T +0.62, H09 ve H08 marjinallerinin toplamı 0.94–1.21 pp (≈ yarısı); yıkıcı etkileşim yok (B her G'de C'nin üstünde). Seçim (B − C @T, Â +0.81) Holm altında değişmez; makalede B'nin 2T avantajı "küçük, sınırda".
   o. **Mekanik döküm ve seçim:** Tur 4 (H11) koşum dökümü: bütün hücreler 15/15 rc=0, sure_gecerli=1, süre G ±%5 içinde, ıraksama yok; ıraksamayla düşen aday: yok; seçilen aday R = B; tur 4 GPU-sa 3.83 (yalnız H11 varyantlı koşumların duvarı). (k4-tur4 141 satır = ön-uçuş/sürüklenme 6 + tam 135, 3.88 GPU-sa; duman 4, 0.10; toplam ≈ 3.97 GPU-sa.) S0: hiçbir aday düşmedi; S2: B − C @T +0.621 pp [0.433, 0.810], p 5.5e-6, Â +0.809 → cari = B; S3: A − B @T −3.53, Â −5.75 → A geçmedi → **R = B** (kart hipotezi TUT; genişlik hipotezi ÖLDÜR). **Tahlilci ↔ şef hamı:** fark yok — şef tur 4'te yalnız betimsel ham ortalama yazdı, karar vermedi (`orkestrasyon_durumu.md` 10-25 07:30); seçim yalnız resmî tahlille. Tur 2–3 resmî tahlili de şef ham kararlarını değiştirmedi (H04 TUT kesin w\* = 2; H05b için usul notu madde a). K5 ablasyonları: R − head lr, R − batch, R − lr (R − genişlik yok).
25. **K5 uygulama kararları (ŞEF KARARI 2026-10-25b; mühürden ÖNCE, hiçbir test ya da hedef doğruluğu görülmeden; kaynak `scripts/k5_kuyruk_uret.py` açık noktaları + rakip-kurucu K5 hazırlığı) `[R-2026-10-25b]`:**
   a. **Φ_T n_deger = TEST:** K5'te bütçe doldurucu t_sabit'i DEĞERLENDİRME kümesinin (test) boyutuyla alır — CIFAR-100 **10 000** (geliştirmede val 5 000), Tiny 10 000, IN32 5 000 (hedeflerde val ile test aynı boyda → değişmez). Gerekçe: zamanlanan bölge (final TTA dahil) her kol için G'ye TAM eşit kalsın. R, B2 (donmuş, epoch yeniden hesaplanır), B2-aktarım, B0 @½T/2T ve ablasyonlar AYNI kuralla simetrik yeniden hesaplanır (`k5_kuyruk_uret --n-deger test` varsayılan; `b2_aktarim.py --bolum test` varsayılanı test boyu); B0 @T_94 tanım gereği 9.9 epoch (test TTA'sıyla ≈ 53.7 s, T_94 ±%5 içinde); B1 köprüsü t_eval'i koşum içinde test kümesinde ölçer. Mühürdeki R JSON'ları T-parametriktir (Ψ + E(T) formülü; t_sabit örneği val boyuyla) — K5 epoch'ları aynı formülün n_deger = test ile değerlendirilmesidir (CIFAR-100'de t_sabit ≈ +0.9 s → epoch ≈ −%1.7 @T_94). Hiçbir kola avantaj vermez (ortak fonksiyon).
   b. **Final koşumlarda `nan_kes` KAPALI** (`--kural {"nan_kes": false, "sabit_sn": 600}`): ıraksayan ya da şans düzeyinde kalan final koşum öldürülmez ve analizden ATILMAZ (düşük doğrulukla girer) → örtük seed seçimi yok; yalnız takılma (600 s ilerleme yok) kesilir ve aynı seed'le yeniden koşulur (sonuç ne olursa olsun yazılır).
   c. **Hedeflerde `--konsol-maske`:** Tiny ve IN32 K5 kollarının hepsi (R, B0, B2-aktarım, B2-hedef final) maskeli koşar; hedef test doğruluğu yalnız `metrics.json`'da, stdout/progress/kosum özeti maskeli; hedef doğrulukları bütün hedef kolları bitince birlikte açılır (§1). Kapılar hedefte yalnız süre/termal okur.
   d. **Betimsel T_95/T_96 = 5 seed** (§4). Bütçe aşımında kesme sırası: (1) betimsel T_95/T_96, (2) B2-hedef Tiny final seed sayısı (ikincil) — ön-kayıtlı kollar (R, B0, B2, B2-aktarım, B1@T, ablasyonlar, n = 40 / n_uç = 69) ASLA kesilmez.
   e. **Kod düzeltmeleri (protokol değişikliği DEĞİL; kayıt için):** `b2_aktarim.py` `--bolum test` komutuna `--egitim-kumesi split` (rakip_kos test koşumunda zorunlu kılıyor, yoksa rc=2; birincil = split, §1) ve hedefte `--konsol-maske` eklendi; `b2_tpe.py` sürdürme hatası düzeltildi (varsayılan-dışı uzayda — u = 40 — DB'deki JSON ayarlarla tuple/liste farkı yüzünden HER sürdürme rc=2 veriyordu; karşılaştırma JSON gidiş-dönüşüyle yapılıyor, arama davranışı değişmez). Yedekler `*.k5hazirlik_oncesi.bak`; testler `test_b2_istat.py` 64/64, `test_muhur.py` (E, G sınıfları).
   f. **B2-hedef Tiny zamanlaması (Ş-K5-1, seçenek b; ŞEF KARARI 2026-10-25b, KULLANICI ÖN-ONAYI 2026-10-19):** §4 T_94^hedef'i B0'ın hedefteki ilk 5 FİNAL seed'inin (test koşumu) medyanı olarak tanımlar → bu ölçüm kilitten SONRA yapılır ve B2-hedef Tiny'nin bütçesi buna bağlıdır. Bu nedenle B2-hedef (İKİNCİL, hipotezsiz) araması kilit açıldıktan sonra, otomatik TPE ile, maskeli Tiny val üzerinde koşar ve hiçbir Tiny test doğruluğu açılmadan donar (o ana kadar yalnız maskeli B0 2000–2004 süre koşumları vardır; kapılar yalnız süre/termal okur). Bu, §9 "bütün final konfigürasyonları donduktan sonra" maddesinin yalnız B2-hedef için istisnasıdır; §4'ün T_94^hedef tanımı değişmez (seçenek a — val ölçümü — önerilmedi).
26. **MÜHÜR SONRASI SAPMALAR (K5; şef, kullanıcı uykuda — "önerileni uygula" yetkisiyle; hiçbir test/hedef doğruluğu görülmeden) `[S-2026-10-26]`:**
   a. **B2 dondurma kalibrasyon-sha köprüsü (araç; protokol değişikliği DEĞİL):** `muhur.py b2-dondur` kalibrasyon dosyasının DOSYA-BAYT sha256'sını (8671756e…), `b2_tpe` ise sıralı-JSON İÇERİK sha256'sını (94bb30ed…) kaydediyor → aynı, değişmemiş dosya için yanlış alarm (rc=2). Mühürlü `muhur.py` değiştirilmedi; mühür dışı `scripts/b2_dondur_kanonik.py` iki özeti de doğrulayıp mühürlü fonksiyonu aynen çağırdı (kayıt `sonuclar/muhur/B2_DONMUS_c100.kopru.json`).
   b. **K5 kuyruk sırası:** B2-hedef Tiny araması (4.3) rc=4 ile durunca GPU boş kalmasın diye 4.4 `k5-cifar100` öne alındı. §10-25f'nin koşulu ("B2-hedef Tiny, hiçbir Tiny test doğruluğu açılmadan donar") korunur: B2-hedef Tiny, `k5-tiny`den (4.5) ÖNCE biter ve donar.
   c. **B2-hedef Tiny bellek-uygunsuz deneme (RUNBOOK rc=4 (ii) yerine §3.1-Φ (c)):** deneme k=8 (w2, B1024, E 3.72, translate 3, cutout 8) iki kez bütçe dışı (121.3 / 120.7 s vs T 107.06 s; termal NORMAL, sure_gecerli=1). Ayrılan bellek tepesi 5792 / 6141 MB = **0.943·kart ≥ 0.92** (§3.1-Φ (c) eşiği), koşum sonu boş bellek 0 MB → WDDM paylaşılan belleğe taşma. Hücre (Tiny, w2, B1024) KAL2'de uygundu (0.90); aşımı bu denemenin artırma ayarı yapıyor. RUNBOOK'un rc=4 (ii) yeniden kalibrasyonu hücrenin t_adim'ini şişirip belleği taşmayan w2/B1024 denemelerini −%5 bandı altına iteceği için UYGULANMADI. Yerine mühür dışı `scripts/b2_tpe_bellek_kopru.py` (mühürlü `b2_tpe.py` değişmedi; test 4/4): **bütçe dışı VE bütün değerlendirme koşumlarında ayrılan/kart ≥ 0.92** olan arama denemesi sürücünün kendi bellek-yetersiz yolu gibi PRUNED ("bellek_uygunsuz") sayılır, arama sürer; eşik altı bütçe dışı denemeler AYNEN rc=4. Kural yalnız B2-hedef Tiny aramasının bu noktasından itibaren uygulanır (CIFAR-100 B2 aramalarında bütçe dışı deneme olmadı). Bu kol İKİNCİL ve hipotezsizdir; birincil H_P1–H_P9'u etkilemez.
   d. **B2-hedef Tiny dondurma — azaltılmış-tavan köprüsü (araç; protokol değişikliği DEĞİL) `[S-2026-10-26d]`:** Tiny araması ön-kayıtlı `--gpu-sa-tavan 8` ([R-2026-10-19]) ile tavanda durdu: 62 deneme (124 arama + 50 doğrulama değerlendirmesi; köprü-PRUNED 3: Optuna deneme no 10, 15, 57 = k 8, 13, 55; hepsi ayrılan ≥ 0.92·kart), `butce.azaltilmis` = True, gerekçe `gpu_sa_tavan`, ≈ 7.96 GPU-sa. Mühürlü `muhur.b2_dondur` her çalışmada `deneme_tamam ≥ deneme_hedef` (224) istediği için ön-kayıtlı bu sonucu rc=2 ile reddetti. `scripts/b2_dondur_kanonik.py --kume tiny` (26a köprüsünün dar genişletmesi) YALNIZ azaltilmis ∧ gerekçe=gpu_sa_tavan ∧ tavan=8.0 ∧ doğrulama=50 tutarken deneme_hedef'i BELLEKTE deneme_tamam'a eşitler; diğer bütün mühürlü denetimler (uzay özeti, n_b2 payı, T, veri, maske, doğrulama sayısı) aynen koştu. Donmuş konfig 5d90b5153ea6; `B2_DONMUS_tiny.json` sha 5131c602…, `tiny_T94/dondurulmus.json` sha 02d2d239…; köprü kaydı `B2_DONMUS_tiny.kopru.json`. Dondurma 2026-10-26 21:55'te, hiçbir birincil Tiny test kolu koşmadan (k5-tiny 21:56'da başladı) — §10-25f koşulu korunur. Hedef doğruluğu görülmedi (konsol maskeli).

## 11. Negatif sonuç yorum kuralı (prompt §5.4) — ÖNCEDEN yazılır, sonuçtan sonra çerçeve değiştirilmez

| Sonuç deseni | Önceden kayıtlı yorum |
|---|---|
| H_P2 desteklenmez (R ≈ B0) ve B2 ≈ B0 | Kısa bütçede de reçete CIFAR-100'e aktarılıyor; konu kartının "doğrudan çalışmaz" ön-kabulü kısa bütçede de yanlış. Katkı: bileşen bazında "bozulma yok" kanıtı + protokol (val/test) bulgusu. |
| H_P2 desteklenir, H_P1 desteklenmez (R ≤ B2) | İlkeli kural aynı bütçeli kör aramayı geçemiyor; katkı (i) bileşen analizi ve kuralın hedefte sıfır-değerlendirme maliyeti (H_P8/H_P9) üzerinden yazılır. "R B2'yi geçti" İDDİA EDİLMEZ. |
| H_P1 desteklenir, H_P6/H_P7 desteklenmez | Kural CIFAR-100'e aşırı uyuyor; hangi atamanın (K mı n_c mi) çöktüğü mühürdeki öngörülerle betimsel olarak tartışılır; genelleme iddiası YOK. |
| H_P6 desteklenir, H_P7 desteklenmez (ya da tersi) | Kuralın K terimi (ya da n_c terimi) genelleşiyor, diğeri genelleşmiyor — sınırlı genelleme iddiası, eksen adıyla. |
| H_P8/H_P9 desteklenir, H_P1 desteklenmez | "Kural, CIFAR-100'de B2'ye denk; ama hedefe aktarımda B2-aktarımdan iyi" — genelleme avantajı iddiası, yalnız bu biçimde. |
| H_P5 desteklenmez `[R-2026-10-19]` | GA üst sınırı < δ_rel ise: aktarım kaybı (göreli ölçekte) bütçeden bağımsız (G aralığında); araştırma sorusunun bütçe kısmına negatif yanıt. GA δ_rel'i kapsıyorsa: "belirsiz" (n = 40'ta H_P5 gücü sınırlı, §5) — bağımsızlık İDDİA EDİLMEZ. |
| H_P5 göreli desteksiz, pp hâli (ikincil) d̄_pp ≥ 0.3 ve GA > 0 `[R-2026-10-19]` | Bütçe bağımlılığı mutlak ölçekte görünüyor ama göreli ölçekte değil → "kısa bütçedeki büyük aktarım kaybı hata ölçeğinden" (A12 protokol bulgusu). "Aktarım kaybı bütçeyle azalır" İDDİA EDİLMEZ. |
| H03 (mutlak) TUT, H03b (göreli) ÖLDÜR (K4, keşif) `[R-2026-10-19]` | Epoch bileşeni göreli ölçekte aktarılıyor; mutlak fark hata ölçeğinden (A12 protokol bulgusu). "Epoch CIFAR-100'de bozuldu" İDDİA EDİLMEZ. |
| Herhangi bir kolda İNCELE eşiği | Sonuç raporlanmadan önce teşhis; teşhis sonucu ne olursa olsun yazılır. |

Yasaklar: seed seçmek, test kümesinde ayar, B2 bütçesini kısmak, Holm ailesini sonuçtan sonra değiştirmek, δ'yı gevşetmek.

## 12. Kullanıcı / şef onayı gerektiren açık noktalar
- **A. [ÇÖZÜLDÜ — KARAR 4 (2026-10-12), kullanıcı prompt §4 otonom yetkisiyle: (a) EKLENDİ (data/splits/cifar10_n450); (b) EKLENMEDİ]** Tanımlanabilirlik için ek kalibrasyon noktaları (yalnız seçim tarafında,
  hedeflere dokunmaz): (a) CIFAR-10'dan sınıf başına 450 örnekli alt küme (K=10, n_c=450) + CIFAR-10 train'den seed'li val; (b) CIFAR-100'den
  seed'li 10 sınıflık alt küme (K=10, n_c=450). Bu noktalar K ve n_c'yi ayırır, §3.2'deki önceden atamayı gereksiz kılar; maliyet: her
  TUT bileşeni için ek bir tarama (~25–40 koşum). Onay yoksa §3.2 mekanizma ataması birincil kalır.
- **B. [ÇÖZÜLDÜ — KARAR 4 (2026-10-12): CIFAR-10 val 5k kalibrasyon koşumlarında kullanılır; replikasyon resmî protokolde]** CIFAR-10 val bölmesi (45k/5k) ile kaynak optimumu doğrulama: reçete değerlerinin CIFAR-10
  optimumu olduğu varsayımı (yazar test kümesinde ayarlamış olabilir, literatur-cipa §6-1) ancak bununla sınanır.
- **C. [ÇÖZÜLDÜ — KARAR 1/2/3]** Pareto ızgarası (§4), Holm ailesi (§5), B2-hedef kolu (§2.3).
- **D. [ÇÖZÜLDÜ — şef 2026-10-14]** ciFAIR-100 görüntüleri kullanılmaz; yalnız kopya indisleriyle duyarlılık analizi (§1).
- **E. [ÇÖZÜLDÜ — KARAR 5, K3-PLAN düzeltildi]** `rakip/K3-PLAN.md` §2'deki `--norm egitim` ifadesi 21:25 kararına göre `--norm kaynak` olarak düzeltilmeli.

- **F. [ÇÖZÜLDÜ — KULLANICI KARARLARI 2026-10-19 12:03]** (1) K4 doğrulama 15 seed (200–214) + tur 1 içeriği (H03 + H03b + H07b, H09, H05);
  (2) K3 protokol değişiklikleri (`--isinma-birak` varsayılan, bellek-uygunluk kuralı + geri çekilme, hedef-val gizliliği + Tiny maruziyet
  sapması — §1, §3.1, §8, §10 madde 9–11); (3) tavan ~75 GPU-sa, K5 n = 40, B2-hedef Tiny tavan içinde (§4, §5); (4) H_P5 göreli (§5).
- **G. [ÇÖZÜLDÜ — ŞEF KARARLARI 2026-10-19 08:21]** KAL2 → N_dev ek-dahil (§2.3); derleme metni + sapma + zorunlu FLOP ekseni (§4, §8, §10);
  H03b/H07b tur kotası dışı (§6, §9); epoch-içi değerlendirme kapatılmaz (§4, §8).
- **H. [ÇÖZÜLDÜ — ŞEF KARARI 2026-10-19b, KULLANICI (C) `[R-2026-10-19b]`]** IN32-100 b512 geri çekilmesi: mevcut ön-kayıtlı kural AYNEN (aynı B'de alt
  genişlik → w0.75×b512); mühürde IN32 etkin hücresi açıkça yazılır.
- **I. [ÇÖZÜLDÜ — ŞEF KARARI 2026-10-19b `[R-2026-10-19b]`]** Global lr sürücüsü = **K** (§3.2), H08 kuyruğu başlamadan, H08 verisi görülmeden.
  (Eski metin:) Global lr sürücü ataması (§3.2: n_c önerilir; atama zayıf). Sonuçtan önce
  sabitlenmezse atama H08 sonucunu görerek yapılmış olur → §10'da beyan gerekir.

## 13. Mühür
**Mühür kaydı `[R-2026-10-25c]`:** Mühür: `muhur.py muhurle` → `sonuclar/muhur/MUHUR.json` + `MUHUR.txt` (bu dosyanın son hâlinin sha256'sı dosyanın içine yazılamaz → MUHUR.txt'de), tarih-saat = MUHUR.json:zaman; N_dev, G payları, R JSON sha'ları, σ̂_d/s*/n̂/n, n_uç yukarıdaki satırlarda. Mühürden sonraki her değişiklik §10'a sapma satırı. Özet: R = B; N_dev = 497 (geliştirme GPU-sa 13.57); G payları 90 / 283 / 124; R JSON sha256 önekleri 75bfc770 / c161f35d / 41bd6faf; B2 uzay özeti 8c23ee5be6b5afec; σ̂_d 0.468 pp, s* 0.331 pp, n̂ 36, **n = 40**, **n_uç = 69**. `muhurle` N_dev'i mühür anında (`--bitis` = mühür anı) yeniden sayar; farklıysa rc=2 → `hazirla` yeniden. Mühür satırı `orkestrasyon_durumu.md`'ye ve `gunluk/deney-gunlugu.md`'ye yazılır; mühür sonrası değişiklik = §10'a sapma satırı.

**Açık mühür alanları listesi (2026-10-25) `[R-2026-10-25]` — hepsi mühür-öncesi açık alandı; revizyon 2026-10-25c'de DOLDURULDU `[R-2026-10-25c]`:** (1) §3.2, (2) §3.2, (3) §2.3, (4) §2.3 tablo, (5) §3.1, (6) §5, (7) §10-24 k–o, (8) MUHUR.txt / MUHUR.json. Liste (tarihsel):
(1) seçilen aday R = A / B / C (H11 §3 S0–S3) ve §3.2 son formül + a_c; (2) R JSON'ları `r_hyp_uret.py hepsi --aday <R> --cikti-dir sonuclar/r_hyp`
→ R_cifar100 / R_tiny / R_in32_params.json + sha256; (3) N_dev + geliştirme GPU-sa (`n_dev_say.py`), G payları (`b2_tpe.py pareto-pay`);
(4) B2 uzay özeti (kuru 8c23ee5be6b5afec) + B2-hedef `--hedef-genislet/--kapsama R_tiny_params.json` rc=0 (kuru: C/B/A üçü rc=0);
(5) kalibrasyon + uygunluk sha256 son doğrulaması (ara 2026-10-25: değişmedi); (6) σ̂_d / s\* / F testi / n̂ / kesin n ve n_uç denetimi (§5);
(7) §10-24 tur 4 sapmaları; (8) bu dosyanın son sha256'sı, tarih-saat. **Sıra:** TUR4-PLAN §3 "Mühür adımları" 1–6.

## 14. K3.5 önerilerinin işlenişi (`ON-KAYIT-ONERILERI-K35.md`; 2026-10-19) `[R-2026-10-19]`

| # | Öneri | Karar | Nerede | Gerekçe |
|---|---|---|---|---|
| 1 | σ_d planlama 0.50, n = 40; mühürde K4'ten yeniden ölçüm | **KABUL (değiştirilerek)** — KULLANICI (3) | §5 | Yeniden ölçüm "K5 kol çiftlerinin içinde en büyük std" yerine *havuzlanmış hücre std'si, anlamlı heterojenlikte en kötü hücre* olarak yazıldı: ~15 kart seviyesinin (df 14) maksimumu yukarı yanlıdır (gerçek σ_d 0.50 iken simülasyonda beklenen maks 0.66, %10–90 aralığı 0.59–0.74 → n ≈ 68; 6 hücrenin maksimumu bile 0.61), bu da kuralı mekanik olarak hep bütçe dışına iterdi; havuzlama + anlamlı-heterojenlik testi gerçek "en kötü kolu" (muon tipi 3.2× varyans) yine yakalar. n'in AŞAĞI çekilmemesi (n̂ ≤ 40 → 40) kullanıcı kararının harfi + araştırmacı serbestliğini kapatır. |
| 2 | n = 40'ta tavan aşımı; seçenekler (a)–(d) | **(a) KABUL** — KULLANICI (3); (b) **RET** — ŞEF (epoch-içi değerlendirme kapatılmaz: protokol K3 ile aynı kalmalı, köprü değişikliği yeni yapıntı riski); (c) kısmen: B2-hedef 75'in içinde, kaldırılmadı; (d) **RET**: B1@T'yi n=25'te sabitlemek tek bir rakip kolunu zayıflatır ve seed-eşli tasarımı bozar | §4, §2.3 | — |
| 3 | K4 doğrulama 10 → 15; birleşim 300–314 | **KABUL** — KULLANICI (1) | §2.3, §5, §7, §10-15 | Önceden yazılmış koşullu kural tetiklendi. |
| 4 | Göreli hata: D_c sütunu, H03b birincil, §11 satırı, H_P5 göreli | **KABUL** — ŞEF + KULLANICI (4) (H_P5 birincil göreli, pp ikincil; "daha az değişiklik" alternatifi RET: kullanıcı birincili seçti) | §5, §6, §11 | δ_rel test verisinden değil K3 val hatasından sabitlendi (0.00983) — eşik sonuçtan bağımsız kalır. H_P5'in n = 40'taki güç sınırı beyan edildi ve §11 yorumu GA'ya bağlandı. |
| 5 | Derleme metni, sapma, FLOP ekseni zorunlu | **KABUL** — ŞEF | §4, §8, §10-12 | — |
| 6 | KAL2 +47 / +≈1.0 GPU-sa N_dev'e | **KABUL (değiştirilerek)** — ŞEF | §2.3, `n_dev_say.py` | Öneri "n_dev_say değişmez, mühürde sabit eklenir" diyordu; RET edilen kısım bu: elle sabit eklemek unutulabilir ve G ataması elle yapılırdı. Bunun yerine mekanik ek-dahil kuralı (varsayılan açık, testli); ölçülen 47 koşum / 0.964 GPU-sa / G 30-13-4. |
| 7 | §3.2 batch satırı; IN32 w1×b512 geri çekilme | **KABUL (koşullu metin)**; IN32 seçimi **AÇIK** — ŞEF (6) "H09 TUT olursa" | §3.1, §3.2, §12-H | Koşul H09 sonucundan önce yazıldı (sonuç-bağımsız ön kayıt); IN32 seçimi için öneri (a). |
| 8 | K3 ile doldurulabilen alanlar | **KABUL** | §2.3 (hücre listesi), §4 (T_94/T_95/T_96), §5 (σ_d planlama), §8 (derleme) | Değerler `runs/` metrics.json'dan ve `hucre_uygunluk.json`'dan yeniden doğrulandı. |
| 9 | Kalibrasyon tabanı; kart eşiği taban denetimi | **KABUL** | §6, §9 | Maliyetsiz; H07 türü hatayı önler. |
| 10 | Yeni sapma satırları | **KABUL** | §10-13…18 | — |

## 15. Tur 2 öncesi kararların işlenişi (2026-10-19b) `[R-2026-10-19b]`

| # | Karar (kaynak) | Nerede | Kod / test |
|---|---|---|---|
| Ş1 | §12-I global lr sürücüsü = K (ŞEF; `ON-KAYIT-ONERILERI-TUR2.md` m.3) | §3.2, §12-I, §10-21 | — |
| Ş2 | B2 head_lr_mult üst sınırı u = max(10, 2·m*, m_max_test) (cömert (b)); B2-hedef Tiny uzayı R'nin Tiny değerlerini kapsayacak mekanik genişleme | §2.3 tablo + B2-hedef | `b2_tpe.py`: `head_lr_ust`, `uzay_kur`, `uzay_kapsama`, `ara --head-lr-m-yildiz/--head-lr-m-max-test/--hedef-genislet`, yeni `uzay` alt komutu; varsayılan = eski UZAY (özet `53605eb934447709` değişmez); `test_b2_istat.py` J sınıfı 7 test (64/64) |
| Ş3 | Tiny ekstrapolasyon koruması m_h ≤ m_kararlı | §3.2 head-lr satırı | R hyp üreticisi henüz YOK → üretici yazılırken uygulanır (mühür denetiminde kontrol edilir) |
| Ş4 | H02 + H05 TUT → "TUT − LS" birleşim adayı zorunlu | §3.2 etkileşim riski | — |
| Ş5 | Durma kuralı tetiklense de birleşim kartı koşulur | §7, §9, konu.md | — |
| Ş6 | Durdurulan ilk k4-tur1 + k4-h05-kontrol maliyete dahil (5.51 GPU-sa) | §4 | — |
| Ş7 | H05b ızgara genişletmesi sapması; seed metni 200–214 | §10-19/20; seed metni denetlendi (taslakta 200–209 kalmadı) | `n_dev_say.py` docstring 200–214 |
| K-A | H01 İPTAL; K4 + B2 tavanı ~31 | §3.2, §4, §6, §9, §10-22, konu.md | — |
| K-B | H_P5 kolları (B0, B2 @½T, 2T) n_uç = 69; seed 1000–1068; genel tavan ~80 | §4, §5, §7, §10-23, konu.md | `guc_hesabi.py --hp5-olcum` → `sonuclar/guc/guc_hp5_tur1.json` |
| K-C | IN32-100 b512 geri çekilmesi aynen (w0.75×b512) | §3.1 notu, §12-H | — |
| K-D | Tur 1 ara değerleri: σ̂_d 0.478 → n̂ 37 → n = 40; N_dev 217 | §2.3, §5 | — |

## 16. Tur 4 öncesi şef kararlarının işlenişi (2026-10-25) `[R-2026-10-25]`

Kaynak: `hipotezler/TUR4-PLAN.md` §6 (hipotez-tasarimcisi önerileri, 2026-10-20) → **KULLANICI ÖN-ONAYI 2026-10-19 ("önerilen kabul")** gereği öneriler
aynen uygulandı; şef kaydı `orkestrasyon_durumu.md` 10-20 03:12 ve 10-25 03:05. Hiçbiri hedef-veri ya da test doğruluğuna dayanmaz.

| # | Karar | Nerede | Kod / test |
|---|---|---|---|
| Ş1 | Ekstrapolasyon koruması ETKİN çarpan üzerinde: m·lr/11.5 ≤ m_kararlı = 40 (Tiny B/A: m = 16.23) | §3.2 head-lr satırı, §10-24g | `r_hyp_uret.psi` (`m_tavan`, `koruma_bagladi`); test C/`test_s1_etkin_koruma`, D/`test_s1_c_kolunda_m40_tavani`. §15 Ş3'teki "üretici henüz YOK" notu kapandı |
| Ş2 | K5 B0 @ ½T/2T = reçete + Φ_T doldurucu (E 4.826 / 19.850); B0 @ T_94 = 9.9 | §2.1, §10-24g | `butce_doldurucu.epoch_doldur` (w1×b1024 = aday C'nin Φ_T'si; test B/`test_h11_1a_tablosu` C satırı) |
| Ş3 | Ayrık batch eşiği K_b = √(10·100) = 31.6 | §3.2 batch satırı | `r_hyp_uret.K_B`; test D/`test_s3_kb_esigi` (K=31 → 1024, K=32 → 512) |
| Ş4 | Tiny genişlik 2.46 → 2 (kalibre ızgara üstü; yalnız A) | §3.2 genişlik satırı | `r_hyp_uret.izgara_kirp`; test C/`test_s4_tiny_genislik_kirpma`, D/`test_izgara_kirp` |
| Ş5 | 300–314'te B0 kolu yok | §3.2 etkileşim paragrafı | — (kuyruk üreticisi, deney-yürütücü) |
| Ş6 | A @ ½T min_adim muafiyeti; doldurucu reddederse DUR + şef | §3.2 etkileşim paragrafı | `r_hyp_uret` `min_adim` alanı (`muaf`, `kural=None`), `RHatasi` → CLI rc=2; test D/`test_s6_min_adim_muafiyeti`, `test_doldurucu_reddi_dur` |
| Ş7 | H10 emekli; birleşim kartı H11 | §3.2, §10-24f | — |
| M | K4 bileşen sonuçları (H02 ÖLDÜR, H06 ÖLDÜR, H08 TUT a_lr 0.30103, H09 koşul sağlandı, H04 → aday A); §2.3 u = 40 | §2.3, §3.2, §10-24 | `b2_tpe.py uzay --head-lr-m-yildiz 10 --head-lr-m-max-test 40` kuru rc=0 (özet 8c23ee5be6b5afec); `--kapsama` R_cifar100 / R_tiny (C/B/A; Tiny hedef genişletmeli ve genişletmesiz) rc=0; test E sınıfı |

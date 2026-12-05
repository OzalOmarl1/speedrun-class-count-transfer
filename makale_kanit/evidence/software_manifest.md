# Yazılım Manifesti — speedrun-transfer (Faz 1, standart deney WS)

- **Kaynak (salt okundu):** `E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f`
  (bundan sonra **WS**; bütün `dosya:satır` referansları WS köküne göredir). Deney WS'ye hiçbir şey yazılmadı, GPU koşturulmadı.
- **Hazırlayan:** yazilim-analisti, 2026-10-27. Kapsam: `notes/brief.md`, `notes/taslak.md` (makale WS).
- **Sayı kuralı:** Bu belgedeki bütün doğruluk/süre sayıları dosyadan aktarılmıştır; kaynak her satırda yazılı. "türetilmiş" etiketli
  sayılar analistin aynı dosyalardan yaptığı basit hesaptır (yöntem yanında yazılı).

---

## Genel Bakış

| Kalem | Değer | Kaynak |
|---|---|---|
| Soru | CIFAR-10 hız reçetesi (airbench94) CIFAR-100'e naif taşınınca kısa süre bütçesinde ne bozulur; K'ye bağlı ön-kayıtlı bir kural R aynı süre bütçesinde naif portu ve eşit-HPO bütçeli TPE'yi geçer mi, hedef veride (Tiny-ImageNet32, ImageNet32-100) aktarılır mı? | `hipotezler/ON-KAYIT-TASLAK.md:32-39` |
| Otoriter rakip | airbench (Keller Jordan), pin `4c1b6d1e3889b037efadcfd5c0ea65b246592362`, MIT | `rakip/KURULUM.md:5-14` |
| Kollar | B0 (naif port), B1 (ResNet-18 @T_94), B2 (eşit-bütçe Optuna TPE, her G noktası ayrı), B2-aktarım (CIFAR-100 donmuş B2 → hedef), B2-hedef (Tiny, azaltılmış bütçe, ikincil), **R** (önerilen kural) | `ON-KAYIT-TASLAK.md:67-181` |
| Bütçe ızgarası G | {26.21, 52.42, 104.84} s = {½, 1, 2}·T_94; T_94 = 52.42 s (B0_ab94, CIFAR-100 val, medyan) | `ON-KAYIT-TASLAK.md:282-287` |
| Fazlar | K3 replikasyon + B0/B1 + kalibrasyon → K4 tek-değişkenli kartlar (val, tur 1–4) → mühür (2026-10-25 08:07) → B2 arama → test kilidi açma (2026-10-25 22:32) → K5 final (test, bir kez) | `gunluk/deney-gunlugu.md:22-23`, `orkestrasyon_durumu.md:444,518` |
| Koşum sayısı | **2296** koşum dizini (`runs/`), hepsi damgalı | `orkestrasyon_durumu.md:521`; analist sayımı |
| GPU-sa (toplam) | **76.66** (türetilmiş: Σ `.done:sure_sn` / 3600, 2296 koşum; duvar süresi, ısınma dahil). 4.8 kontrol noktasında 75.35 (2286 koşum, betimsel öncesi) | analist sayımı; `orkestrasyon_durumu.md:508` |
| GPU-sa / koşum — GÜNCEL (2026-10-29, EK dahil) | **93.36** GPU-sa, **2808** koşum dizini = K3–K5 76.66 (2296) + K6 sonrası EK dışı 0.66 (mek-head 0.62 / 21 + MEK duman 0.04 / 1) + **EK 16.04** (490: kalibrasyon 0.36, T_94^h B0 0.43, final 10.50, süre tekrarı 3.27, hız sondası 1.48; rc≠0 3 koşum 0.69 GPU-sa, .done'suz kesik koşum 1). Aynı yöntem (Σ `.done:sure_sn`/3600, duvar); EK ön-kayıtlı tahmin ≈ 11.2 | `evidence/scripts/ek_deney_kaydi.py` → `evidence/turetilmis/ek_deney_kaydi.csv` (makale WS); kanıt `EK-KAYIT-*`, `EK-PROT-butce_tahmini` |
| Donanım | RTX 4050 Laptop 6141 MB, sürücü 617.42, turbo kapalı / Dengeli güç; torch 2.11.0+cu128, Python 3.11.17, cuDNN 91900 | `env/KURULUM.md:39-40`, `env/ortam-yerel.md:10-11`, `konu.md:40-41` |
| Sonuç kararı | Çıkış **A (sınırlı)**: 7/9 birincil hipotez doğrulandı; H_P1 anlamlı-marj-altı, H_P9 desteklenmedi | `sonuclar/karar.md:7-29`, `sonuclar/tahlil-k5.md:10-24` |
| EK sonuç kararı (2026-10-29) | Ayrı mühürlü ek ön-kayıt (IN32 K-taraması @ n_c = 500, Holm-6): **5/6 DOĞRULANDI**; H_E6 (R − B2-akt @IN32-100@500) desteklenmedi, GA ⊂ ±δ (betimsel eşdeğer). Ana Holm-9 kararları değişmez | `sonuclar/ek_in32/aile.json`, `tahlil-ek-in32.md`; kanıt `EK-AILE-*` |

---

## Önerilen Yöntem — R = Ψ_K ∘ Φ_T (mühürlü, R = aday B)

### Biçim ve mühür
- **Tanım (mühür değeri):** R(K, n_c, N, T) = Ψ_K ∘ Φ_T; bütün sürücüler **K**, **n_c terimi yok**. Kaynak çıpası airbench94 (lr 11.5, B 1024,
  m 1, w 1, ε 0.2, TTA 2, cutout 0, translate 2, wd 0.0153, norm `kaynak`). `ON-KAYIT-TASLAK.md:262-279`.
- **Mühür kaydı:** `sonuclar/muhur/MUHUR.json` (aday B, zaman 2026-10-25T08:07:10, ON-KAYIT sha256 `137b949c…`, n 40, n_uç 69);
  `sonuclar/muhur/MUHUR.txt` (sha256sum listesi, 25/25 OK); `gunluk/deney-gunlugu.md:22`.
- **Tek uygulama noktası:** `scripts/r_hyp_uret.py` (R'yi kuran parametre mantığının tek yeri; GPU'suz). Sabitler `r_hyp_uret.py:56-67`,
  Ψ_K `r_hyp_uret.py:135-154` (`psi`), tam kural + Φ_T + hyp üretimi `r_hyp_uret.py:182-264` (`r_hyp`). Testler `scripts/testler/test_r_hyp_uret.py` 31/31
  (`ON-KAYIT-TASLAK.md:268-271`).
- **Varyant dosyası:** R, `varyantlar/H05_headlr/airbench94_headlr.py` (sha `ceb3ce53…`) + `--hyp-json` ile koşar (`r_hyp_uret.py:53`,
  `ON-KAYIT-TASLAK.md:532`); head ağırlığı ayrı SGD grubunda `lr_head = m·lr`, `wd_head = wd/(m·lr)` (`varyantlar/H05_headlr/airbench94_headlr.py:378-387`;
  `varyantlar/H05_headlr/README.md:3-5`).

### Ψ_K (veri katmanı) — formüller (`r_hyp_uret.py:135-154`, `ON-KAYIT-TASLAK.md:262,266`)
| Sürücü | Formül | Katsayı (mühür) | Dayanak kartı |
|---|---|---|---|
| Son-katman (head) lr çarpanı m | m = min((K/10)^a_m, m_kararlı·11.5/lr), a_m = 1, m_kararlı = 40 (Ş1 etkin koruma: m·lr/11.5 ≤ 40) | a_m = 1.00000 | H05 TUT (m=10), H05b ÖLDÜR (`hipotezler/H05.md:64`, `H05b.md:60`) |
| Global lr | lr = 11.5·(K/10)^a_lr | a_lr = log₁₀(23/11.5) = 0.30103 | H08 TUT, lr×2 (`hipotezler/H08.md:82`) |
| Batch | B = 512 ⇔ K ≥ K_b = √(10·100) = 31.62, aksi 1024 | ayrık | H09 TUT + ablasyon koşulu (`hipotezler/H09.md:52`) |
| Genişlik | w = 1 (Φ_T'de reçete); K-ataması (aday A) H11'de yanlışlandı | a_w kullanılmaz | H04 TUT ama H11 S3'te A elendi (`hipotezler/H11.md:150-151`) |
| Sabit kalanlar | ε 0.2 (H02 ÖLDÜR), cutout 0 (H06 ÖLDÜR → n_c terimi yok), TTA 2 (H07b ÖLDÜR), epoch Φ_T'de (H03b ÖLDÜR), norm `kaynak` (H01 İPTAL) | — | `ON-KAYIT-TASLAK.md:228-236` |
| Bellek geri çekilmesi | `geri_cekil(veri, w, B)`: uygun değilse (1) aynı B'de alt genişlik, (2) B=1024'te aynı/alt genişlik | ön-kayıtlı | `scripts/butce_doldurucu.py:408-430`; `ON-KAYIT-TASLAK.md:205-217` |

**Mühürde veri başına değerler** (`ON-KAYIT-TASLAK.md:263`; JSON'lar `sonuclar/r_hyp/R_{cifar100,tiny,in32}_params.json`, sha `75bfc770…/c161f35d…/41bd6faf…`):

| Veri (K) | m | lr | w×B etkin | t_sabit (val boyu) | t_epoch | adım/epoch |
|---|---|---|---|---|---|---|
| CIFAR-100 (100) | 10 | 23.0 | 1×512 | 0.9530 s | 4.8495 s | 87 |
| Tiny-ImageNet32 (200) | literal 20 → **16.23** (Ş1 bağladı; mutlak head lr 460) | 28.34 | 1×512 | 1.8618 s | 9.7548 s | 175 |
| ImageNet32-100 (100) | 10 | 23.0 | istenen 1×512 → **0.75×512** (geri çekilme 1) | 0.7267 s | 9.8996 s | 237 |

K5 final etiketleri (Φ_T n_deger = test): R @T_94 CIFAR-100 E = 10.4254 (908 adım) — `runs/20261025-235703_R_FINAL_cifar100_g1_s1000/config.json` (etiket);
R Tiny E = 10.7846 (1888 adım) @107.0628 s; R IN32 E = 14.4897 (3435 adım), w = 0.75 @144.1693 s (ilgili `runs/*R_FINAL_{tiny,in32}_T94h_s2000/config.json`).

### Φ_T (bütçe doldurucu) — `scripts/butce_doldurucu.py`
- **Formül:** E(T) = (T − t_sabit) / t_epoch, t_epoch = t_adım(w, B) · ⌊N/B⌋ (drop_last); adım = ⌈ape·E⌉ (`butce_doldurucu.py:1-13`, `:104-120`, `:237-252`).
  t_sabit = whitening init + final TTA (n_deger'e ölçeklenir); kapsam/hariç tanımı `butce_doldurucu.py:26-41`. B0, B2, B2-aktarım, R, kartlar ve B1
  aynı çekirdeği kullanır (B1: adım birimi, ⌊·⌋ + sert kesme; `butce_doldurucu.py:36-41`).
- **Kalibrasyon:** KAL2 koşumlarından (`--isinma-birak`) ortak en küçük kareler: S = t_sabit[w,tta,n_deger] + t_adım[w,B]·adım
  (`butce_doldurucu.py:444-491`); filtre `egitim_sure_sn ≤ 157.3 s`, uygunluk deseni `^KAL2_`. Dosya `sonuclar/kalibrasyon/butce_kalibrasyon.json`
  (sha256 `8671756e…`): 78 ölçüm, bağıl RMS %0.57, maks %2.6, serbestlik 43; sağlık: T_94 → w1 b1024 E = 9.834 (`ON-KAYIT-TASLAK.md:255-261`).
- **Bellek-uygunluk kuralı** (KAL2'den önce sabit): tek/çift epoch oranı > 1.10, örnek-başı adım > 1.5× en hızlı, ayrılan tepe ≥ 0.92·kart → uygun değil
  (`butce_doldurucu.py:270-278`; `ON-KAYIT-TASLAK.md:205-213`). Tablo `sonuclar/kalibrasyon/hucre_uygunluk.json` (sha `0b82e28a…`): CIFAR-100'de 11/12
  hücre uygun (w2×b2048 değil); IN32-100'de yalnız w0.75×b512, w0.75×b1024, w1×b1024 uygun (`ON-KAYIT-TASLAK.md:112`).
- **Geçerlilik bandı:** medyan süre ∈ [0.95T, 1.05T] (`butce_doldurucu.py:68`, `:255-267`).

### Kuralın kuruluşu (K4 kartları → H11 → mühür)
- Bileşen kartları (CIFAR-100 val, tek-değişkenli, vs B0_ab94): özet tablo `hipotezler/H11.md:13-30`; karar satırları `hipotezler/H02.md:90`, `H03.md:63`,
  `H03b.md:35`, `H04.md:61`, `H05.md:64`, `H05b.md:60`, `H06.md:69`, `H07.md:40`, `H07b.md:44`, `H08.md:82`, `H09.md:52`. Resmî tahliller
  `sonuclar/tahlil-tur1.md`, `tahlil-tur2-3.md`, `tahlil-tur4.md` (+ alt klasör CSV'leri, aşağıda).
- Birleşim kartı H11: iç içe adaylar C = {H05} ⊂ B = {H05, H09, H08} ⊂ A = B ∪ {H04}, G × seed 300–314 (135 koşum); seçim S0–S3 (T_94'te D̄ ≥ 0.3 pp ∧ p < 0.05 ∧
  log-T yamuk Â ≥ 0) → **R = B** (`hipotezler/H11.md:111-121`, `:134-156`; `ON-KAYIT-TASLAK.md:249-253`). Adayların hyp dosyaları
  `varyantlar/H11_birlesim/hyp/H11_<aday>_<g05|g1|g2>.json` (`varyantlar/H11_birlesim/README.md:3-9`).

---

## Mevcut Karşılaştırma Yöntemleri

### B0 — naif port (airbench94 → CIFAR-K)
- `varyantlar/ortak/airbench94.py` = rakip `legacy/airbench94.py` + P0–P7 (yalnız sınıf sayısı, veri kaynağı/bölüm, cihaz, köprü okuma, derleme anahtarı);
  model/optimizatör/çizelge/augmentation/whitening/lookahead/TTA/zamanlanan bölgeler değişmez (`varyantlar/ortak/YAMALAR.md:14-32`). Portlar üreticiyle
  (`varyantlar/ortak/_port_uret.py`) üretilir, elle düzenlenmez (`YAMALAR.md:3-12`).
- Reçete hiperparametreleri: `varyantlar/ortak/airbench94.py:42-51` (epoch 9.9, LS 0.2, whiten_bias_epochs 3 …); lr ayrık parametrizasyonu
  `lr_sgd = lr/(1024·(1+1/(1−m)))`, wd ölçeklemesi `airbench94.py:358-361`; çizelge ısınma %23 + lineer iniş →0.07 `airbench94.py:380-389`;
  lookahead α ∝ (t/T)³ `airbench94.py:391`. Tam reçete tablosu (94/95/96/muon/faster) `rakip/KURULUM.md:48-79`.
- B0 tanımı: yalnız çıkış K sınıf, `--norm kaynak` (CIFAR-10 sabitleri), hyp override yok; B0 @T_94 = 9.9 epoch (tanım); B0 @½T/2T = reçete + Φ_T (Ş2)
  (`ON-KAYIT-TASLAK.md:69-73`). K5: B0 @½T E = 4.6523 (201 adım) — `runs/*_B0_FINAL_cifar100_g05_s1000/config.json` etiketi.

### B1 — ResNet-18 (uoguelph-mlrg/Cutout @287f934e, ECL-2.0)
- Model rakipten doğrudan içe aktarılır (`varyantlar/b1/b1_model.py`; K=100 → 11 220 132 parametre); döngü `varyantlar/b1/b1_egitim.py`, köprü
  `scripts/b1_kos.py` (`rakip/KURULUM.md:135-174`; `varyantlar/b1/YAMALAR.md:1-60`).
- Sabit-saniye kipi: ısınma → 50 adım kalibrasyon → N = ⌊(T − t_eval)/t̂⌋ adım, bütçe-farkında lineer lr (Li ve ark. 2020), CUDA-event bekçisi,
  TTA'sız final; B1'i güçlendiren değişiklikler B1-1…B1-8 (GPU veri, AMP, channels_last, eğitim-normu, derleme) `varyantlar/b1/YAMALAR.md:30-40`.
  **Derlemeli** (rakip lehine asimetri → H_P3 muhafazakâr; `ON-KAYIT-TASLAK.md:425-431`).

### B2 — eşit HPO bütçeli airbench (Optuna TPE) — `scripts/b2_tpe.py`
- **Algoritma:** `TPESampler(multivariate=True, seed=SeedSequence([20261013, k]), n_startup_trials=20)`, budama yok; deneme 0 = B0 reçetesi
  (`enqueue_trial`) — `b2_tpe.py:1-29`, `:82-93`, `:654`, `:718-722`. Optuna 4.9.0 (`env/KURULUM.md:48-57`).
- **Uzay (15 boyut):** `b2_tpe.py:96-115` (`UZAY`) — lr [11.5/4, 11.5·4] log; momentum [0.6, 0.95]; wd [0.0153/4, ·4] log; bias_scaler [16, 256] log;
  LS [0, 0.75]; whiten_bias_epochs {0..5}; batch {512, 1024, 2048}; translate {0..4}; cutout {0,4,8,12}; genişlik {0.75,1,1.5,2}; scaling_factor
  [1/36, 4/9] log; BN momentum [0.3, 0.9]; TTA {0,1,2}; head_lr_mult [0.25, u] log; norm {kaynak, egitim}. **u = max(10, 2·m*, m_max_test) = 40**
  (`b2_tpe.py:124-136`; `ON-KAYIT-TASLAK.md:119`); uzay özeti `8c23ee5be6b5afec` (`sonuclar/muhur/b2_uzay_c100.json`). Epoch serbest değil (Φ_T).
  Varyant `varyantlar/B2_birlesik/airbench94_b2.py` (H05 + H06 birleşik; `varyantlar/B2_birlesik/README.md:3-9`).
- **Prosedür:** deneme = konfig × 2 seed (3000/3001); arama bitince en iyi 10 konfig × 5 taze seed (3100–3104) → 7-seed ortalaması en yüksek donar;
  deneme sayısı ⌈(N_B2 − 50)/2⌉ (`b2_tpe.py:82-88`, `:236-241`; `ON-KAYIT-TASLAK.md:129-133`).
- **Bütçe eşitleme:** N_dev = K3.5 → mühür arası CIFAR-100 val geliştirme koşumları (KAL2 ek-dahil) = **497**, geliştirme GPU-sa **13.57**; G payları
  (log-en-yakın G'ye atama) **90 / 283 / 124** → deneme 20 / 117 / 37; cömertlik: GPU-sa ≥ geliştirmenin ölçekli payı (`--gpu-sa-hedef` 1.521 / 6.818 /
  5.232) — `ON-KAYIT-TASLAK.md:88-100,145-161`; `scripts/n_dev_say.py`; `b2_tpe.py:244-292` (`pareto_pay`); `sonuclar/muhur/n_dev.json`, `MUHUR.json:b2_plan`.
- **Sıra/bilgi eşitliği:** T_94 araması önce; ½T ve 2T aramalarında T_94 donmuşu B0'dan sonra ikinci başlangıç (`--ek-baslangic`) (`ON-KAYIT-TASLAK.md:136-140`).
- **Gerçekleşen bütçe** (`sonuclar/b2/<calisma>/dondurulmus.json:butce`): T_94 117 deneme, 284 değerlendirme; ½T 20 deneme, 90; 2T 40 deneme, 130 →
  toplam 504 ≥ 497. Türetilmiş GPU-sa (duvar_sn_arama_toplam + 50·duvar_sn_degerlendirme_ort): ≈ 7.07 + 1.61 + 5.24 = **≈13.9** ≥ 13.57.
- **Dondurma:** `scripts/muhur.py b2-dondur` → `sonuclar/muhur/B2_DONMUS_c100.json` (sha köprüsü `scripts/b2_dondur_kanonik.py`, sapma §10-26a).
  Donmuş konfig özetleri: T_94 `0e8e218e9343` (val 7-seed 0.7240), ½T `88ad1c464a62` (0.6599), 2T `fd5c04638049` (0.7421) (`gunluk/deney-gunlugu.md:23`).
- **ÖNEMLİ GÖZLEM (makale için):** üç G'nin donmuş `params`'ı **birebir aynı** (lr 3.2267, momentum 0.814, wd 0.01559, bias_scaler 29.12, LS 0.1645,
  whiten_bias_epochs 4, batch 512, translate 1, cutout 4, w 1.0, scaling 0.1698, BN mom 0.4385, TTA 2, **head_lr_mult 10.28**, norm `egitim`);
  yalnız epoch farklı (5.208 / 10.613 / 21.422). ½T ve 2T aramaları, ikinci başlangıç olarak verilen T_94 donmuşundan daha iyisini bulamadı
  (`sonuclar/b2/c100_T94x05/denemeler.csv` satır k=1; `sonuclar/b2/c100_T94{,x05,x2}/dondurulmus.json:params,dogrulama`). Yani K5'teki "B2 @½T/2T"
  fiilen T_94'te bulunan konfigürasyonun Φ_T ile taşınmışıdır. Ayrıca TPE bağımsız olarak head_lr_mult ≈ 10 ve batch 512 buldu (R'nin iki sürücüsüyle
  yakınsak; global lr ise tersine ≈ 0.28× — betimsel).

### B2-aktarım (birincil hedef kolu) — `scripts/b2_aktarim.py`
- CIFAR-100 T_94 donmuş konfig; yalnız çıkış K sınıf (veri sözleşmesinden) + hedefin T'siyle Φ_T epoch'u; diğer bütün HP'ler aynı; bellek geri çekilmesi
  aynı kural (`b2_aktarim.py:1-30`; `ON-KAYIT-TASLAK.md:163-164`). Hedefte `--bolum val` rc=2. K5: Tiny w1×B512, E 10.7846; IN32 1×512 → **0.75×512**,
  E 14.4897 (R ile aynı mimari hücre) — `runs/*_B2_akt_FINAL_{tiny,in32}_T94h_s2000/config.json` etiketleri.

### B2-hedef (Tiny, İKİNCİL, azaltılmış)
- Tiny maskeli val'de TPE; uzay CIFAR-100 uzayı + R_tiny değerlerini kapsayacak genişletme (`--hedef-genislet`); bütçe min(N_dev, 8 GPU-sa); IN32'de yok
  (`ON-KAYIT-TASLAK.md:165-178`). Gerçekleşen: 62/224 deneme (124 arama + 50 doğrulama değ.), `azaltilmis: true`, gerekçe `gpu_sa_tavan`, 3 deneme
  bellek-köprüsüyle PRUNED (`sonuclar/b2/tiny_T94/dondurulmus.json:butce`; `ON-KAYIT-TASLAK.md:552-553`). Donmuş konfig `5d90b5153ea6`. Final koşumlar
  `B2_akt_tinyimagenet32_T107.063_5d90b5153ea6` adıyla (k5_tahlil.py:34) — **ad "B2_akt" önekli ama B2-HEDEF koludur**.

### Betimsel ve replikasyon kolları
- B0_ab95 @T_95 = 174.94 s, B0_ab96 @T_96 = 638.57 s, 5 seed (1000–1004), Holm dışı; R @T_95/T_96 üretilmedi (Φ_T'nin aile seçimi yok)
  (`ON-KAYIT-TASLAK.md:312`; `scripts/k5_kuyruk_uret.py:20`).
- K3 (CIFAR-100 val, n=5): ab94muon, ab95v2, ab96faster, ab96, B1_uzun (200 ep, n=3) — `sonuclar/hata-analizi.md:20-38`.

### K5 ablasyonları (R − tek bileşen, T_94, seed 1000–1009)
- `R_FINAL_cifar100_g1_eksi_{headlr,batch,lr}`: m → 1 / batch 512 → 1024 / lr → 11.5 (`scripts/k5_kuyruk_uret.py:108-110`). Genişlik ablasyonu yok (R = B).

---

## Ölçüm Protokolü

| Öğe | Tanım | Kaynak |
|---|---|---|
| Saat | CUDA event; zamanlanan bölge = rakibin bölgeleri: whitening init + eğitim epoch'ları + final TTA (epoch-içi değerlendirme, veri yükleme, kurulum, derleme hariç) | `varyantlar/ortak/airbench94.py:395-460`; `ON-KAYIT-TASLAK.md:410-414`; `scripts/butce_doldurucu.py:26-41` |
| Isınma | Aynı süreçte rastgele etiketli ısınma koşusu (`--isinma --isinma-epoch 1`), ölçülen koşum aynı RNG durumundan (seed) başlar | `scripts/rakip_kos.py:536-564`; `ON-KAYIT-TASLAK.md:415-421` |
| Isınma yerellerini bırakma | Varsayılan AÇIK (köprü P6 yapıntısı → WDDM taşması teşhisi; düzeltme) | `rakip_kos.py:19-27`, `:550-556`; `ON-KAYIT-TASLAK.md:194-204`, `:465-466` (§10-9) |
| Tek süreç / seed | Her seed ayrı süreç; `random.seed` + `torch.manual_seed` | `rakip_kos.py:4`, `:509-512`; `rakip/KURULUM.md:92-93` |
| ±%5 bant | Kol/denemenin medyan `egitim_sure_sn` ∈ [0.95T, 1.05T] | `butce_doldurucu.py:255-267`; `k5_kuyruk_uret.py:329-330`; `ON-KAYIT-TASLAK.md:290` |
| Süre geçerliliği `sure_gecerli` | 0 ⇐ CPU yolu ∨ nvidia-smi başarısız ∨ GPU'da başka hesap süreci (Type C / python) ∨ termal pencere: P25 `termal_log.csv`'de koşum aralığında DURAKLATILDI/PİL satırı ya da >2.5×aralık boşluk (DOGRULANAMADI) | `rakip_kos.py:302-339`, `:608-623`; `scripts/termal_denetim.py:1-33`, `:60-102` |
| sure_gecerli=0 işlemi | Doğruluk geçerli; süre için aynı seed bir kez yeniden; süre analizinde yalnız 1 | `ON-KAYIT-TASLAK.md:422-424` |
| K5 gerçekleşen | Bütün K5 koşumları `sure_gecerli=1`; medyan/G oranı 0.991–1.019 (en büyük B0 @T_94 = 1.0191, tanım gereği 9.9 ep + 10k test TTA) | analist sayımı (`runs/*FINAL*/.done`), `sonuclar/leaderboard.csv:egitim_sure_medyan_sn` |
| Derleme | `torch.compile` yalnız muon, faster ve B1; B0/B2/B2-akt/R/kartlar/KAL derlemesiz | `ON-KAYIT-TASLAK.md:425-431`, `:475-477` (§10-12) |
| FLOP ekseni | Süre–doğruluk figürlerinde FLOP eş-paneli ZORUNLU; Pareto üyeliği yalnız aynı derleme durumunda | `ON-KAYIT-TASLAK.md:291-295` |
| Test kilidi | `--bolum test` (CIFAR-10 dışı) `sonuclar/TEST_KILIDI_ACIK` yoksa rc=3, veri okunmadan; test koşumunda `--egitim-kumesi split` zorunlu | `rakip_kos.py:413-421`; `ON-KAYIT-TASLAK.md:451-454` |
| Kilit açılışı | 2026-10-25T22:32:06+03:00, seçenek b, mühürlü ON-KAYIT sha `137b949c…`; tek oturum | `sonuclar/TEST_KILIDI_ACIK`; `orkestrasyon_durumu.md:444` |
| Hedef-val gizliliği | `--dogruluk-gizle` (doğruluk hiç yazılmaz, yalnız `saglik_ok`) / `--konsol-maske` (doğruluk yalnız metrics.json sonunda; stdout/progress maskeli, preds yok) | `rakip_kos.py:29-37`, `:631-632`, `:658-659`; `ON-KAYIT-TASLAK.md:58-65`, `:545` |
| Final koşum kuralı | `nan_kes` kapalı (ıraksayan koşum atılmaz), yalnız 600 s takılma kesilir | `ON-KAYIT-TASLAK.md:544`; `runs/*R_FINAL*/config.json:kural` |
| Seed blokları | K3 B0 0–4 · ön-uçuş 900–901 · K4 tarama 100–104 · doğrulama 200–214 · H11 300–314 · B2 arama 3000/3001, doğrulama 3100–3104 · K5 CIFAR-100 1000–1039 (B0/B2 @½T, 2T: 1000–1068) · ablasyon 1000–1009 · betimsel 1000–1004 · hedef 2000–2039 (B0 ilk-5 2000–2004 = T_94^hedef ölçümü) | `ON-KAYIT-TASLAK.md:380-383`; `scripts/k5_tahlil.py:29-33`; `b2_tpe.py:82-83` |
| T_94^hedef | Tiny 107.0628 s, IN32 144.1693 s (B0 2000–2004 medyanı, sure_gecerli=1) | `orkestrasyon_durumu.md:447`; `ON-KAYIT-TASLAK.md:282-284` |
| Serpiştirme | K5 kuyruğunda kollar seed-öncelikli serpiştirilir (zaman/termal kayması eşleşir) | `k5_kuyruk_uret.py:466-476`; `rakip/B2-K5-RUNBOOK.md:128-130` |

---

## Değerlendirme Metrikleri ve Çıktı Dosyaları

### Koşum dizini `runs/<YYYYMMDD-HHMMSS>_<varyant>_s<seed>/`
- `config.json` (kosum.py): `run_id, varyant, seed, etiket, ebeveyn, hipotez, kuyruk, asama, kural{nan_kes, sabit_sn}, komut[], cwd, baslangic, makine`
  — örnek `runs/20261025-235703_R_FINAL_cifar100_g1_s1000/config.json`.
- `.done`: `rc, sure_sn (duvar), bitis, metrics_var, metrics{…metrics.json kopyası}` — aynı dizin.
- `metrics.json` (köprü `rakip_kos.py:624-679`): **doğruluk** `{val|test}_acc` (TTA, kolun tta_level), `_acc_notta`, `_nll`, `_ece` (15 kutu, `rakip_kos.py:365-376`);
  **süre** `egitim_sure_sn`, `sure_gecerli`; **ölçek** `epoch` (= ornek_gecis/n_egitim), `epoch_hyp`, `adim`, `ornek_gecis(_geri)`, `flop_tahmini`
  (= flop_egitim + flop_tta), `flop_egitim`, `flop_tta`, `flop_ileri_ornek`, `param_sayisi`; **bağlam** `num_classes, n_egitim, n_deger, seed, tta_level, cihaz,
  baslangic/bitis_iso/epoch`; **sınıf kırılımı** `alt_grup{sinif_<c>: acc}`; **bellek** `gpu_bellek_tepe_mb, gpu_bellek_ayrilan_tepe_mb, …_bas_mb, gpu_bos_*,
  gpu_toplam_mb, cudnn_benchmark`; `isinma_birak`; varyantta `varyant_dosya, varyant_sha256`; maskeli kipte `dogruluk_konsol_maskeli` / `dogruluk_gizli, saglik_ok`.
- `meta.json`: port/rakip sha, rakip commit, argv, hyp_override, **hyp_etkin**, veri bilgisi, norm, derleme, ısınma, termal karar, FLOP yöntemi metni, süre tanımı metni
  (`rakip_kos.py:680-704`).
- `preds.pt` / `preds_test.pt`: `logits_tta, logits_notta (fp16), labels, idx, classes, betik, seed, bolum, veri, tta_level` (`rakip_kos.py:342-362`);
  maskeli kipte yazılmaz. **K5 durumu (analist sayımı):** CIFAR-100 bütün K5 kollarında preds_test.pt VAR (R/B0/B2/B1 g1 40/40, R g05 40/40, ablasyon 10/10,
  betimsel 5/5 …); Tiny/IN32 K5 kollarında preds_test.pt YOK (konsol maskesi) ama `alt_grup` + `test_nll/test_ece` metrics.json'da VAR (40/40).
- `progress.json` (epoch başına; `rakip_kos.py:482-507`), `stdout.log`.

### sonuclar/ (makaleye giren tablolar)
| Dosya | Şema | Üretici |
|---|---|---|
| `sonuclar/k5/aile.json` | `metrik, delta, alfa, bootstrap{B, seed}, holm_aile[], satirlar[{id, aciklama, n, seedler, eslesmeyen, ortalama_fark(_pp), std_fark, t, df, p_t, p_wilcoxon, wilcoxon_yontem, W_arti, ga_alt, ga_ust, d_z, g_z, delta, olcek, p_holm, karar}]` | `scripts/istatistik.py:345-351` via `k5_tahlil.py:168` |
| `sonuclar/k5/aile.csv` | `id,n,ortalama_fark_pp,std_fark,t,df,p_t,p_holm,p_wilcoxon,ga_alt,ga_ust,d_z,g_z,delta,olcek,karar` (9 satır) | `istatistik.py:352-353` |
| `sonuclar/k5/aile_girdi.json` | `{metrik, hipotezler[{id, aciklama, a{seed: değer}, b{seed: değer}[, delta, olcek]}]}` — **seed başına ham test_acc** (H_P4 için A_s, H_P5 için r_s) | `k5_tahlil.py:166-167` |
| `sonuclar/k5/ikincil.json` | `kesif[]` (aile.json satır şeması, p_holm yok, karar "KEŞİF") + `kollar[{varyant, n, ort, std, ort_notta, egitim_sure_medyan, ece_ort}]` | `k5_tahlil.py:108-150` |
| `sonuclar/leaderboard.csv` | `bolum,varyant,n,test_acc_ort,test_acc_std,test_acc_notta_ort,egitim_sure_medyan_sn,test_ece_ort,kaynak` (22 kol) | şef (ikincil.json'dan) |
| `sonuclar/leaderboard_karsilastirma.csv` | `aile,id,aciklama,n,ortalama_fark,ga_alt,ga_ust,p_t,p_holm,p_wilcoxon,d_z,delta,olcek,karar` (9 birincil + 10 keşif) | şef |
| `sonuclar/ablasyon.csv` | `bolum,karsilastirma,geri_alinan_bilesen,n,ortalama_fark_R_eksi_ablasyon,ga_alt,ga_ust,p_t,kaynak` (3 satır) | şef |
| `sonuclar/tahlil-k5.md` | Birincil tablo §1, önceden kayıtlı yorum §2, ikincil §3, kol tablosu §4 | — |
| `sonuclar/tahlil-tur{1,2-3,4}/` | Tur başına `leaderboard_*.csv`, `holm_*.csv`, tarama CSV'leri (`h05_tarama, h03_egri, h08_tarama, h05b_tarama, h06_tarama, h04_ozet`), `eslesik_farklar.csv` (H11 B−C, A−B; D̄, GA, p, Holm-9/12), `hucre_ozet.csv`, `b0_vekil_betimsel.csv`, `sigma_*.csv`, `n_dev_*.json`, `mekanizma_*.csv` | `scripts/tahlil_tur1.py`, `tahlil_tur23.py`, `tahlil_tur4.py` |
| `sonuclar/hata-analizi/` | `kol_ozet.csv`, `sinif_kirilim.csv`, `superclass_kirilim.csv` (kol, superclass, fine/coarse acc, süper-içi/arası hata), `karisiklik_cift.csv`, `guven_histogram.csv`, `egitim_egri.csv`, `kal2_duyarlilik.csv`, `ozet.json` — **K3 val, B0 kolları; R/B2 yok** | `scripts/hata_kirilim.py` |
| `sonuclar/b2/<calisma>/` | `denemeler.csv` (k, deneme, durum, deger, konfig_ozet, epoch, sure_medyan, sure_gecerli, neden, 15 parametre), `dogrulama.csv`, `dondurulmus.json` (params, epoch ayrıntısı, yedi_ort, dogrulama[], butce{…}), `durum.json`; Optuna DB `sonuclar/b2/<calisma>.db` | `b2_tpe.py:940-970` |
| `sonuclar/replikasyon_rep94.md`, `replikasyon_rep94muon.md` | Literatür değeri, tolerans, n, seed değerleri, karar | SK `replikasyon_kapisi.py` |
| `sonuclar/muhur/*`, `sonuclar/r_hyp/*`, `sonuclar/kalibrasyon/*`, `sonuclar/guc/*` | mühür, R JSON'ları, kalibrasyon/uygunluk, güç hesapları | `muhur.py`, `r_hyp_uret.py`, `butce_doldurucu.py`, `guc_hesabi.py` |

**Birincil metrik:** `test_acc` (TTA dahil, kolun kendi tta_level'ı), CIFAR-100 resmî test 10k / Tiny resmî val 10k / IN32 resmî val 5k (`ON-KAYIT-TASLAK.md:321-331`).
H_P4: A(R,B2) = Σ½(Δ_i+Δ_{i+1})·log(T_{i+1}/T_i)/log(T_max/T_min), seed başına (`k5_tahlil.py:71-74`). H_P5: r_s(T) = (err_B0 − err_B2)/err_B0,
d_s = r_s(½T) − r_s(2T) (`k5_tahlil.py:86-91`; `ON-KAYIT-TASLAK.md:327`).

---

## İstatistik (`scripts/istatistik.py`, `scripts/k5_tahlil.py`)
- **Eşleştirme:** aynı seed indeksi; eşleşmeyen seed analize girmez ve raporlanır (`istatistik.py:118-127`). K5'te eşleşmeyen yok (`tahlil-k5.md:7`).
- **Karar testi:** iki yönlü eşleştirilmiş t (numpy, düzenli tamamlanmamış beta ile t-CDF; scipy yok) `istatistik.py:130-144`.
- **Holm:** tek aile H_P1…H_P9 (m = 9), t p'lerine adım-aşağı (`istatistik.py:216-229`; `ON-KAYIT-TASLAK.md:336-337`).
- **Duyarlılık:** Wilcoxon işaretli sıra (sıfırlar atılır; n ≤ 50 ve bağsızsa kesin, aksi bağ düzeltmeli normal) `istatistik.py:173-200`;
  yüzdelik bootstrap %95 GA, **B = 10 000, seed 20261013** `istatistik.py:34-37`, `:203-213`.
- **Etki:** ortalama fark (pp), d_z = ort/std, Hedges g_z `istatistik.py:232-239`.
- **Marj:** δ = 0.3 pp (0.003); H_P5 için **δ_rel = 0.003/0.3052 = 0.00983** (K3 B0_ab94 val ortalama hatası; test verisinden değil) `k5_tahlil.py:30`,
  `ON-KAYIT-TASLAK.md:327`.
- **Karar kuralı:** "Doğrulandı" ⇔ p_Holm < 0.05 ∧ ortalama ≥ δ ∧ GA alt > 0; p_Holm < 0.05 ama ort < δ → "ANLAMLI_MARJ_ALTI" `istatistik.py:242-247`;
  `ON-KAYIT-TASLAK.md:338-339`. Önceden kayıtlı negatif sonuç yorumları `ON-KAYIT-TASLAK.md:555-569` (§11).
- **İkincil/keşif:** Holm dışı, aynı t + GA, karar yok (`k5_tahlil.py:119-150`).
- **Seed sayısı / güç:** n = max(25, ⌈((t_{1−α_H/2} + t_{0.80})·σ_d/δ)²⌉), α_H = 0.05/9 (`istatistik.py:250-261`); mühür: s* 0.331, σ̂_d 0.468, n̂ 36 → **n = 40**;
  n_uç (H_P5 kolları) **69**; t-gücü 0.86, birleşik "Doğrulandı" gücü δ'da 0.50, %80 birleşik MDE 0.362 pp (`ON-KAYIT-TASLAK.md:354-379`;
  `sonuclar/guc/guc_n40.json`, `guc_hp5_tur1.json`).
- **K5 sonuç (aktarım, uydurma yok):** `sonuclar/tahlil-k5.md:12-22` (birincil), `:49-59` (ikincil), `:68-80` (kollar); makine-okur `sonuclar/k5/aile.csv`,
  `sonuclar/leaderboard*.csv`, `sonuclar/ablasyon.csv`.

---

## Veri Setleri (`data/data_manifest.md`; sözleşme `varyantlar/ortak/veri_sozlesmesi.py`)
| Veri | Rol | K | Eğitim (split) | Değerlendirme | Hazırlama | Kaynak satırı |
|---|---|---|---|---|---|---|
| CIFAR-100 | Seçim/geliştirme + K5 test | 100 | 45 000 (450/sınıf) | val 5 000 (50/sınıf, train'den **katmanlı, seed 20261012**); test 10 000 kilitli | toronto.edu arşivi, md5 eşleşti; `scripts/veri_hazirla_cifar.py` | `data_manifest.md:14,38-47`; split kodu `scripts/veri_ortak.py:39,64-95` |
| Tiny-ImageNet32 | Hedef (K ekseni) | 200 | 90 000 (450/sınıf) | resmî val 10 000 = test (kilitli); seçimde kullanılmaz | 64×64 → 32×32 **PIL BOX** (Chrabaszcz ve ark. 2017 yöntemi), zip açılmadan | `data_manifest.md:16,60-69`; `scripts/veri_hazirla_tinyimagenet.py:92` |
| ImageNet32-100 | Hedef (n_c ekseni) | 100 | 121 689 (n_c min/medyan/maks 704/1250/1250 split sonrası; manifestte train 754/1300/1300) | resmî val 5 000 (50/sınıf) = test | resmî image-net.org `Imagenet32_{train,val}_npz` (box), **sınıf alt kümesi = CMC ImageNet-100 listesi** (Tian, Krishnan & Isola 2020, `HobbitLong/CMC@7b227be0/imagenet100.txt`, sha `79f3f155…`); etiket = sorted(CMC wnid), 1-tabanlı `map_clsloc.txt` eşlemesiyle | `data_manifest.md:17,71-82`; `scripts/veri_hazirla_imagenet32.py:2-12,68-84`; `ON-KAYIT-TASLAK.md:48` |
| CIFAR-10 | Yalnız replikasyon (tam 50k → resmî test) + kalibrasyon split `cifar10_n450` | 10 | 50 000 (replikasyon) | resmî test 10 000 (kilitten muaf) | `veri_hazirla_cifar.py --veri cifar10` | `data_manifest.md:15,18,49-58` |

- Normalizasyon: B0/R/R-türevleri `--norm kaynak` (CIFAR-10 sabitleri); B2 uzayında {kaynak, egitim} (donmuş: `egitim`); whitening ilk 5000 eğitim görüntüsü val içermez
  (`varyantlar/ortak/YAMALAR.md:25-26`; `ON-KAYIT-TASLAK.md:55`).
- Sızıntı/yakın-kopya: CIFAR-100 train∩test bayt-özdeş 10; ciFAIR listesi 891 test görüntüsü (+104 test-içi çift); indis dosyaları
  `data/hazir/cifar100/{cifair_dup_idx.json, dhash_dup_idx.json}` yalnız K5 SONRASI duyarlılık analizi için (`data_manifest.md:45-47,112`; `ON-KAYIT-TASLAK.md:57`).
- Süper-sınıf eşlemesi: `data/hazir/cifar100/coarse.pt` (sha `9c48c791…`; 20 kaba sınıf) (`data_manifest.md:43`).
- Lisans: CIFAR (atıf, lisans metni yok), Tiny (lisans bulunamadı → yalnız araştırma, görüntü yok), ImageNet32 (ImageNet Terms, ticari değil) (`data_manifest.md:89-98`).

---

## Baseline'lar ve Replikasyon Durumu
| Kol | Durum | Değer (dosyadan) | Kaynak |
|---|---|---|---|
| airbench94 (rep94, CIFAR-10 test) | **YEŞİL** | 0.9399 ± 0.00139, n = 27 (seed 0–24 + 900, 901); literatür 94.01 (Jordan 2024 Tablo 4), tolerans ±0.0026 | `sonuclar/replikasyon_rep94.md` |
| airbench94_muon (rep94muon) | **YEŞİL** | 0.9401 ± 0.00118, n = 12 (0–9 + 900, 901); derlemeli | `sonuclar/replikasyon_rep94muon.md` (`replikasyon.md` aynı dosyanın kopyası) |
| hata-analizi kol özeti (ön-uçuş hariç) | — | rep94 93.99 ± 0.14 (n=25); rep94muon 94.02 ± 0.12 (n=10) | `sonuclar/hata-analizi.md:26-27` |
| B1 uzun (ResNet-18, 200 ep, CIFAR-100 **val**, 45k) | Betimsel referans (test değil) | 75.65 ± 0.13 (n=3); literatür çıpası 77.54 ± 0.31 (test, 50k) — aynı protokol değil | `sonuclar/hata-analizi.md:25`; `rakip/KURULUM.md:158-164` |
| B0 K3 kolları (CIFAR-100 val, n=5) | Betimsel | ab94 69.48, muon 66.81, ab95v2 74.54, faster 74.97, ab96 78.25 | `sonuclar/hata-analizi.md:20-24` |
| airbench96 CIFAR-100 (literatür) | Konumlandırma | 79.27 / 79.76 (makale sürümü 40 ep; legacy port 37 ep ≠ replikasyon) | `ON-KAYIT-TASLAK.md:38-39`, `:461` (§10-5) |
| Rakip kod yaması | YOK (port dışarıda, üreticiyle) | — | `rakip/KURULUM.md:14`; `varyantlar/ortak/YAMALAR.md:3-12` |
| Rakip tuhaflıkları (korundu) | faster whiten-bias dondurması tetiklenmiyor; legacy ısınma yorum satırı vb. | — | `rakip/KURULUM.md:103-114` |

---

## Çalıştırma Talimatı (kopyala-çalıştır; Git Bash)

```bash
source /e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f/env/env.sh   # $WS $SK $PY (env/env.sh:1-20)
# 0) Ortam (sıfırdan): env/KURULUM.md:25-36 (uv, torch 2.11.0+cu128, torchvision 0.26.0, numpy 2.4.6) + optuna 4.9.0 (env/KURULUM.md:48-54)
# 1) Rakip pin doğrulama: rakip/KURULUM.md:16-24 ; portları denetle:
"$PY" $WS/varyantlar/ortak/_port_uret.py --denetle ; "$PY" $WS/varyantlar/_varyant_uret.py --denetle
# 2) Tek koşum örneği (R @T_94, CIFAR-100 test; kilit açık olmalı) — komut runs/20261025-235703_R_FINAL_cifar100_g1_s1000/config.json:komut ile birebir:
"$PY" $WS/scripts/rakip_kos.py --betik airbench94 --varyant varyantlar/H05_headlr/airbench94_headlr.py --veri cifar100 --bolum test \
  --egitim-kumesi split --seed 1000 --cihaz cuda --isinma --isinma-epoch 1 --isinma-birak --norm kaynak \
  --hyp-json '{"opt":{"batch_size":512,"head_lr_mult":10.0,"lr":23.0,"train_epochs":10.425402461963765}}' --cikti <RUN_DIR>
# 3) R hyp üretimi (GPU'suz): 
"$PY" $WS/scripts/r_hyp_uret.py hepsi --aday B --cikti-dir <dizin>        # r_hyp_uret.py:31-35
"$PY" $WS/scripts/butce_doldurucu.py hesapla --T 52.42 --kalibrasyon $WS/sonuclar/kalibrasyon/butce_kalibrasyon.json --genislik 1 --batch 512 --tta 2 --n-egitim 45000 --n-deger 10000
# 4) B2 araması (uzun; ŞEF, Kanal 1 bg + Kanal 2 Monitor): komutlar sonuclar/muhur/MUHUR.json:b2_plan (rakip/B2-K5-RUNBOOK.md:36-71)
# 5) K5 kuyrukları: "$PY" $WS/scripts/k5_kuyruk_uret.py cifar100 --aday B --b2-donmus $WS/sonuclar/b2 --betimsel-seed 5   (RUNBOOK:75-85)
#    koşturma: "$PY" $SK/kuyruk.py --kok $WS kos <kuyruk> --kademeli   +   "$PY" $SK/kuyruk.py --kok $WS izle <kuyruk>   (RUNBOOK:110-126)
#    denetim:  "$PY" $WS/scripts/k5_kuyruk_uret.py denetle --kuyruk <ad> [--dogruluk]
# 6) Final tahlil (GPU'suz, saniyeler; test sonuçları ZATEN açık — yeniden koşmak aynı dosyaları üretir):
"$PY" $WS/scripts/k5_tahlil.py --cikti-dir <yeni_dizin>                  # k5_tahlil.py:14 ; varsayılan sonuclar/k5 ÜZERİNE YAZAR — dikkat
```
- Kuyruk/koşum sarmalayıcısı: `$SK = E:/yzmakaleuretimskill/.claude/skills/konudan-makale/scripts` (`kosum.py`, `kuyruk.py`, `beklenti_kontrol.py`,
  `replikasyon_kapisi.py`, `leaderboard.py`).
- Uzun koşum kuralı: GPU yalnız şef tarafından, bg Bash + Monitor; nohup/& yok (`rakip/B2-K5-RUNBOOK.md:7-11`). Bu manifest hiçbir koşum önermez (veri tamam).

---

## Belirsizlikler/Eksikler (makaleye yazılırken dikkat)

1. **"K5 koşumları tahmin kaydetmez" ifadesi YANLIŞ** (`notes/taslak.md` "Açık sorular", `orkestrasyon_durumu.md:520`): CIFAR-100 K5 kollarının hepsinde
   `preds_test.pt` (logitler + idx) ve `metrics.json:alt_grup` (sınıf başına test doğruluğu), `test_nll`, `test_ece` var; hedeflerde preds yok ama alt_grup/NLL/ECE var.
   Kazanan için test hata kırılımı **hesaplanabilir** (GPU'suz) — bkz. Boşluk adayları 1.
2. **B2 @½T ve @2T = T_94 konfigürasyonunun taşınmışı:** üç donmuş konfig parametre olarak aynı (yalnız epoch farklı); ½T araması 20, 2T araması 40 denemeyle
   ikinci başlangıçtan iyisini bulamadı. "R kısa bütçede B2'yi geçer" yorumu (H_P4 kaynağı ½T +1.32 pp) bu bağlamla yazılmalı: B2'nin ½T payı N_dev'in G dağılımıyla
   orantılı (90/497) ve ön-kayıtlıydı (`ON-KAYIT-TASLAK.md:97,134-140`) — rakip zayıflatılmadı, ama "TPE'nin ½T'de dar arama payı" tartışması kanıtlıdır.
3. **B2-hedef azaltılmış:** 62/224 deneme, ≈7.96 GPU-sa tavanında durdu, 3 deneme bellek köprüsüyle PRUNED; dondurma mühür dışı köprüyle
   (`ON-KAYIT-TASLAK.md:552-553` §10-26c/d). R − B2-hedef (+0.20 pp) yalnız keşif (`tahlil-k5.md:55,61-62`).
4. **Mühür sonrası sapmalar §10-26 a–d** (sha köprüsü, kuyruk sırası, bellek köprüsü, azaltılmış-tavan köprüsü) ve kilit sonrası ON-KAYIT değişikliği beyanlı
   (`ON-KAYIT-TASLAK.md:549-553`; `orkestrasyon_durumu.md:455`). Önceki sapmalar §10-1…25 (`ON-KAYIT-TASLAK.md:456-548`) — özellikle §10-19 (H05 ızgarası sonuç
   görüldükten sonra genişletildi), §10-21 (global lr sürücüsü tur 1 sonuçları bilinirken atandı), §10-24h (H11 yazılırken bileşen sonuçları biliniyordu),
   §10-11 (Tiny KAL hedef-val maruziyeti), §10-24k (C @T ebeveyninden −0.32 pp; vs-B0 vekil farkları ≈0.3 pp blok belirsizliği).
5. **Test kilidi:** bir kez açıldı (2026-10-25 22:32), tek final tahlil (2026-10-27 12:15). Ancak K5 sırasında üç kısmi maruziyet kaydı var — 2 koşumun test_nll/ece'si,
   3 ablasyon koşumunun test_acc_notta'sı ekrana düştü, aşama-2 kapısı R/B2 s1000 test_acc eşitliğini yakaladı; hiçbir karar etkilenmedi (bütün konfigler donmuştu)
   (`orkestrasyon_durumu.md:454-457`). Ayrıca kapı kuralları (beklenti) test_acc aralıklarını okudu. Dürüstlük bölümünde anılmalı.
6. **T_94^hedef ve B2-hedef araması kilitten SONRA** (seçenek b; §4 tanımı gereği) — `ON-KAYIT-TASLAK.md:548` (§10-25f).
7. **Süre bandı ifadesi:** `tahlil-k5.md:81` "medyanlar G'nin ±%1'i içinde" diyor; analist sayımı B0 @T_94 = 53.42 s (oran 1.019) ve B0_ab95 @T_95 1.0105 gösteriyor.
   Doğru ifade: "bütün K5 hücreleri ±%5 bandında; B0 @T_94 dışındakiler ±%1.1 içinde" (B0 @T_94 tanım gereği 9.9 epoch).
8. **GPU-sa:** taslaktaki 75.35 betimsel kuyruk öncesi; final **76.66** (2296 koşum, `.done:sure_sn` duvar toplamı — ısınma/değerlendirme dahil, "GPU meşgul" değil).
   Plan tavanı ~80 (`konu.md:49-52`).
9. **Seed sayıları:** K5 n = 40 (CIFAR-100 1000–1039; hedef 2000–2039), H_P5 kolları n_uç = 69; ablasyon n = 10; betimsel n = 5; K4 tarama 5 + doğrulama 15;
   H11 15. rep94 n = 27 ön-uçuş seed'lerini içerir.
10. **Derleme asimetrisi:** B1 derlemeli, airbench kolları derlemesiz → süre ekseninde Pareto üyeliği yalnız aynı derleme durumunda; FLOP eş-paneli zorunlu
    (`ON-KAYIT-TASLAK.md:291-295,425-431`).
11. **Izgara kenarı:** H08 en iyi seviyesi (lr×2) ve H04 w* = 2 ızgara kenarında; lr ızgarası genişletilmedi → a_lr alttan sınırlı olabilir (`ON-KAYIT-TASLAK.md:231,519`).
    K5 ablasyonunda lr sürücüsünün T_94 katkısı −0.05 pp (sıfırla uyumlu) (`sonuclar/ablasyon.csv:4`).
12. **H09 marjı sınırda:** Δ_A = +0.40, GA alt 0.16 < 0.3 (`hipotezler/H09.md:52`).
13. **Birleşim toplamsal değil** (B − C @T +0.62 vs marjinaller toplamı 0.94–1.21) (`ON-KAYIT-TASLAK.md:540`).
14. **Aynı-seed tekrarlar bit-aynı değil** (cudnn.benchmark; ≈0.13 pp @9.9 ep) (`ON-KAYIT-TASLAK.md:478-479`).
15. **Belge tutarsızlıkları (kozmetik):** `hipotezler/H11.md:1` başlığı hâlâ "TASLAK … mühürlenmedi" diyor (Sonuç dolu, mühürlü değerler ON-KAYIT'ta);
    `sonuclar/replikasyon.md` muon dosyasının kopyası (ab94 değil); `gunluk/deney-gunlugu.md:9-12` tur tablosu boş şablon (tur kaydı `orkestrasyon_durumu.md`'de).
16. **B2-hedef final adı** `B2_akt_tinyimagenet32_T107.063_5d90b5153ea6` — "B2_akt" önekli ama B2-HEDEF; figür/tablo etiketinde karıştırılmamalı (`k5_tahlil.py:34`).
17. **IN32'de R ve B2-aktarım aynı mimari hücre (0.75×512)** — ikisi de geri çekildi; H_P9 denkliği bu ortak kısıt altında (betimsel bağlam).
18. **Atama-değiştirme kontrolü (n_c ataması)** öngörüleri mühürde yazılı ama koşulmadı (`ON-KAYIT-TASLAK.md:239-240,263`).
19. **Kapsam dışı kartlar:** H01 İPTAL, H07 koşulmadan kapandı, H10 emekli, H02/H06/H05b/H03b/H07b ÖLDÜR, aday A elendi; Muon karşılaştırması ön-kayıtlı kart değil
    (yalnız rep94muon + K3 muon val betimsel) — `notes/brief.md` sınırlarıyla uyumlu.

---

## Boşluk Adayları (makale için eksik olabilecek analiz/figür verisi)

| # | Boşluk | Durum / veri var mı | Yol | Öneri |
|---|---|---|---|---|
| 1 | **Kazanan (R) ve B2/B0 için test hata kırılımı** (sınıf/süper-sınıf, süper-içi/arası hata, NLL, ECE) | **VAR (hesaplanmamış):** CIFAR-100 K5 `preds_test.pt` (logit+idx) + `alt_grup` her kolda; hedeflerde yalnız `alt_grup`, `test_nll/ece` | `runs/*_{R,B0,B2,B1}_FINAL_cifar100_g{05,1,2}_s10*/preds_test.pt`, `metrics.json:alt_grup`; süper-sınıf `data/hazir/cifar100/coarse.pt`; mevcut araç `scripts/hata_kirilim.py` (yalnız val/C10 açar, `YASAK` deseni `:32`) | GPU'suz betimsel analiz (ON-KAYIT §6 ikincil listesinde var, `:397`); test zaten açık — seçim yok, yalnız betimsel |
| 2 | **ciFAIR/dHash yakın-kopya duyarlılık analizi** (ön-kayıtta K5 SONRASI planlı) | Yapılmamış; veri var (preds_test.pt `idx` + indis listeleri) | `data/hazir/cifar100/cifair_dup_idx.json`, `dhash_dup_idx.json`; `ON-KAYIT-TASLAK.md:57,397`; `data_manifest.md:112` | Ön-kayıtlı ikincil analiz; hakem sorusu olası |
| 3 | **Süre–doğruluk eğrisi (Şekil 1) verisi** | VAR: kol × G ortalamaları `sonuclar/leaderboard.csv`; seed başına değerler `runs/*FINAL_cifar100_g*/metrics.json` (H_P1 için `aile_girdi.json`) | — | Seed dağılımlı figür için tek CSV yok → runs'tan (varyant, seed, test_acc, egitim_sure_sn, flop_tahmini) uzun-format CSV çıkarılmalı |
| 4 | **ZORUNLU FLOP eş-paneli** (ON-KAYIT §4) | `flop_tahmini` metrics.json'da var; leaderboard.csv'de FLOP sütunu YOK; derleme durumu işareti yok | `ON-KAYIT-TASLAK.md:291-295`; `runs/*/metrics.json:flop_tahmini` | Şekil 1'e FLOP paneli + derleme işareti ekle (B1 derlemeli) |
| 5 | **K4 kart kararlarının tek makine-okur tablosu** (Tablo 3 / Şekil 3) | Yok (dağınık): tur CSV'leri + kart Sonuç satırları; özet yalnız markdown `hipotezler/H11.md:13-30` | `sonuclar/tahlil-tur1/{leaderboard_tur1,holm_tur1,h05_tarama,h03_egri}.csv`, `tahlil-tur2-3/{leaderboard_tur23,holm_tur23,h08_tarama,h05b_tarama,h06_tarama,h04_ozet}.csv`, `tahlil-tur4/eslesik_farklar.csv` | Kart × (seviye, n, Δ pp, GA, p, Holm, göreli Δ/err, karar) birleşik CSV — ON-KAYIT §6 göreli sütun ZORUNLU (`:388-390`) |
| 6 | **H_P5 figürü (Λ_rel ½T vs 2T)** | Seed başına r_s `sonuclar/k5/aile_girdi.json` (H_P5 a/b), pp hâli `ikincil.json` | — | Hazır; doğrudan çizilebilir |
| 7 | **B2 arama yörüngesi / B2'nin bulduğu konfig vs R** (Tartışma: neden kısa bütçede R > B2) | VAR: `sonuclar/b2/<calisma>/denemeler.csv`, `dondurulmus.json` (val; test değil) | `sonuclar/b2/c100_T94*/` | Tablo: B2 donmuş HP'leri vs R; ½T/2T'nin T_94 donmuşunu seçtiği gözlemi (Belirsizlik 2) |
| 8 | **Betimsel T_95/T_96'da R noktası** | Yok (R @T_95/T_96 üretilmedi; Φ_T aile seçimi yok) | `k5_kuyruk_uret.py:20`; `ON-KAYIT-TASLAK.md:312` | Sınırlılıkta yaz; uzun bütçe uç noktası yalnız B0 |
| 9 | **Deney kaydı tablosu (zorunlu bölüm)** | `gunluk/deney-gunlugu.md` tur tablosu BOŞ; bilgi `orkestrasyon_durumu.md`, `tahlil-tur*/butce_*.csv`, `n_dev_*.json` içinde | `sonuclar/tahlil-tur1/butce_tur1.csv`, `tahlil-tur2-3/butce_tur23.csv`, `tahlil-tur4/butce_tur4.csv`; `rakip/B2-K5-RUNBOOK.md:138-154` | Kuyruk × koşum × GPU-sa tablosu runs/ + kuyruk dosyalarından derlenmeli |
| 10 | **B1 uzun-bütçe test değeri** (ResNet-18 çıpasıyla doğrudan kıyas) | Yalnız val (75.65, n=3, 45k); test yok | `sonuclar/hata-analizi.md:25` | Sınırlılık olarak yaz (çıpa 77.54 test/50k ile aynı protokol değil) |
| 11 | `--egitim-kumesi tam` sonuçları, eşit-FLOP analizi (ON-KAYIT §6 ikincil listede) | Koşulmamış | `ON-KAYIT-TASLAK.md:398` | "Planlanıp koşulmayan ikincil analizler" olarak beyan |
| 12 | Hedeflerde sınıf-düzeyi R vs B2-aktarım farkı (H_P9 denkliğinin anatomisi) | VAR: `alt_grup` (Tiny 200, IN32 100 sınıf) her hedef koşumunda | `runs/*_{R,B2_akt,B0}_FINAL_{tiny,in32}_T94h_s20*/metrics.json` | İsteğe bağlı betimsel |

---

## K6 Betimsel Analizler (makale için sonradan eklendi — deney-gelistirici, 2026-10-27)

> Faz 1.5 onaylı maddeler G1–G7 (`notes/eksik-kod-teklifi.md`; ayrıntı `notes/eksik-kod-uygulama.md`). **Hepsi betimsel**: K5'te bir kez açılmış
> testin kaydedilmiş çıktıları (`preds_test.pt`, `metrics.json`, `meta.json`) + mevcut tahlil CSV'leri; yeni GPU koşumu, yeni test erişimi, seçim/ayar,
> yeni seed ya da kol YOK. CPU'da koşuldu. Mevcut hiçbir betik/sonuç değiştirilmedi. Makalede Deneysel Kurulum'da "K5 sonrası eklenen betimsel
> analiz kodu" diye belirtilmeli; ON-KAYIT §6'da planlı olanlar "ön-kayıtlı ikincil (Holm dışı)", diğerleri "post-hoc betimsel" etiketli.
> Köken: `sonuclar/k6/k6_meta.json` (betik + girdi sha256, satır sayıları, denetimler); her CSV satırında `kaynak` sütunu.

| Madde | Betik (WS) (makale için sonradan eklendi) | Çıktı (WS `sonuclar/k6/`) | Satır | Denetim |
|---|---|---|---|---|
| ortak | `scripts/k6_ortak.py` (`k5_tahlil.kosumlar` + `istatistik.py` içe aktarılır) | — | — | — |
| G1 test hata kırılımı (§6 süper-sınıf, kalibrasyon) | `scripts/k6_test_kirilim.py` | `test_kirilim_kol.csv`, `_kol_fark.csv`, `_superclass.csv`, `_superclass_fark.csv`, `_sinif.csv`, `_sinif_ozet.csv` | 17 / 57 / 200 / 280 / 1500 / 12 | preds-argmax ↔ test_acc 0/400 uyumsuz; sınıf ↔ alt_grup maks 0 |
| G2 yakın-kopya duyarlılığı (§6; ON-KAYIT:57) | `scripts/k6_test_kirilim.py` | `yakin_kopya.csv`, `yakin_kopya_kol.csv` | 16 / 40 | tam küme H_P1–H_P4 ↔ aile.csv ≤2.4e-6 pp |
| G3 seed-düzeyi uzun format | `scripts/k6_uzun_format.py` | `k5_uzun.csv` | 836 | ↔ ikincil.json ≤1e-9 (0); ↔ leaderboard.csv 6 ondalıkta 22/22 |
| G4 FLOP eş-paneli / eşit-FLOP (§4, §6) | `scripts/k6_flop_ozet.py` | `flop_ozet.csv` | 22 | G3'ten |
| G5 K4 kart kararları (göreli sütun §6) | `scripts/k6_kart_kararlari.py` | `kart_kararlari.csv` | 52 | göreli ↔ kaynak r_goreli 17/17 uyumlu |
| G6 B2 donmuş konfig vs R | `scripts/k6_b2_vs_r_konfig.py` | `b2_vs_r_konfig.csv` | 32 | koşan hyp_etkin ↔ beyan: uyumlu (IN32 w 0.75 = beklenen geri çekilme) |
| G7 deney kaydı | `scripts/k6_deney_kaydi.py` | `deney_kaydi.csv` | 43 | 2296 koşum / 76.66 GPU-sa birebir |

Çalıştırma (Git Bash): `source env/env.sh && export CUDA_VISIBLE_DEVICES="" && "$PY" scripts/k6_uzun_format.py && "$PY" scripts/k6_flop_ozet.py &&
"$PY" scripts/k6_test_kirilim.py && "$PY" scripts/k6_kart_kararlari.py && "$PY" scripts/k6_b2_vs_r_konfig.py && "$PY" scripts/k6_deney_kaydi.py` (toplam < 2 dk).

**Belirsizlik listesine etkisi:** Belirsizlik 1 (kırılım hesaplanabilir) → hesaplandı (G1); Belirsizlik 2 (B2 üç G'de aynı params) → G6 denetimiyle doğrulandı;
Belirsizlik 8 (GPU-sa 76.66) → G7 ile doğrulandı; Boşluk adayları 1, 2, 3, 4, 5, 7, 9 → kapatıldı (makale için sonradan eklendi). Boşluk 8, 10, 11 (yeni koşum
gerektirir) açık — sınırlılık.

---

## M1 Mekanizma Ölçümü (makale için sonradan eklendi — deney-gelistirici, 2026-10-27) — KUYRUK YAZILDI, SONUÇ YOK

> Post-hoc (K5 sonrası), YALNIZ train/val, n = 3 seed (100–102), betimsel; Holm ailesi dışı. Öngörüler/yanlışlama ölçütleri ölçümden önce
> `sonuclar/mekanizma/ONCEDEN.md`. Mühürlü R, K5 kararları ve test sonuçları bundan etkilenmez. Ayrıntı `notes/eksik-kod-uygulama.md` §M1.

| Öğe | Değer |
|---|---|
| Betik (makale için sonradan eklendi) | `scripts/mek_head_olcum.py` (`kos` / `topla` / `kuyruk-yaz`); mühürlü `varyantlar/H05_headlr/airbench94_headlr.py` + `rakip_kos.main()` aynen; çalışma-zamanı kancası (dosya değişmez) |
| Kollar | B0 (m=1) · RC = R'nin yalnız head bileşeni, m = `r_hyp_uret.psi(K,'C')` (c100 10, tiny 20; lr 11.5, B 1024) |
| Izgara | cifar10 B0; cifar100 B0/RC; tinyimagenet32 B0/RC @9.9 ep (birincil) ve @426 adım (ikincil) × seed 100–102 = 21 koşum |
| Ölçülenler | her 5 adımda head/blok1–3/gövde/bn_bias ||g||, ||w||, ||Δw||/||w||, pencere hareketi; head sınıf-başı gradyan dağılımı + kendi/diğer-sınıf ayrışımı; batch logit; son: val (TTA'sız/TTA) + eğitim alt kümesi p(doğru), marj, marj/LS-opt, NLL; toplam ağırlık hareketi |
| Mekanik geçerlilik | `mek_kanca_rec_hata_maks` ≤ 0.05 (duman 1.2e-3), `mek_head_lr_orani_hata` ≤ 1e-6, `mek_adim_tutarli`, `mek_olcum_sonlu` |
| Kuyruk | `kuyruk/mek-head.jsonl` + `.beklenti.json` (şef başlatır; ≈42 GPU-dk boş GPU'da) |
| Çıktı (koşum sonrası) | `sonuclar/mekanizma/{olcum_adim,olcum_son,olcum_sinif,olcum_egri,ozet,ongoru}.csv` (şemalar `sonuclar/mekanizma/HAZIRLIK.md`) |
| Duman | `runs/20261027-133021_MEK_duman_c10_s100` (kuyruk dışı; 2 ep) — makale sayısı değil |
| P2 denetimi (makale için sonradan eklendi — deney-gelistirici, 2026-10-27) | `scripts/mek_p2_denetim.py` (GPU'suz, yalnız okur) → `sonuclar/mekanizma/p2_denetim.csv` (309 satır) + `sonuclar/mekanizma/P2-DENETIM.md`. Ölçüm hatası yok. Adım 1'de ‖Δw‖_RC/‖Δw‖_B0 = 9.97 (c100) ve 19.87 (tiny), yani ≈ m. P2'nin yanlışlanma nedeni aşırı atış: RC rel_dw, B0_c10 düzeyinin 1.7–1.8 katı. P2t f = −333 değeri payda ≈ 0'dan geliyor; sayı olarak kullanılmaz. |

---

## EK Ön-Kayıt: ImageNet32 K-taraması @ n_c = 500 (makale için sonradan eklendi — kanit-cikarici, 2026-10-29)

> Mühürlü EK ön-kayıt `hipotezler/EK-ONKAYIT-IN32-200.md` (mühür `sonuclar/muhur/EK-MUHUR-IN32.json`, 2026-10-27 20:44; §9 sapma: yok).
> Ana K5 sonuçları GÖRÜLDÜKTEN sonra yazıldığı EK §0'da açıkça beyan edilir; ayrı TEK Holm ailesi (6 test), ana Holm-9 kararlarını değiştirmez.
> Kollar ana ON-KAYIT ile aynı (R mühürlü kural; B0 naif port; B2-aktarım = CIFAR-100 T_94'te donmuş B2); n = 40 seed (2000–2039), δ = 0.3 pp.

| Öğe | Değer / yol (WS köküne göre) |
|---|---|
| Veri | IN32-50 / IN32-100@500 / IN32-200 — K = 50 / 100 / 200, n_c = 500, test 2 500 / 5 000 / 10 000 (EK §1.2 tablosu); IN32-100 sınıfları ve test görüntüleri ana IN32-100 ile aynı |
| T_94^h (B0 2000–2004 medyanı) | 29.51 / 58.91 / 119.78 s — `kuyruk/ek_uretim_ozeti.json` gecmis[3..5].T94_hedef.T (`EK-PROT-T94-*`) |
| Resmî analiz çıktısı (TEK) | `sonuclar/ek_in32/aile.json` (`birincil` H_E1–H_E6 + `betimsel` K_tablosu, K_egilimi, n_c_etkisi, tiny_disi) ve `sonuclar/ek_in32/tahlil-ek-in32.md`; `scripts/ek_tahlil_in32.py` 2026-10-29 12:01'de BİR KEZ koştu (çıktı dizini varsa reddeder; yeniden koşulmadı) |
| Birincil (Holm-6) | H_E1 R−B0 IN32-200 +6.00 pp [5.89, 6.10] · H_E2 R−B2akt IN32-200 +0.52 [0.39, 0.65] · H_E3 R−B0 IN32-50 +2.26 [2.07, 2.46] · H_E4 R−B2akt IN32-50 +0.66 [0.43, 0.89] · H_E5 R−B0 IN32-100@500 +2.62 [2.44, 2.79] · H_E6 R−B2akt IN32-100@500 −0.04 [−0.20, +0.11] DESTEKLENMEDİ (p_Holm 0.623; GA ⊂ ±δ) — kanıt `EK-AILE-H_E1…6`, `EK-ESD-H_E6` |
| Betimsel (Holm dışı, post-hoc) | log K eğimi (doğal log, 3 nokta, GA yok): R−B0 +2.69 pp/ln K, R−B2akt −0.10 (`EK-KEGIM-*`); n_c etkisi IN32-100 @500 vs ana @≈1217 (eşleşmemiş): R−B0 +2.62 vs +0.84, R−B2akt −0.04 vs −0.10 (`EK-NC-*`); Tiny-dışı alt grup (Tiny ile 11/14/45 ortak sınıf çıkarılmış) kol ortalamaları + türetilmiş farklar (`EK-TINYDISI-*`); K tablosu kopyası (`EK-KTAB-*`) |
| Kol başına mutlak test doğruluğu (ort ± std) | aile.json'da YOK (yalnız Tiny-dışı alt grup ortalamaları var) → deftere girmedi; koşum dosyalarından okunmadı (görev kuralı) |
| Süre geçerliliği | `sonuclar/ek_sure_ozet.json` (`scripts/ek_sure_ozet.py`, mühür dışı, değer basmaz): 6 EK kuyruğu, çözülmemiş 0, eksik 0, doğruluk İHLAL 0 (`orkestrasyon_durumu.md:575`). IN32-200 116 = 44 temiz + 65 tekrar bant içi + 6 tekrar da bant dışı + 1 teknik arıza (R s2009 rc 95, yerine-geçenli); IN32-50 115 = 110 temiz + 5 tekrar da bant dışı; diğer 4 kuyruk temiz. Kural (EK §4 satır 104, §8 satır 146): doğruluk her zaman orijinal koşumdan. Tekrar medyanları `runs/ek_zincir.log` satır 80 (IN32-200: 123.46 s / 119.7754 = 1.0308, n 71) ve 51 (IN32-50: 31.31 / 29.5094 = 1.0610, n 5) (`EK-SURE-*`) |
| GPU-sa | EK 16.04 / 490 koşum; proje 93.36 / 2808 (yukarıdaki Genel Bakış satırı; `EK-KAYIT-*`). Not: 10-29 04:02/04:17 hız sondaları iki zincirden eşzamanlı koştu (2 × rc 98, 900 s) → duvar toplamı o pencerede örtüşür (`orkestrasyon_durumu.md:567`) |
| Makale çıktıları | F6 `figures/k_taramasi.tex` (üretici `figures/scripts/k_taramasi.py`); Tablo 10 `evidence/tables/tablo10_ek_k_taramasi.tex` (`build_tables.py`); kanıt üretimi `evidence/scripts/build_evidence.py` §15 (ön koşul `evidence/scripts/ek_deney_kaydi.py`) |

## Faz 5 tur 2 kanıt eki (kanit-cikarici, 2026-11-01) — hakem T2-B2, T2-B3, T2-Ö2, T2-Ö3, T2-Ö6, T2-Ö7, T2-Ö8

> Üretici `evidence/scripts/build_evidence.py` §16 (yeni koşum YOK, GPU YOK, tahlil betikleri koşulmadı, test yeniden hesaplanmadı). Yedek
> `evidence/evidence.json.tur2_oncesi.bak` (1124 kayıt); yeni defter 1350 kayıt, eski 1124 kaydın hepsi birebir aynı (denetlendi).
> Koşum dosyalarından YALNIZ doğruluk-dışı alanlar okunur: `.done` rc + metrics.{egitim_sure_sn, sure_gecerli, adim, epoch, epoch_hyp,
> flop_tahmini, n_egitim}; `config.json` kuyruk/varyant/seed/baslangic; `meta.json` hyp_etkin.

| Öğe | Kaynak (deney WS) | Kayıtlar |
|---|---|---|
| Kol medyan süreleri (doğruluğu üreten orijinal koşumlar; B0 = `-b0` 2000–2004 + ana 2005–2039; süre tekrarları hariç) | `runs/*/.done` metrics.egitim_sure_sn | `EK-SURE-kol_medyan-in32_{50,100n500,200}-{R,B2akt,B0}` |
| İlk ölçümde bant dışı / bant içi oranı / iki kez bant dışı | `sonuclar/ek_sure_ozet.json` (doğrudan sayımla çapraz denetlendi) | `EK-SURE-ilk_olcum_bant_disi-*`, `EK-SURE-ilk_olcum_bant_ici_orani-*`, `EK-SURE-iki_kez_bant_disi_toplam`, `EK-SURE-donem_medyan-in32_200`, `EK-SURE-sure_gecerli_orani-*` |
| Arızalar | `orkestrasyon_durumu.md:540, 542, 547, 553`; runs/ | `EK-ARIZA-in32_100n500-oturum`, `EK-ARIZA-in32_200-R_s2009-yerine` (+ mevcut `EK-SURE-ariza-R_s2009`) |
| Adım/epoch | `runs/*/.done` metrics.adim/epoch; CIFAR-100 `sonuclar/k6/flop_ozet.csv` | `EK-ADIM-*`, `DER-adim_orani-*` |
| EK konfig + hücre + geri çekilme | `runs/*/meta.json` hyp_etkin (40 koşumda tekil), `sonuclar/r_hyp/ek/R_in32_*_params.json`, `sonuclar/b2/c100_T94/dondurulmus.json` | `KONF-*-{R,B2_aktarim,B0}_in32_{50,100n500,200}`, `HUCRE-*-ImageNet32-*@500-Th`, `EK-GERI_CEKILME-sayisi` |
| EK FLOP | `runs/*/.done` metrics.flop_tahmini (k6_flop_ozet.py ile aynı alan) | `EK-FLOP-*`, `EK-FLOP-oran_R_*` |
| Sızıntı ve küme boyutları | `data/EK-data_manifest-in32.md:11–15, 51–52, 63–64, 75–76`; `data/data_manifest.md:45–46, 66, 68–69, 81–82` | `VERI-sizinti-*`, `PROT-veri-EK-*`, `PROT-veri-Tiny-ImageNet32-nc_split`, `PROT-veri-ImageNet32-100-nc_split_ort` |
| Holm-15 duyarlılığı | `sonuclar/k5/aile.json` + `sonuclar/ek_in32/aile.json` p_t (istatistik.holm + istatistik.karar; yalnız aritmetik) | `EK-HOLM15-*` |
| EK mühür, beyanlar, tasarım evrimi, perm seed | `sonuclar/muhur/EK-MUHUR-IN32.json`; `hipotezler/EK-ONKAYIT-IN32-200.md:1, 19–27, 38, 56`; `orkestrasyon_durumu.md:525–531` | `PROT-ek_*` |
| Log tabanı | `scripts/ek_tahlil_in32.py:113` (`np.log`) | `EK-KEGIM-log_tabani` (mevcut `EK-KEGIM-*` notunda da yazılı) |

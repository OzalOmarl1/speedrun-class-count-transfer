# Figür ve Tablo Envanteri — speedrun-transfer (Faz 2, kanit-cikarici; 2026-10-27)

Plan: `notes/figure-plan.md`. Bütün figürler kod-tabanlı (pgfplots); veri `figures/data/*.dat` (deney WS gerçek çıktılarından
`figures/scripts/*.py` ile; deney WS salt-okunur), figür içi metin İngilizce, başlık Türkçe. Tablolar `evidence/scripts/build_tables.py`
ile YALNIZ `evidence/evidence.json`'dan üretilir (hücre → id izi: her tablonun 2. yorum satırı ve `evidence/tables/_kanit_izleri.json`).

**Preamble gereksinimleri (bas-editor):** `xcolor` + `\iyi`/`\kotu` makroları (figure-style §D), `booktabs`, `tabularx` +
`\newcolumntype{Y}{>{\centering\arraybackslash}X}`, `pgfplots` (`compat=1.18`), `\usepgfplotslibrary{fillbetween}`,
`\usetikzlibrary{arrows.meta}`. Figür dosyaları `\providecommand{\figveri}{../figures/data/}` ile veri yolunu tanımlar
(`paper/main.tex`'ten `\input{../figures/<ad>}`); farklı yerden derlenirse `\figveri` önceden tanımlanır.

**Doğrulama (2026-10-27):** her figür sn-jnl tek-figürlük belgede derlendi (`figures/_onizleme/<ad>.pdf`, `figures/scripts/onizle.py`):
tectonic rc=0, Overfull \hbox = 0, `pdf_denetim.py --onizleme` metin çakışması = 0 (8/8; F7 2026-10-27, F6 2026-10-29 eklendi). Tablolar `evidence/tables/_onizleme/tablolar.pdf`:
Overfull \hbox = 0; `tablo_duzen.py`: 10 tablonun hepsi ihlalsiz (2026-10-29: Tablo 10 eklendi, rc = 0) (çıkış kodu 2 YALNIZ `paper/sn-article.sablon.tex` Springer örnek
dosyasından — bizim tablomuz değil). Başlık bütçesi `evidence/scripts/baslik_say.py`: figür ≤ 40, tablo ≤ 25 — hepsi OK.

## Figürler

### F1 — `figures/sure_dogruluk.tex` (`fig:sure-dogruluk`; Bulgular d)
- Üretici: `figures/scripts/sure_dogruluk.py` → `figures/data/f1_seed_{R,B2,B0}.dat`, `f1_ort_{R,B2,B0}.dat`, `f1_fark_seed.dat`,
  `f1_fark_ort.dat`, `f1_delta.dat`. Kaynak: `sonuclar/k6/k5_uzun.csv` (seed-düzeyi test_acc), `sonuclar/k5/aile.json` (H_P1),
  `sonuclar/k5/ikincil.json` (R−B2 @½T, @2T).
- Açıklama: (a) üç bütçede R/B2/B0 seed noktaları + ortalama ± %95 t-GA (log-T); (b) seed-eşli R − B2 + bootstrap GA, ±δ bandı.
- Destekler: katkı 3 (H_P4, H_P1, KESIF-R-B2-G05/G2), tez "kısa bütçede üstün, uzun bütçede yakınsar".
- ana_mesaj (gövdede anlatılacak): "Eşit süre ve eşit FLOP'ta R, B2'yi ½T_94'te +1.32 pp [1.22, 1.43] geçer; fark T_94'te +0.14 pp'ye (δ altı) iner, 2T_94'te −0.08 pp [−0.16, +0.02] ile sıfırı kapsar — log-T alanı A = +0.38 pp (H_P4) ile süre–doğruluk eğrisi B2'ninkinin üstündedir." (kanıt: KESIF-R-B2-G05, AILE-H_P1, KESIF-R-B2-G2, AILE-H_P4)

### F2 — `figures/orman_birincil.tex` (`fig:orman`; Bulgular c)
- Üretici: `figures/scripts/orman_birincil.py` → `figures/data/orman_{kucuk,buyuk,goreli}.dat`, `orman_delta.dat`, `orman_band_kucuk.dat`,
  `orman_dline_{kucuk,buyuk,goreli}.dat`. Kaynak: `sonuclar/k5/aile.json`.
- Açıklama: H_P1–H_P9 ortalama fark + bootstrap %95 GA, üç ölçek paneli; işaretçi = ön-kayıtlı karar; (a)'da ±δ eşdeğerlik bandı.
- Destekler: katkı 3 + eşdeğerlik okuması (ESD-H_P1, ESD-H_P9).
- ana_mesaj (gövdede anlatılacak): "Dokuz ön-kayıtlı testin 7'si karar kuralını geçer; H_P1 (+0.14 pp, GA [0.05, 0.23]) anlamlı ama δ altında, H_P9 (−0.10 pp, GA [−0.22, +0.03]) desteklenmez — ikisinin GA'sı da ±0.3 pp bandının içinde kaldığından betimsel olarak 'pratik eşdeğer' okunur." (kanıt: AILE-dogrulanan_sayisi, AILE-H_P1, AILE-H_P9, ESD-H_P1, ESD-H_P9)

### F3 — `figures/bilesen_kartlari.tex` (`fig:bilesen`; Bulgular b)
- Üretici: `figures/scripts/bilesen_kartlari.py` → `figures/data/kart_val.dat`, `ablasyon_test.dat`, `kart_band_{val,abl}.dat`.
  Kaynak: `sonuclar/k6/kart_kararlari.csv` (karar_olcusu = True, mutlak ölçek), `sonuclar/ablasyon.csv`.
- Açıklama: (a) K4 kart karar satırları (val, vs B0, t-GA), işaretçi = TUT/ÖLDÜR/ölçek yapıntısı (H03); (b) R'nin tek-sürücü ablasyonu (test, n = 10).
- Destekler: katkı 1 (KART-*, ABL-*).
- ana_mesaj (gövdede anlatılacak): "CIFAR-100'de bozulan airbench bileşenleri son-katman lr'si (+2.41 pp), batch (+0.67) ve global lr'dir (+0.54); etiket yumuşatma ve cutout değiştirilince kazanç yoktur; testte head-lr ve batch sürücüleri kaldırılınca R sırasıyla 1.37 ve 1.27 pp kaybeder, global-lr sürücüsü ise T_94'te etkisizdir (−0.05 pp, GA sıfırı kapsar)." (kanıt: KART-H05-doğrulama-m=10-mutlak_pp, KART-H09-karar-b512_T94-mutlak_pp, KART-H08-doğrulama-lr×2(23.0)-mutlak_pp, KART-H02-doğrulama-ε=0.10-mutlak_pp, KART-H06-tarama-s=*-mutlak_pp, ABL-headlr, ABL-batch, ABL-lr)
- UYARI: ABL-lr beklenti-ihlali alarmı taşır (evidence.json `uyari`): mekanizma bağlantısı denetlendi (hyp_etkin lr 11.5 vs 23.0); bulgu olarak raporlanabilir.

### F4 — `figures/hp5_butce.tex` (`fig:hp5`; Bulgular f)
- Üretici: `figures/scripts/hp5_butce.py` → `figures/data/hp5_{rel,pp}_{seedcizgi,seedT,ort}.dat`. Kaynak: `sonuclar/k5/aile_girdi.json`
  (H_P5 r_s, 69 seed; betik k5_uzun.csv'den yeniden hesapla birebir denetler), `sonuclar/k6/k5_uzun.csv`.
- Açıklama: (a) Λ_rel [%], (b) Λ [pp]; seed-eşli ½T→2T çizgileri, ortalama ± t-GA; T_94 betimsel.
- Destekler: katkı 2 (AILE-H_P5, KESIF-H_P5_pp, PH-LAMBDArel-*, PH-B2-B0-*).
- ana_mesaj (gövdede anlatılacak): "Naif portun aktarım açığı bütçeyle küçülür: B2'nin giderdiği göreli hata payı ½T_94'te %13.45'ten 2T_94'te %6.06'ya iner (H_P5: 7.39 % puan, GA [7.06, 7.70]); mutlak açık 5.17 pp'den 1.63 pp'ye düşer (ikincil: 3.54 pp)." (kanıt: PH-LAMBDArel-G05, PH-LAMBDArel-G2, AILE-H_P5, PH-B2-B0-G05, PH-B2-B0-G2, KESIF-H_P5_pp)

### F5 — `figures/hedefler.tex` (`fig:hedefler`; Bulgular e)
- Üretici: `figures/scripts/hedefler.py` → `figures/data/hedef_{tiny,in32}_seed_<kol>.dat`, `hedef_{tiny,in32}_ort.dat`.
  Kaynak: `sonuclar/k6/k5_uzun.csv` (B2-hedef = varyant `B2_akt_tinyimagenet32_T107.063_5d90b5153ea6`, kol = B2_hedef — doğrulandı).
- Açıklama: Tiny (4 kol, yakınlaştırma eki) ve IN32-100 (3 kol) seed noktaları + ortalama ± t-GA.
- Destekler: katkı 3 hedef kısmı (AILE-H_P6–H_P9, KESIF-R-B2hedef-Tiny).
- Tur 2 (2026-11-01, hakem Ö17/T2-Ö9): başlık düzeltildi → "Hedef veri setlerinde test doğruluğu (…): R, B0 ve B2-aktarım hedefte değerlendirme yapmaz; B2-hedef yalnız Tiny'de azaltılmış bütçeyle arandı." (30 kelime); önizleme tectonic rc=0, Overfull 0, çakışma 0.
- ana_mesaj (gövdede anlatılacak): "Hedef-araması yapmadan R, naif portu Tiny-ImageNet32'de +6.33 pp ve ImageNet32-100'de +0.84 pp geçer; CIFAR-100'den aktarılan TPE'yi Tiny'de +0.44 pp geçer, ImageNet32-100'de ona denktir (−0.10 pp, GA [−0.22, +0.03]); Tiny'de azaltılmış bütçeli hedef aramasını da +0.20 pp geçer (keşif)." (kanıt: AILE-H_P6, AILE-H_P7, AILE-H_P8, AILE-H_P9, KESIF-R-B2hedef-Tiny)

### F8 — `figures/flop_esi.tex` (`fig:flop`; Deneysel Kurulum / ek; ON-KAYIT §4 zorunlu FLOP eş-paneli)
- Üretici: `figures/scripts/flop_esi.py` → `figures/data/flop_{R,B2,B0,B1,betimsel}.dat`. Kaynak: `sonuclar/k6/flop_ozet.csv`.
- Açıklama: CIFAR-100 kol ortalamaları, PFLOP (log) vs test doğruluğu; B1 derlemeli işaretli; T_95/T_96 betimsel.
- Destekler: protokol (katkı 4), eşit-FLOP okuması (FLOP-*).
- ana_mesaj (gövdede anlatılacak): "Eşit süre bütçesinde R ve B2 her bütçede birebir aynı FLOP'u harcar (oran 1.000), dolayısıyla R − B2 farkı aynı zamanda eşit-FLOP karşılaştırmasıdır; derlemeli ResNet-18 T_94'te R'nin 1.94 katı FLOP'la 26.62 pp daha düşük doğruluk verir." (kanıt: FLOP-B2-CIFAR-100-G*, FLOP-R-CIFAR-100-G*, FLOP-B1-CIFAR-100-G1, AILE-H_P3)

### F6 — `figures/k_taramasi.tex` (`fig:k-taramasi`; Bulgular — hedef genellemesi, K-taraması) — ÜRETİLDİ 2026-10-29
- Üretici: `figures/scripts/k_taramasi.py` (rc = 0) → `figures/data/k_taramasi_{B0,B2akt}.dat` (K, y, ep, em, n, karar, esdeger),
  `k_taramasi_nc1217_{B0,B2akt}.dat`, `k_taramasi_band.dat`. Kaynak: deney WS `sonuclar/ek_in32/aile.json` anahtar `birincil`
  (`scripts/ek_tahlil_in32.py`, 2026-10-29 12:01 BİR KEZ koştu; yeniden koşulmadı); δ aynı dosyadan (= ana aile δ, betikte çapraz denetim).
  Gri ikinci işaret: `sonuclar/k5/aile.json` H_P7/H_P9 (ana IN32-100, n_c ≈ 1217; ayrı Holm-9; yalnız betimsel).
- Açıklama: iki panel yan yana (3 nokta/panel, küçük veri): (a) R − B0, (b) R − B2-aktarım; x = K ∈ {50, 100, 200} (log2), y = eşli
  test farkı [pp] ± bootstrap %95 GA; işaretçi DOLU = ön-kayıtlı karar sağlandı (Holm-6), BOŞ = desteklenmedi (H_E6); gri kare = ana
  IN32-100 (çizimde x ×1.12 kaydırılmış, veri değişmez); gri bant ±δ = ±0.3 pp. Plandan sapma (figure-plan F6): tek panel yerine iki
  panel — R − B2-akt farkları (−0.04…+0.66 pp) R − B0 ölçeğinde (+6 pp) okunamıyordu; lejant veriyi örtmesin diye altta.
- Etiket: `ek-birincil` (mühürlü EK ön-kayıt, ayrı Holm-6) + gri `post-hoc-betimsel` n_c karşılaştırması.
- Önizleme (`figures/scripts/onizle.py k_taramasi`, PyMuPDF'li python ile): tectonic rc=0, Overfull \hbox 0, pdf_denetim metin
  çakışması 0; başlık 34 kelime (≤ 40). Önizleme PDF: `figures/_onizleme/k_taramasi.pdf`.
- Destekler: hedef genellemesi (katkı 3) — ana çalışmanın iki hedefine yönelik "yalnız iki hedef" itirazına ön-kayıtlı yanıt.
- ana_mesaj (gövdede anlatılacak): "Sabit n_c = 500'de, ön-kayıtlı altı testin beşi doğrulandı: R naif portu her K'de geçer ve fark K ile büyür (K = 50/100/200: +2.26 / +2.62 / +6.00 pp; log K eğimi +2.69 pp/ln K, 3 nokta, betimsel); aktarılan TPE'yi K = 50 ve 200'de geçer (+0.66 [0.43, 0.89], +0.52 [0.39, 0.65] pp) ama K = 100'de geçemez (H_E6: −0.04 pp, GA [−0.20, +0.11] ±δ içinde → betimsel eşdeğer) — bu, aynı 100 sınıftaki ana sonuçla (H_P9, n_c ≈ 1217: −0.10 pp) tutarlıdır." (kanıt: EK-AILE-dogrulanan_sayisi, EK-AILE-H_E1…H_E6, EK-KEGIM-R-B0, EK-ESD-H_E6, EK-NC-R-B2akt-n1217)
- Yazarlar için ZORUNLU çekinceler: (i) K = 200'de R'nin m-koruması (Ş1, m = 16.23) bağlar → H_E1/H_E2 kuralın korumalı hâlini sınar,
  a_m'yi değil (EK-AILE-H_E1/H_E2 `not`); (ii) ek ön-kayıt ana K5 sonuçları GÖRÜLDÜKTEN sonra yazıldı (EK-ONKAYIT §0 beyanı; tasarım
  sonuçtan bağımsız sabitlendi ama bu bilinçli olarak beyan edilir); (iii) n_c etkisi (R − B0: +2.62 @500 vs +0.84 @≈1217; R − B2-akt:
  −0.04 vs −0.10) eşleşmemiş ayrı koşumlardır, betimsel (EK-NC-*); (iv) Tiny-ImageNet ile 11/14/45 ortak sınıf: Tiny-dışı alt grupta
  farklar aynı yönde (R − B0 +1.97 / +2.17 / +5.88; R − B2-akt +0.77 / −0.06 / +0.53 pp; türetilmiş, GA yok — EK-TINYDISI-*-fark-*);
  (v) süre geçerliliği beyanı (EK-SURE-*, §Süre aşağıda) Kurulum/Sınırlılık'a.
- Süre geçerliliği beyanı (kanıt: EK-SURE-*): 6 EK kuyruğu, doğruluk İHLAL 0, eksik 0, çözülmemiş 0. IN32-200: 116 koşum = 44 temiz +
  65 süre tekrarı bant içi + 6 tekrarı da bant dışı + 1 teknik arıza (R s2009 rc = 95, metrik yok; aynı satır/seed yeniden koşuldu);
  IN32-50: 115 koşumun 5'inde tekrar da bant dışı (110 temiz); diğer 4 kuyruk tamamen temiz. Kural (EK §4/§8; EK-PROT-sure_kurali):
  doğruluk HER ZAMAN orijinal koşumdan; süre tekrarı doğruluk için kullanılmaz. IN32-200 tekrar kuyruğu medyanı 123.46 s / T 119.78 =
  1.031 (n = 71; bant [113.787, 125.764] s); IN32-50 tekrar medyanı 31.31 s / T 29.51 = 1.061 (n = 5).

### F7 — `figures/mekanizma_head.tex` (`fig:mekanizma`; Tartışma "neden") — ÜRETİLDİ
- Üretici: `figures/scripts/mekanizma_head.py` → `figures/data/mekanizma_K{10,100,200}_{B0,RC}.dat` (K=10 yalnız B0),
  `mek_uyum_{seed,ort}_{B0,RC}.dat`. Kaynak: deney WS `sonuclar/mekanizma/olcum_egri.csv` (head rel_dw, reçete rejimi, seed ortalaması),
  `olcum_son.csv` (eğitim-alt p(doğru), val marj/LS-opt; seed başına). Değerler `p2_denetim.csv` son-model ortalamalarıyla birebir.
- Açıklama: (a) head adım-başı göreli güncellemesi vs t/T, K renkleri, B0 düz / RC kesikli; (b) eğitim p(doğru) ve (c) val marj/LS-opt, B0 vs RC × K.
- Etiket: post-hoc mekanizma (train/val; ön-kayıtlı öngörüler ONCEDEN.md); n = 3 seed, betimsel, test yok.
- Önizleme: tectonic rc=0, Overfull 0, pdf_denetim çakışma 0; başlık 36 kelime.
- Tur 2 (2026-11-01, hakem Ö17/T2-Ö9/T2-K9): başlıkta "head" → "son katman"; "RC: R'nin yalnız head bileşeni" (olgusal yanlış: Tiny'de RC m = 20, R m = 16.23) → "RC: kaynak öğrenme oranında $m = K/10$ (R'nin son-katman bileşeninin korumasız hâli)"; figür içi metin İngilizce kaldı. Başlık 40 kelime (sınırda); önizleme tectonic rc=0, Overfull 0, çakışma 0.
- ana_mesaj (gövdede anlatılacak): "K büyüdükçe naif portta son katman eğitim verisine bile eksik uyar — eğitim-alt p(doğru) K = 10/100/200'de 0.78/0.49/0.21, doğrulama marjı LS-optimumunun %70'inden %17'ye ve ≈ 0'a iner — ve head'in gradyan kaynaklı adım-başı güncellemesi yarıya düşer (lr·‖g‖/‖w‖ oranı 0.52); head-lr ∝ K (RC) uyumu kısmen geri getirir (eğitim p(doğru) +8.5 / +11.8 pp, val p(doğru) +5.4 / +8.2 pp, marj +0.18), ama bunu güncelleme büyüklüğünü K = 10 düzeyine eşitleyerek değil onu 1.7–1.8× aşarak yapar (ön-kayıtlı P2 YANLIŞLANDI; P3a–P3d DESTEK)." (kanıt: MEK-son-*-egitim_alt_notta_p_dogru_ort, MEK-P3b-recete, MEK-oran-saf_gradyan-*, MEK-P3c-*-recete, MEK-oran-RC_B0c10-rel_dw-*, MEK-P2-*-recete, MEK-P3a/P3d-*)
- UYARI (yazarlar için): "head-özgü" iddiası ölçülü yazılmalı — P1c c100 0.617 > 0.6 YANLIŞLANDI, tiny 0.554 DESTEK; gövde ‖g‖/‖w‖ oranı 1.10
  vs head 0.53 (MEK-betimsel-P1e-govde, MEK-betimsel-P1e). P2t-tiny değeri sayı olarak KULLANILMAZ (payda ≈ 0; MEK-P2t-tiny-recete yalnız durum).

## Tablolar (`evidence/tables/`, üretici `evidence/scripts/build_tables.py`)

| Dosya | Etiket | İçerik | ana_mesaj (gövdede anlatılacak) |
|---|---|---|---|
| `tablo1_kol_dogruluk.tex` | `tab:kol-dogruluk` | Kol × bütçe test doğruluğu (CIFAR-100 ½T/T/2T + Tiny/IN32), ort ± std; renk: B0'a karşı eşli GA (PH-* post-hoc betimsel + AILE/KESIF) | "R, beş hücrenin üçünde en yüksek ortalamaya sahiptir (½T 68.12, T 72.87, Tiny 50.70); 2T'de B2 (74.77 vs 74.71) ve IN32'de B2-aktarım (61.67 vs 61.57) sayıca öndedir ama fark GA içinde sıfırla uyumludur." (ACC-*, KESIF-R-B2-G2, AILE-H_P9) |
| `tablo2_birincil_aile.tex` | `tab:birincil` | H_P1–H_P9: fark, bootstrap GA, p_Holm, d_z, karar | "7/9 doğrulandı; H_P1 anlamlı-marj-altı, H_P9 desteklenmedi." (AILE-*) |
| `tablo3_kart_kararlari.tex` | `tab:kartlar` | K4 karar satırları (val): mutlak Δ + göreli Δ/err_B0 + karar | "Mutlak ölçekte TUT çıkan epoch kartı (H03, +3.00 pp) göreli ölçekte ÖLDÜR olur (H03b r̄ = 0.098): epoch 'kaybı' ölçek yapıntısıdır; gerçek bozulma head-lr/batch/global-lr'dedir." (KART-*) |
| `tablo4_replikasyon.tex` | `tab:replikasyon` | rep94 93.99 ± 0.14 (n = 27) ve rep94muon 94.01 ± 0.12 (n = 12) vs literatür 94.01 (literatür değerleri `kaynak: literatur`) | "Taban çizgisi CIFAR-10'da literatür değerini ±0.26 pp tolerans içinde tekrarlar (YEŞİL)." (REP-*, LIT-airbench94*) |
| `tablo5_b2_vs_r.tex` | `tab:b2-vs-r` | B0 / R / B2 koşan yapılandırmaları ve B2/R oranı | "Eşit-bütçe TPE, kuraldan bağımsız olarak head-lr çarpanını 10.28 (R: 10) ve batch'i 512 (R: 512) buldu; global lr'de ise R'nin 0.14 katını seçti — kuralın iki sürücüsü bağımsız aramayla destekleniyor, 'zayıf B2' itirazına yanıt." (KONF-*) |
| `tablo6_deney_kaydi.tex` | `tab:deney-kaydi` | Faz × koşum / rc≠0 / GPU-sa | "Toplam 2296 koşum, 76.66 GPU-sa; testin açıldığı K5 fazı 836 koşum (%37.0 GPU-sa); 3 başarısız koşum." (KAYIT-*) |
| `tablo7_yakin_kopya.tex` | `tab:yakin-kopya` | H_P1–H_P4 farkları, dört yakın-kopya alt kümesinde | "1223 yakın-kopya test görüntüsü çıkarılınca hiçbir birincil fark yön/karar değiştirmez (H_P1 0.14 → 0.18 pp, hâlâ δ altı)." (YK-*, AILE-H_P1–4) |
| `tablo8_flop.tex` | `tab:flop` | Kol × FLOP/epoch/adım/süre/doğruluk (F8'in sayısal eşi; ek) | F8 ile aynı. (FLOP-*, SURE-*, ACC-*) |
| `tablo9_hata_kirilim.tex` | `tab:hata-kirilim` | R − karşıt: doğruluk, kaba doğruluk, süper-içi/arası hata, NLL, ECE | "½T'de R'nin B2'ye kazancının %83'ü süper-sınıflar arası hatadaki azalmadan gelir (20 süper-sınıfın 19'unda GA > 0); T_94 ve 2T'de R, B2'den biraz daha kötü kalibredir (ECE +0.69 / +0.90 pp) — ön-kayıtlı bayrak eşiğinin (ECE artışı > 5 pp) altında, Sınırlılık'ta yazılır." (KIR-*, SUPER-G05-R-B2-*, derivations.md) |
| `tablo10_ek_k_taramasi.tex` | `tab:ek-k-taramasi` | EK H_E1–H_E6 (Holm-6, n_c = 500): fark, bootstrap GA, p_Holm, d_z, karar; Tablo 2 ile aynı sütun düzeni ve renk kuralı (‡ = GA ⊂ ±δ) | F6 ile aynı sayılar — yazar ya bu tabloyu ya F6'yı (ya da ikisini) seçer; ÇOĞALTMA uyarısı: ikisi birlikte girerse metin sayıları bir kez yazar. Alternatif: bu 6 satır Tablo 2'ye `\midrule` ile ikinci blok olarak eklenebilir (dipnotta Holm-9 / Holm-6 ayrımı şart) — üretici `build_tables.py` Tablo 10 bölümündeki yorum. (EK-AILE-*) |

Tur 2 (2026-11-01): Tablo 2 ve Tablo 10 dipnotlarında bootstrap "$B = 10\,000$" → "$N_{\mathrm{boot}} = 10\,000$" (T2-K1); Tablo 6'da "$T_{94}^{h}$" → "$T_{94}^{\mathrm{hedef}}$" (T2-K2). Üretici `build_tables.py`; tablo önizlemesi Overfull 0, `tablo_duzen.py` rc 0. Tablo 8'e EK satırı EKLENMEDİ; isteyen yazar için kayıtlar hazır: `EK-FLOP-{in32_50,in32_100n500,in32_200}-{R,B2akt,B0}`, `EK-FLOP-oran_R_{B2akt,B0}-*` (R/B2-akt = 1.000 her K; R/B0 = 1.091/1.091/1.099), `EK-ADIM-*`, `EK-SURE-kol_medyan-*`.

## Kullanılmayan / bilinçli dışarıda bırakılanlar
- §A2 nitel panel: görüntü üreten yöntem değil → uygulanmaz (figure-plan.md).
- Literatür karşılaştırma değerleri (airbench96 CIFAR-100 79.27/79.76, ResNet-18 77.54) evidence.json'da `kaynak: literatur`; hiçbir
  sayısal karşılaştırma tablosunda kendi ölçümlerimizle yan yana DEĞİL (yalnız Tablo 4 replikasyon kapısı istisnası, dipnotlu).

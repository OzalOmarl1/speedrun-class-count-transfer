# K5 Başarım Kararı — 2.6 (2026-10-27)

Kaynaklar: `sonuclar/tahlil-k5.md` (birincil aile + ikincil), `sonuclar/k5/aile.json`, `sonuclar/leaderboard.csv` (test, kol başına),
`sonuclar/leaderboard_karsilastirma.csv` (eşleştirilmiş farklar), `sonuclar/ablasyon.csv` (K5 test ablasyonu), K4 val tahlilleri
`sonuclar/tahlil-tur1.md`, `tahlil-tur2-3.md`, `tahlil-tur4.md`, replikasyon `sonuclar/replikasyon_rep94.md` (YEŞİL 93.99 %).

## 1. Üç çıkış için kanıt

| Çıkış | Koşul | Durum |
|---|---|---|
| **A. GEÇTİ** | kazanan test'te baseline'ı eşleştirilmiş testte anlamlı + pratik marjla geçer; kırmızı bayrak yok | **Kısmen:** R, naif portu (B0) CIFAR-100 (+2.63 pp), Tiny (+6.33), IN32 (+0.84) testlerinde δ üstü geçer; eşit-bütçe TPE'ye (B2) karşı süre–doğruluk eğrisinde (Pareto A) +0.38 pp üstün; Tiny'de B2-aktarımı +0.44 pp geçer. T_94'te B2'ye fark +0.14 pp (anlamlı, δ altı); IN32'de B2-aktarıma denk. |
| B. GEÇEMEDİ, ANLAŞILDI | kazanç yok ama mekanizma açık | Uygulanmaz (kazanç var); ama analiz katkısı (bileşen aktarımı, bütçe bağımlılığı H_P5) A'yı destekler. |
| C. TEKRARLANAMADI | replikasyon SARI/KIRMIZI | Uygulanmaz (rep94 YEŞİL 93.99 % vs literatür 94.01 %). |

Kırmızı bayrak denetimi (ilke 14): en büyük etki H_P3 (R − ResNet-18 @52 s = +26.6 pp) — kısa bütçede ResNet-18'in 46 %'da kalması
beklenen (airbench'in varlık nedeni; ResNet-18 CIFAR-100'de ~76–78 % için yüzlerce epoch ister); bağlam karşılaştırması, ana iddia değil.
B0'a göre kazançlar (2.6 pp CIFAR-100 T_94; Tiny 6.3 pp) K4 val ölçümleriyle aynı büyüklükte (tahlil-tur4: B @T vs B0 vekil +2.69 pp val)
→ val–test tutarlı, sızıntı izi yok. R − B2 farkları literatür ölçeğinde (HPO vs ilkeli kural ~0–1.5 pp).

## 2. Seçilen çıkış

**A (sınırlı) — "ilkeli uyarlama kuralı + aktarım analizi" makalesi.** Seçim: şef, kullanıcının tam otonomi talimatıyla
("soru sormadan önerileni uygula", 2026-10-25/27); AskUserQuestion yerine öneri uygulandı (kayıt `orkestrasyon_durumu.md` 10-27).

**Tez (tek cümle):** CIFAR-10 hız reçeteleri CIFAR-100'e naif taşındığında kayıp kısa bütçede en büyüktür ve bütçe arttıkça
(göreli ölçekte de) küçülür; sınıf sayısı K'ye bağlı, katsayısı CIFAR-100'de bir kez belirlenen üç sürücülü ön-kayıtlı bir kural
(son katman lr ∝ K, batch, global lr) aynı süre bütçesinde naif portu her veri setinde geçer, eşit HPO bütçeli Bayesçi aramayla
süre–doğruluk eğrisinde üstün (avantaj kısa bütçede; T_94'te pratikte denk) ve hiç hedef-araması yapmadan Tiny-ImageNet32'de
aktarılan aramayı geçer, ImageNet32-100'de ona denktir.

## 3. Katkı listesi (Giriş itemize'ı buradan doğar; abartısız)

1. **Bileşen düzeyinde aktarım analizi:** hangi airbench bileşeninin CIFAR-100'de bozulduğu ve hangisinin aktarıldığı, ön-kayıtlı
   tek-değişkenli kartlarla (K4, val; kart kararları `hipotezler/H*.md` Sonuç + `tahlil-tur1/2-3/4.md` — yazımda oradan alınır)
   + K5 test ablasyonu (batch +1.27 pp, head-lr +1.37 pp, lr −0.05 pp, n = 10).
2. **Bütçe bağımlılığı:** aktarım kaybı ½T_94'ten 2T_94'e göreli hata ölçeğinde 7.4 % puan azalır (H_P5, n = 69, p_Holm 1e-51);
   mutlak ölçekte 3.5 pp.
3. **Ön-kayıtlı uyarlama kuralı R(K, T):** CIFAR-100 test'te B0'ı +2.63 pp geçer; eşit-bütçe TPE'ye karşı Pareto A = +0.38 pp
   (½T_94'te +1.32 pp, T_94 +0.14, 2T_94 −0.08); hedef-araması olmadan Tiny'de B0 +6.33 / B2-aktarım +0.44 pp, IN32'de B0 +0.84 pp.
4. **Protokol:** eşit süre bütçesi (CUDA-event, ±%5 bant, termal geçerlilik), val/test ayrımı (test bir kez), mühürlü ön-kayıt
   (sha256), tek Holm ailesi; hız-koşusu literatüründeki örtük test ayarına karşı yeniden-üretilebilir şablon.

## 4. Sınırlılıklar taslağı

- T_94'te R − B2 = +0.14 pp: pratik marjın altında → "R B2'yi geçer" iddia edilmez; avantaj yalnız kısa bütçede.
- IN32-100'de R ≈ B2-aktarım (H_P9 desteklenmedi) → hedefte genel üstünlük iddiası yok.
- B2-hedef (Tiny) azaltılmış bütçe (8 GPU-sa tavan, 62/224 deneme) → "R hedefte ayarlı B2'yi geçer" yalnız keşif, bu sınırla.
- Tek donanım (RTX 4050 Laptop, turbo kapalı) → mutlak süreler A100 literatürüyle kıyaslanamaz; yalnız göreli süre/oranlar.
- Çıkarım eğitim rastlantısallığı üzerinedir (n = 40 / 69 seed), sabit test kümesine koşulludur.
- Kural CIFAR-100'de kalibre edildi; hedefler K = 100 (IN32) ve K = 200 (Tiny); daha uzak K/çözünürlük denenmedi.
- Ablasyonlar n = 10 (keşif); lr sürücüsünün T_94'te katkısı sıfırla uyumlu.

## EK notu (2026-11-01, şef) — ImageNet32 sınıf-sayısı taraması
- Ek ön-kayıt (hipotezler/EK-ONKAYIT-IN32-200.md; mühür sonuclar/muhur/EK-MUHUR-IN32.json, 2026-10-27 20:44) K5 test sonuçları görüldükten SONRA yazıldı, ilk EK koşumundan önce mühürlendi; ayrı Holm-6.
- Tahlil BİR KEZ (sonuclar/ek_in32/tahlil-ek-in32.md, 2026-10-29 12:01): 5/6 doğrulandı. R−B0 her K'da (+2.26/+2.62/+6.00 pp); R−B2-akt K=50 +0.66, K=200 +0.52 doğrulandı; K=100@500 −0.04 desteklenmedi (GA ⊂ ±δ, betimsel).
- Çıkış A (sınırlı) DEĞİŞMEDİ: tez "kural kısa bütçede ve hedef K'si B2'nin ayarlandığı K'dan (100) uzaklaştığında aktarılan aramayı geçer; aksi hâlde ondan ayrışmaz" biçiminde koşullu kalır; genel "R B2'yi geçer" iddiası yok.

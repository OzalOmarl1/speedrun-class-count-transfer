# TASLAK — tur 2 hazırlığı revizyonu (2026-10-19, tur 1 bitti, tur 2 koşulmadı); şef onayı bekliyor; mühürlenmedi

# Hipotez Sıralaması — K4 tur 1–4 (bileşen-aktarım kartları H01–H09, H03b, H05b, H07b)

*hipotez-tasarimcisi; ilk sürüm 2026-10-12 (hafif mod), K3.5 revizyonu 2026-10-19 (yedek `SIRALAMA.md.k35_oncesi.bak`), **tur 2 revizyonu
2026-10-19 akşam** (yedek `SIRALAMA.md.tur2_oncesi.bak`; değişen yerler `[R-T2]`). Tur 1 (H03 + H03b/H07b analizleri, H09 + koşullu
ablasyon, H05) koşuldu: `k4-tur1-v2` 153/153, `k4-tur1-dogrulama` 31/31. Kararlar resmî olarak `sonuclar/tahlil-tur1.md`'de verilir (henüz
yazılmadı). Bu revizyon şefin ön sayılarıyla çalıştı (`orkestrasyon_durumu.md` 17:21/18:07). Bütün kartlar B0-köklüdür (tek-boyutlu duyarlılık
= katkı (i) ablasyon ağacı). Tek istisna **H05b**: H05'in uzatmasıdır, ebeveyni `H05_hl10`'dur. TUT bileşenlerin birleşimi ayrı bir
**birleşim kartıyla** kurulur (M2). Hiçbir kart protokol/veri değiştirmez → "KULLANICI ONAYI GEREKİR" işaretli kart YOK. Ön kayıt değişiklik
önerileri `ON-KAYIT-ONERILERI-TUR2.md`'de. Hesaplar elle (kabuk aracı yok).*

## 1. Ortak tasarım (bütün kartlar)
- **Seed blokları:** tarama **100–104** (5); doğrulama **200–214** (15). Ebeveyn `B0_ab94` 100–104 ∪ 200–214'te koşuldu (tur 1, **20 koşum**,
  bütün kartlarca paylaşılır, yeniden koşulmaz). Birleşim kartı taze seed **300–314**. Ön-uçuş/duman/sürüklenme kontrolü 900–901 (N_dev dışı).
  Güç (σ_d = 0.50, %80, eşleştirilmiş t, α=0.05): n=15 → MDE ≈ 0.39 pp; tek seviyeli kartlarda n=20 → 0.33 pp. `[R-T2]` Tur 1'de ölçülen
  eşleştirilmiş sd 0.26–0.43 pp (< 0.50 planlama). MDE'ler planlama değeriyle bırakıldı, σ̂_d mühürde §5 kuralıyla yeniden ölçülür.
- Karar: tarama max Δ̄ ≤ 0 → ÖLDÜR; doğrulama Δ̄ ≥ +0.3 pp VE eşleştirilmiş t p < 0.05 → TUT; aksi ÖLDÜR. Süre değiştiren kartlar (H03, H04,
  H07b) H03 epoch-sınırına karşı "sınır fazlası" ile karar verir. H09 sabit süre T_94'te (Φ_T doldurucu) ebeveynle doğrudan kıyaslanır.
  K4 kararları **keşif** düzeyindedir, doğrulayıcı testler yalnız K5'te (ON-KAYIT §5).
- **Ölçek kuralı:** CIFAR-100 hata ölçeği CIFAR-10'un 5.08 katı → "epoch bozuldu" iddiasının birincil kararı göreli hatada (H03b).
  D_c tablosunda her kart için Δ (pp) yanında Δ/err̄_B0 (göreli) sütunu raporlanır. "Görülmemiş" eşikleri CIFAR-100 ebeveyn tabanına göre denetlenir.
  `[R-T2]` H05 deneyiminden ders: kaynaksız "×2" tavanı gerçek bir etkiyle aşılabildi (+2.53 pp, n=2; `sonuclar/beklenti-ihlali.md`). Yeni
  kartlarda eşik ölçülmüş eğriden türetilir (H05b). Eski kartların eşikleri (kart üstü) değişmez. Tetiklenirse önceden hazır 5 hipotezli
  denetim + ebeveyn s900 tekrarı uygulanır.
- "ÖLDÜR" bu kartlarda başarısızlık değil bulgudur: "bileşen aktarılıyor (bozulma < 0.3 pp)". Katkı (i) tablosu D_c'leri her iki karar için yazar.
- Bütün kartlar `--norm kaynak` (H01 hariç). `--isinma-birak` varsayılan.
- **GPU-saati hesabı:** duvar saati = zamanlanan süre + koşum başı ek yük o(E) ≈ 30 + 0.75·E s (KAL2). Bir T_94 koşumu ≈ 89.8 s duvar. Belirsizlik
  ±5 s/koşum → K4+B2'de ≈ ±1.3 GPU-sa.
- `[R-T2]` **Oturumlar arası sürüklenme kontrolü:** tur 2+ kartları tur 1'in ebeveyn koşumlarıyla eşleştirilir (ebeveyn yeniden koşulmaz).
  Her tur kuyruğunun ön-uçuş aşamasına N_dev dışı 1 `B0_ab94` s900 tekrarı eklenir (tur 1 değeri 0.6920, \|Δ\| ≤ 0.006; k4-h05-kontrol kuralı).
  H05b için ayrıca 1 `H05_hl10` s900 tekrarı (0.7210). Aşılırsa DUR + şef teşhisi.

## 2. Öncelik tablosu `[R-T2]`

Puan = (beklenen kazanç sınıfı × başarı olasılığı sınıfı) / maliyet sınıfı. Y=3, O=2, D=1. Maliyet duvar GPU-sa: D ≤ 0.6, O 0.6–1.2, Y > 1.2.
**Olasılık sınıfı tasarımcının öznel önselidir (ölçüm değil).** Eşit puanda sıra: (1) bağımlılık, (2) kural bilgisi, (3) mekanizma desteği.

### 2a. Tur 1 — koşuldu (ön sayılar, şef; eşleştirilmiş vs `B0_ab94` 69.52 %, seed 200–214; karar tahlil-tur1.md'de)
| Kart | Ön sayı | Kart kuralının ön okuması | Tur 2'ye etkisi |
|---|---|---|---|
| H03 epoch (+H03b, H07b) | 0.5× −8.05, 0.75× −2.62, 1.5× +1.97, 2× +3.00, 3× +3.33 pp (sd 0.26–0.43, n=15) | mutlak/göreli karar ve H07b tahlilcide | H04 sınırı hazır (tur 3); H10 tetikleyicisi (2× logit boşluğu ≥ 5.69) tahlilde hesaplanır |
| H09 b512 @T_94 | +0.753 pp (sd 0.37, n=15, t=7.8). Ablasyon b512 @9.9 ep ≈ +0.37 (ara n=10) | TUT (ön). Ablasyon kararı (Δ_A ≥ 0.3, p<0.05) tahlilde | Batch'in Ψ'ye girişi (§3.2 koşulu) ablasyona bağlı |
| H05 head lr | tarama (n=5): m 0.25 −5.91, 0.5 −2.39, 2 +1.13, 4 +1.75, 10 +2.32 (monoton) → doğrulama m=10 ≈ +2.47 (ara n=10, sd 0.40) | TUT (ön). **Optimum ızgara kenarında** | **H05b** (uzatma); B2 head_lr üst sınırı |

### 2b. Kalan kartlar (tur 2–3)
| Sıra | Kart | Aile | Hedeflenen zayıflık | Beklenen kazanç (kaynak) | Kazanç | Olasılık (öznel) | Koşum (N_dev) | GPU-sa (duvar) | Maliyet | Puan | Kural bilgisi | Bağımlılık |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **H02** label smoothing | A5 | Z5 az-güven (F3 zayıfladı) | \|Δ\| ≲ 0.6 pp (Müller 2019 T2) | O | O | 45 (tarama ÖLDÜR: 30) | 1.12 (0.75) | O | 2.0 | K terimi; F3 yanlışlama testi | H05 ile mekanizma örtüşmesi → birleşimde "− LS" adayı (ON-KAYIT-ÖN.-TUR2 m.5) |
| 2 | **H08** global lr | A1 | Z1/Z3 | ≈0 (Chrabaszcz 2017) / rakip: lr ≥ √2× | O | O | 35 (20) | 0.87 (0.50) | O | 2.0 | B2'nin nereden kazandığı; lr sürücüsü | **§12-I sürücü ataması koşumdan ÖNCE** (öneri K) |
| 3 | **H05b** head lr m ∈ {20, 40, 80} (YENİ, ebeveyn H05_hl10) | A11/A1 | Z5 + H05 kenar optimumu | D vs m=10: [−1.0, +0.6] pp (türetilmiş, iki model); birincil öngörü ÖLDÜR (plato → a=1) | D | D (≈0.25) | 15 (+15 koşullu) | 0.37 (+0.37) | D | 1.0 | **a üssü** (R'nin K terimi, Tiny ekstrapolasyonu) | **B2 head_lr üst sınırı mühürden önce buna bağlı**; H05 TUT ön koşulu |
| 4 | **H01** normalizasyon | A7 | — (kontrol) | ≈0 (mekanizma) | D | D | 20 | 0.50 | D | 1.0 | Kontrol | — |
| 5 | **H06** cutout {4, 8} | A3 | Z7 | negatif-sıfır (Arazo T6; KAL2 c12) | D | D (çok düşük) | 25 (beklenen 10) | 0.62 (0.25) | D | 1.0 | n_c teriminin tek adayı | — |
| 6 | **H04** genişlik | A6/A11 | Z1 | izole kaynak yok; C10 birleşik +0.96 | O | D | 45 | 1.75 | Y | 0.67 | genişlik → T mi K mı | H03 ✓ (koşuldu) |

Eşit puan (1.0) çözümü: **H05b > H01 > H06.** (1) Bağımlılık: B2'nin `head_lr_mult` üst sınırı (adalet, mühür öncesi) ve R'nin K teriminin
üssü H05b'ye bağlı. H01 ve H06'ya hiçbir şey bağlı değil. (2) Kural bilgisi: H05b, R'nin en büyük ölçülmüş bileşeninin (+2.47 pp)
ekstrapolasyon üssünü belirler. Bir hedefte (Tiny, K=200) yanlış a, H_P6/H_P8'i doğrudan etkiler. Eşit puan (2.0) çözümü H02 / H08 arasında
fark yaratmaz (ikisi de tur 2). Kuyrukta seed-öncelikli serpiştirilirler (§3).

## 3. Tur planı `[R-T2]` (tur başına ≤3 koşumlu kart; konu.md: tur ≤ 8, tur başına ≥5 seed)
- **Tur 1 (BİTTİ):** H03 (+ H03b, H07b analizleri), H09 (+ koşullu ablasyon koşuldu), H05 + ebeveyn B0_ab94 (20). Gerçek ≈ **5.5 GPU-sa**
  (şef: k4-tur1-v2 4.68 sa + k4-tur1-dogrulama 0.74 sa + k4-h05-kontrol. İlk durdurulan k4-tur1 denemesi (12:21–12:39, ≈0.3 sa) dahil
  değilse ≈5.7, şef kesinleştirir). N_dev +170.
- **Tur 2: H05b, H08, H02** (ayrıntı `TUR2-PLAN.md`). **≈2.74 GPU-sa N_dev + 0.27 N_dev dışı ≈ 3.0 (en kötü); beklenen ≈2.5.**
  Eski plan "H02, H08, H01" idi. Değişiklik: **H05b girdi, H01 tur 3'e indi.** Gerekçe §2b eşit-puan çözümü. H01 ≈0 beklenen bir kontrol
  kartı, bir tur ertelenmesi bilgi kaybettirmez. H05b'nin sonucu ise B2 uzayı ve R'nin üssü için mühürden önce gerekli.
  - **Ön koşullar (koşumdan ÖNCE):** (a) tahlil-tur1'de H05 TUT (yoksa H05b kapanır ve tur 2 = H08, H02, H01 olur); (b) §12-I global lr sürücüsü
    şef tarafından atanmış (öneri K; `ON-KAYIT-ONERILERI-TUR2.md` madde 3); (c) B2 `head_lr_mult` üst sınır formülü u = max(10, 2·m*)
    onaylanmış (madde 1). (c), H05b'nin sonucu görülmeden sabitlenmelidir.
  - **H02 ebeveyni: B0_ab94 KALIR** (H05'li ebeveyne TAŞINMAZ). Gerekçe: H02 kartı "Revizyon (tur 2 …)". Kısaca D_c'nin B0-köklü LS satırı,
    F3'ün B0 ölçeğindeki tanımı, ve tur içinde m*'ın H05b ile kayabilmesi. Aynı mekanizma (logit ölçeği/güven) riski birleşim kartında
    zorunlu "TUT − LS" adayıyla ele alınır. Tek değişken kuralı korunur: ebeveyn DEĞİŞMEDİ.
  - **H08 ebeveyni: B0_ab94 KALIR.** lr × batch ve lr × head-lr birleşimde.
  - **H05 × H09 ve H05 × H03 etkileşimleri → birleşim kartı** (ikisi de tek başına TUT; M2). Birleşim kartı her G noktasında koşulduğu için
    H05 × bütçe etkileşimi kendiliğinden ölçülür. Ayrı etkileşim kartı YAZILMAZ: bütçe (§4) ve tur kotası bir kart daha taşımıyor. Birleşim,
    bileşenler arası çıkarmalı adaylarla aynı soruyu daha ucuza yanıtlıyor.
- **Tur 3: H04, H06, H01.** **≈2.88 GPU-sa N_dev + 0.31 dışı** (H06 taramada ÖLDÜR alırsa −0.37). Koşullu: H10 (ε × bütçe; tetikleyici
  aşağıda) tur 3'te 4. kart olamaz (kota 3) → tetiklenirse H01'in yerine geçer, H01 yedeğe düşer.
- **Tur 4: kural-adayı birleşim kartı** (yazılmadı; sıradaki boş id'yi alır). Yalnız tur 1–3'te TUT alan bileşenler (M2), G = {½,1,2}·T_94 ×
  15 taze seed (300–314), ≤3 aday. Önceden yazılı aday kuralı: H02 ve H05/H05b birlikte TUT ise bir aday "TUT − LS" (fark < 0.3 pp →
  LS'siz aday). **≈3.74 GPU-sa N_dev + 0.13 dışı.** §4 tavanı aşılırsa aday sayısı 3 → 2.
- **K4 durma kuralı notu (ON-KAYIT-ONERILERI-TUR2 madde 6, ŞEF):** tur 2 ve tur 3 +0.3 pp'lik iyileşme getirmeyebilir (H05b plato, H06
  ÖLDÜR öngörüleri). Kural tetiklenirse birleşim kartı yine koşulur (R'nin kurulumu), sonra mühür.
- **Tur 5–8 (yedek):** bütçe artık yedek kart TAŞIMIYOR (§4: en kötü durumda tavan +0.9 aşılıyor). Yalnız tavan altında kalan pay ile ve şef
  kararıyla: (1) H10 (tetiklenirse), (2) cutout × 2·epoch (tetiklenirse), (3) K3.5'in diğer adayları.

### Önceden yazılı tetikleyiciler (değişmedi; K3.5 sonrası, koşumdan önce)
- **H10 — ε × bütçe etkileşimi (ayrı kart, YAZILMADI):** H03'ün 2× seviyesinde (seed 200–214) doğru tahminlerde medyan logit boşluğu
  ≥ 0.95 × 5.99 = **5.69** **VEYA** H02 TUT alırsa yazılır: ebeveyn `H03_ep2x`, değişen tek şey ε (H02 tarama argmax seviyesi), 15 seed
  (200–214) → ≈0.62 GPU-sa (+ B2 aynası 0.62). `[R-T2]` Boşluk değeri tahlil-tur1'de hesaplanır. Tetiklenirse §4 tavanı aşılır →
  birleşim adayları 3 → 2.
- **cutout × bütçe → BETİMSEL (kart değil):** yalnız H06 taramasında en iyi seviye Δ̄ ≥ −0.3 pp çıkarsa yedek sıraya girer.
- **Muon ayrıştırması → BETİMSEL (kart değil).** H09 TUT (ön) ve ablasyonu, muon'un adım-sayısı yorumuna (−2.67 pp, 176 adım) betimsel olarak taşınır.

### Koşullu yeniden sıralama kuralları — uygulama kaydı
- K3.5 kuralları (eksik uyum → H08 yukarı/H06 aşağı; σ_d > 0.4 → doğrulama 15) uygulandı (eski sürüm, yedek dosyada).
- `[R-T2]` Tur 1 sonrası: önceden yazılı yeni bir sıralama kuralı yoktu. Bu revizyondaki değişiklik (H05b girdi, H01 indi) §2 puan tablosuyla
  ve eşit-puan çözümüyle gerekçelendirildi. Gerekçe H05'in **kenar optimumu** ve B2 adaleti bağımlılığıdır, H01'in ya da başka bir kartın
  sonucu değil.

## 4. Bütçe tahmini (GPU-saati) `[R-T2]`

Yöntem §1. **Hesap elle** (kabuk aracı yok). Şef `n_dev_say.py` (N_dev, geliştirme GPU-sa, G süre listesi) ve `b2_tpe.py pareto-pay` ile
doğrular. "N_dev" sütunu ON-KAYIT §2.3 sayım kuralına girer (ön-uçuş 900–901, duman, sürüklenme kontrolü HARİÇ; KAL2 ek-dahil).
Tavanlar (konu.md, KULLANICI KARARI (3) 2026-10-19): **K4 + B2 ≤ 30 GPU-sa** (değişmedi); **toplam ~75 GPU-sa** (B2-hedef Tiny ≤ 8 dahil).
Seed blokları: tarama 100–104, doğrulama **200–214**, birleşim 300–314.

| Kalem | Koşum (N_dev) | Duvar GPU-sa | G (½T/T/2T) | Durum / dayanak |
|---|---|---|---|---|
| KAL2 ek-dahil (K3'te koşuldu; yalnız B2 aynası için sayılır) | 47 | 0.96 | 30/13/4 | gerçekleşti (ON-KAYIT §2.3) |
| **Tur 1** sayılan: B0 20, H03 75, H09 20, H05 25+15, H09 abl. 15 | 170 | ≈5.0 (plan 4.92) | 15/110/45 | gerçekleşti. N_dev-dışı kısım (14 duman/ön-uçuş, m=1 kontrolü) ≈0.5 → tur 1 toplam ≈5.5 |
| **Tur 2** H05b (3×5 + koşullu 15) | 15 (+15) | 0.37 (+0.37) | T | 89.8 s/koşum |
| Tur 2 H08 (4×5 + 15) | 35 | 0.87 | T | idem |
| Tur 2 H02 (6×5 + 15) | 45 | 1.12 | T | idem |
| Tur 2 N_dev dışı (duman 3, ön-uçuş 6, sürüklenme 2) | (11) | 0.27 | — | 11 × 89.8 s |
| **Tur 3** H04 (3 × 15) | 45 | 1.75 | 0/15/30 | 39.35/101.60/139.64 s + 41.4/48.4/50.2 s |
| Tur 3 H06 ({4,8}×5 + 15) | 25 (beklenen 10) | 0.62 (0.25) | T | — |
| Tur 3 H01 (5 + 15) | 20 | 0.50 | T | — |
| Tur 3 N_dev dışı | (9) | 0.31 | — | H04 w2 3 × 189.8 s + 6 × 89.8 s |
| **Tur 4** birleşim (3 aday × G × 15) | 135 | 3.74 | 45/45/45 | 59.8 + 89.8 + 149.7 s / aday-seed |
| Tur 4 N_dev dışı | (3) | 0.13 | — | 2T × 3 |
| **Geliştirme (N_dev) toplamı — en kötü** | **552** | **15.31** | **90/338/124** | KAL2 dahil |
| **K4 GPU'su (KAL2 hariç, N_dev dışı dahil) — en kötü** | | **15.56** | | 5.5 + 3.01 + 3.18 + 3.87 |
| **B2** (N_B2 ≥ 552; GPU-sa ≥ 15.31; her G payı ≥ 70 → taban eki yok) | ≥552 | **15.31** | 90/338/124 | N-eşitliği tek başına 15.08 verir, GPU-sa eşitliği bağlar. Deneme sayısı (N−50)/2: ½T 20, T 144, 2T 37 |
| **K4 + B2 — en kötü** | | **≈30.9** | | **tavan 30 → +0.9 aşım** |
| **K4 + B2 — beklenen** (H05b doğrulamasız olasılık ≈0.75; H06 tarama ÖLDÜR) | N_dev ≈ 526 | **≈29.6** | | ✓ (pay 0.4) |
| K4 + B2 — alt sınır (tur 2–3'te bütün taramalar ÖLDÜR) | N_dev ≈ 492 | ≈27.9 | | — |
| K4 + B2 — en kötü, birleşim 2 adaylı | N_dev 507 | ≈28.3 | | önceden yazılı aşım adımı |

- **Aşım sırası (önceden yazılı, değişmedi + açıklık):** tur 4 başında gerçekleşmiş N_dev/GPU-sa ile yeniden projeksiyon. > 30 ise
  (1) yedek yok (zaten), (2) birleşim kartı 3 → 2 aday (−1.25 geliştirme, −1.25 B2, −0.04 dışı). **B2'nin bütçesi KISILMAZ.** H10 tetiklenirse
  (+0.62 + 0.62) aynı adım zorunlu olur.
- **Eski tahminle fark (K3.5 planı 28.2 / KAL2 ile 29.2):** geliştirme +0.83 (H05b +0.75, tur 1 gerçek +0.08), N_dev dışı +0.28 (tur 1 gerçek
  ön-uçuş/kontrol/H05 denetimi), B2 +1.52 (KAL2 ek-dahil +0.96, H05b aynası +0.75, eski ½T taban eki −0.27 artık gerekmiyor, +0.08).
- **N_dev ara sayımı (elle):** tur 1 sonu **217** (170 + KAL2 47); tur 2 sonu 282–327; final en kötü 552 / beklenen ≈526.
- **B2 cömertlik etkisi (tur 2):** tur 2'nin bütün N_dev koşumları T_94'te → B2 T payı +65…+110 değerlendirme (+33…+55 deneme × 2 seed),
  B2 GPU-sa +1.6…+2.7. H05b ayrıca B2 head_lr uzayını u = max(10, 2·m*)'a genişletir (ON-KAYIT-ONERILERI-TUR2 madde 1).

**Bağlam — K5 (ön kaydın bütçesi), aynı ek yük modeliyle:** CIFAR-100 test R, B0, B2 × G + B1@T_94; Tiny ve IN32-100 × 3 kol; ablasyon ≤5 × 10 seed @T_94.

| K5 n (kol başına) | CIFAR-100 | Tiny | IN32-100 | Ablasyon | **K5 toplam** | + B2-hedef Tiny (≤8; KULLANICI KARARI (3): ~75 tavanının içinde) |
|---|---|---|---|---|---|---|
| 40 (KULLANICI KARARI (3)) | 11.55 | 5.07 | 6.37 | 1.25 | **24.2** | 32.2 |

**Genel toplam `[R-T2]`:** K3 fiilî ≈ 12.7 + K4/B2 (en kötü 30.9 / beklenen 29.6) + K5 24.2 + B2-hedef ≤ 8 = **75.8 (en kötü) / 74.5
(beklenen)** — tavan ~75. En kötü durumda +0.8 → konu.md gereği **kullanıcıya bildirilir**. Birleşim 2 adayla 73.2. Şefin açık sorusu (H_P5 için
G-uç kollarını 74 seed'e çıkarmak, ≈ +4 GPU-sa) bu toplama dahil DEĞİL.

## 5. Öldürülen / kapanan kartlar
- **H07 — koşulmadan kapandı (2026-10-19):** "görülmemiş" eşiği g ≥ 1.6 pp ebeveyn tarafından zaten aşılıyordu (K3 B0_ab94 n=5: g = +1.78,
  GA [+1.15, +2.42]) → yerini **H07b** aldı. D_c yok. id H07 yeniden kullanılmaz.
- `[R-T2]` Tur 1 kartlarının (H03, H03b, H07b, H09, H05) kararları `sonuclar/tahlil-tur1.md`'de verilir. ÖLDÜR alan kart olursa buraya
  "H0x öldü çünkü … (D_c = …, n, p)" biçiminde tahlilci/şef ekler. Bu revizyon hiçbir kartı kapatmadı.
- Açık kart id'leri: H01, H02, H04, H05b (yeni), H06, H08 (koşulmadı). H03, H03b, H05, H07b, H09 koşuldu (sonuç bekliyor).
  **Sıradaki boş id: H10** (ε × bütçe tetikleyicisine ayrılmış). Birleşim kartı ondan sonraki boş id'yi alır. H05b, H05'in uzatmasıdır
  ("b" eki); düzeltmesi gerekirse H05c.

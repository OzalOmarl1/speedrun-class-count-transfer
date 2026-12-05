# ON-KAYIT önerileri — K3.5 sonrası, mühür öncesi (hipotez-tasarimcisi, 2026-10-19)

*`ON-KAYIT-TASLAK.md` DEĞİŞTİRİLMEDİ. Aşağıdakiler şef/kullanıcı onayına sunulan değişiklik önerileridir; her biri hedef bölümü, önerilen
metni, gerekçeyi ve kaynağı verir. Hiçbiri test kümesine ya da hedef-veri (Tiny/IN32) doğruluğuna dayanmaz (o dosyalar açılmadı).
Kaynaklar: `sonuclar/hata-analizi.md` (K3.5), `sonuclar/kalibrasyon/{butce_kalibrasyon,hucre_uygunluk}.json`, `orkestrasyon_durumu.md` (K3),
`hipotezler/SIRALAMA.md` §4 (bütçe hesabı).*

Özet karar tablosu (ayrıntı aşağıda):

| # | Bölüm | Öneri | Onay |
|---|---|---|---|
| 1 | §5 σ_d / n | Planlama σ_d = 0.50 pp, bütçe rezervi n = 40; mühürde σ_d K4'ten (df ≥ 14) yeniden ölçülür; "en kötü kol çifti" K5 kol çiftleriyle sınırlanır | KULLANICI |
| 2 | §5/§4 bütçe | n = 40'ta K5 ≈ 24.2 GPU-sa (tavan 20), genel toplam ≈ 65 (tavan 60) → aşım bildirimi; seçenekler | KULLANICI |
| 3 | §5 seed blokları, §7 | K4 doğrulama 200–209 → 200–214 (15); birleşim kartı 300–314 | KULLANICI (SIRALAMA kuralı tetiklendi) |
| 4 | §6, §11, §5 H_P5 | Göreli hata ölçeği: D_c'de zorunlu sütun; H03b birincil; H_P5'e göreli metrik | ŞEF + KULLANICI (H_P5) |
| 5 | §8, §10, §4 | Derleme durumu kola göre farklı → metin düzeltmesi, sapma satırı, FLOP ekseni Pareto'da zorunlu | ŞEF |
| 6 | §2.3 N_dev | KAL2 CIFAR-100 val doğrulukları okundu → B2 lehine N_dev +47 / +≈1.0 GPU-sa | ŞEF |
| 7 | §3.2 batch satırı, §3.1 geri çekilme | H09 TUT olursa batch'in yeri; IN32-100'de w1×b512 uygun değil | ŞEF |
| 8 | §4, §8, §2.3 `[MÜHÜR-ÖNCESİ]` | K3'le doldurulabilen alanlar (T_94/T_95/T_96, derleme, hücre listesi) | ŞEF |
| 9 | §6, §9 | Kalibrasyon tabanı (az-güven) ve "görülmemiş" eşiklerinin taban denetimi | ŞEF |
| 10 | §10 | Yeni sapma satırları (nondeterminizm, H07 kapanışı, H06 ızgarası) | ŞEF |

---

## 1. §5 σ_d ve K5 seed sayısı n — öneri: planlama n = 40, mühürde K4 ölçümüyle formül

**Ölçülen (hata-analizi §5):** ab94 run-std 0.188 pp (n=5); havuzlanmış run-std (5 airbench kolu) **0.355 pp**, df=20, %95 GA [0.272, 0.513];
kollar arası seed-eşli fark std'si ortalama 0.43 (0.26–0.52); seed eşlemesi varyansı düşürmüyor (kollar arası korelasyon ≤ 0.34) → σ_d ≈ √2·σ.
Formül n = max(25, ⌈((t_{1−α_H/2} + t_{0.80})·σ_d/δ)²⌉), α_H = 0.05/9, δ = 0.3 pp:

| σ_d tanımı | σ_d | n |
|---|---|---|
| Kuralın harfi "en kötü kol çifti" (ab95v2 − ab94, n=5) | 0.52 | 43 |
| √2 × havuzlanmış σ (df=20) | 0.50 | 40 |
| √2 × σ_ab94 | 0.27 | 25 (taban bağlayıcı) |

**Öneri (metin, §5 "Seed sayısı" maddesine ek):** "σ_d mühürde K4 verisinden ölçülür: K5 birincil karşılaştırmalarına karşılık gelen çiftler —
birleşim kartının (R adayı) her G noktasında B0'a karşı seed-eşli farkları (seed 300–314, n=15) ve doğrulanmış kart seviyelerinin B0'a karşı
farkları (seed 200–214, n=15) — içinde en büyük std. Planlama ve bütçe rezervi için σ_d = 0.50 (n = 40) kullanılır."

**Neden 40 (43 ya da 25 değil):**
- **43 değil:** kuralın harfi K5'te hiç bulunmayan bir çiftten (ab95v2 − ab94; farklı reçete, betimsel Pareto noktası) ve n=5'ten geliyor; bu
  tahminin %95 tek yönlü üst sınırı 1.25 pp → n=231 — yani 0.52 ile 0.50 arasındaki fark gürültü. K5'in birincil kolları (R, B0, B2, B2-akt)
  ab94 ailesi; onlar için df=20'lik havuzlanmış tahmin daha uygun.
- **25 değil:** ilk istemin "en az 25" şartı bir **taban**, hedef değil; ön kayıt güç kuralını ayrıca koyuyor. 25'i veren σ_d = 0.27, yalnız
  ab94'ün en düşük std'sine dayanıyor (diğer kollardan farkı anlamlı değil, F≈4, df (4,4)); muon CIFAR-100'de 3.2× varyans artışı gösterdi
  (F=10.4, p<0.01) → R/B2 konfigürasyonlarının B0 kadar kararlı olacağı varsayılamaz. σ_d = 0.50 doğruysa n=25'te δ = 0.3 için güç (Holm
  α_H = 0.0056) yaklaşık %50–60'a düşer (ncp = 0.3/(0.50/√25) = 3.0; kritik t ≈ 2.8–3.0) — hedef %80.
- **40:** havuzlanmış tahmin, kuralın "en kötü çift" ruhuna yakın; K4'te yeniden ölçülünce n kendiliğinden 25–40 bandında herhangi bir değere
  inebilir (ör. σ_d = 0.40 → n ≈ 25). Formül değişmez; yalnız σ_d'nin hangi veriden ölçüleceği netleşir.
- **Yasak hatırlatma (§11):** n'yi bütçeye sığdırmak için σ_d'yi seçmek ya da δ'yı gevşetmek yapılmaz; bütçe sorunu madde 2'de ayrı karar.

## 2. K5 bütçesi — n = 40'ta tavan aşımı (kullanıcıya bildirim)

Aynı ek yük modeliyle (SIRALAMA §4; koşum başı ≈30 + 0.75·E s, KAL2 ölçümü): K5 ≈ **15.6 (n=25) / 24.2 (n=40) / 26.0 (n=43) GPU-sa**; tavan 20.
Genel toplam: K3 fiilî ≈12.7 (kollar 6.6 + kalibrasyon/teşhis 6.1) + K4/B2 ≈28.2 + K5 → **56.5 (n=25) / 65.1 (n=40)**; tavan 60.
Ayrıca KARAR 3'teki B2-hedef Tiny (≤8 GPU-sa) hiçbir bütçe satırında yok → nereye sayıldığı yazılmalı.
Seçenekler (öneri sırasıyla): **(a)** tavan aşımını kullanıcı onaylar (n=40 ile ≈+5 GPU-sa; B2-hedef dahil ≈+13); **(b)** ölçüm dışı ek yük
mühendisliği: epoch-içi değerlendirmeyi kapatmak (zamanlanan bölgenin dışında; sonuç değişmez; ≈0.75 s/epoch ≈ %8 duvar saati) — köprü değişikliği,
şef + CPU testi; **(c)** B2-hedef Tiny'yi K5 dışında, ayrı bir "ikincil" bütçe olarak onaylamak ya da kaldırmak (KARAR 3'ü yeniden açar);
**(d)** K5 kapsamını daraltmak (ör. H_P3'ün B1@T kolunu n=25'te sabitlemek — B1 tek test, rakip lehine değil; kullanıcı kararı).
Önerilmeyen: n'yi formülün altına çekmek.

## 3. §5 seed blokları ve §7 — K4 doğrulama 10 → 15

SIRALAMA §3'te önceden yazılı koşul ("σ_d > 0.4 pp ise doğrulama 10 → 15") tetiklendi (σ_d 0.50; çift ortalaması 0.43). n=10'da MDE ≈ 0.50 pp
(> δ), n=15'te ≈ 0.39 pp, tek seviyeli kartlarda n=20'de ≈ 0.33 pp.
- §5 "Seed blokları": "K4 doğrulama 200–209" → "**K4 doğrulama 200–214**"; "K4 ek/kural 300–399" içinde birleşim kartı 300–314.
- §7 aşama 3: "K4 kartları 5 (tarama) + 10 (doğrulama) seed" → "5 (tarama) + **15** (doğrulama)".
- §2.3 seed düzeni notu: "bizim tarama 100–104 / doğrulama 200–209" → "200–214" (B2 prosedürü — ilk 10 konfigürasyon × 5 taze seed — DEĞİŞMEZ;
  aynalık sayım düzeyinde korunur, N_B2 = N_dev).
- Bütçe etkisi SIRALAMA §4'te: K4+B2 ≈ 28.2 GPU-sa (tavan 30).

## 4. Göreli hata ölçeği — H03b, D_c tablosu ve H_P5

**Gerekçe (hata-analizi §1b, §6b, §10-3):** CIFAR-100 hatası CIFAR-10'un 5.08 katı; ab94 → ab95 bütçe ölçeklemesi göreli hatada iki veride aynı
(0.831 / 0.834). Mutlak pp'de yapılan "bozuldu" kararları ölçek yapıntısına açık.
- **§6 (ikincil) "Bileşen bozulma tablosu D_c":** her bileşen için Δ (pp) **ve** Δ/err̄_B0 (göreli) zorunlu sütun; H03 için birincil karar H03b
  (r_2× vs r_C10 = 0.1068, δ_rel = 0.3/err̄_B0; kart metni `H03b.md`), H03'ün mutlak kararı "mutlak ölçek" sütunu.
- **§11'e yeni satır:** "H03 (mutlak) TUT, H03b (göreli) ÖLDÜR → epoch bileşeni göreli ölçekte aktarılıyor; mutlak fark hata ölçeğinden (A12
  protokol bulgusu). 'Epoch CIFAR-100'de bozuldu' İDDİA EDİLMEZ."
- **§5 H_P5 (KULLANICI ONAYI — birincil hipotez metriği):** Λ(T) = acc_B2(T) − acc_B0(T) pp cinsinden; ½T_94'te hata 2T_94'tekinden belirgin büyük
  olacağından (KAL2 w1: e3 %48.7, e9.9 %30.6 hata) Λ(½T) − Λ(2T) > 0 kısmen yalnız ölçekten çıkabilir. Öneri: H_P5'in birincil metriği göreli
  Λ_rel(T) = (err_B0(T) − err_B2(T))/err_B0(T) olsun; pp hâli ikincil satırda raporlansın (karar sayısı, Holm ailesi ve α değişmez). Alternatif
  (daha az değişiklik): pp birincil kalır, göreli hâli önceden kayıtlı duyarlılık analizi olur ve §11'e "pp destekli/göreli desteksiz → bütçe
  bağımlılığı ölçekten" yorumu eklenir.

## 5. §8/§10/§4 — derleme durumu ve FLOP ekseni (kırmızı bayrak)

**Durum:** §8 "Derleme: K3 dumanında tek karar, bütün kollara aynı (`[MÜHÜR-ÖNCESİ: derle=evet/hayır]`)". Fiilî K3 kararı (2026-10-18 19:19):
derle=EVET yalnız airbench94_muon, airbench96_faster ve B1; legacy ab94/ab95/ab96 portları ve KAL derlemesiz. Derlemesiz muon 50.53 s ≈ ab94'ün
0.96×'i; faster'da derleme süreyi 0.45× yapıyor (hata-analizi §2, §6a) → kol sürelerinin Pareto sıralaması kısmen derleme yapıntısı.
- **§8 metni:** "Derleme: muon, faster ve B1 kollarında `--derle` (derleme süresi zamanlanan bölge dışında); airbench94/95/96 legacy portlarında
  (B0, B2, B2-aktarım, R, kartlar, kalibrasyon) derleme YOK." `[MÜHÜR-ÖNCESİ]` işareti kaldırılır.
- **§10 yeni sapma:** "Derleme kararı bütün kollara aynı uygulanmadı; K5 birincil kolları (R, B0, B2, B2-akt) aynı (derlemesiz) koşulda olduğundan
  H_P1, H_P2, H_P4–H_P9 etkilenmez; B1@T derlemeli (B1 lehine, rakip lehine asimetri) → H_P3 muhafazakâr."
- **§4 / §6 — FLOP ekseni zorunlu:** "Bütün süre–doğruluk Pareto figür ve tablolarında (i) her noktanın derleme durumu işaretlenir, (ii) aynı
  noktalar `flop_tahmini` ekseninde eş-panel olarak ZORUNLU raporlanır, (iii) süre ekseninde Pareto üyeliği iddiası yalnız aynı derleme
  durumundaki kollar arasında yapılır." (Karar istatistikleri değişmez; eski "İkincil analiz: eşit-FLOP" maddesi zorunlu rapora yükselir.)
  Örnek: FLOP ekseninde ab95v2 (1.21e15) faster'ın (2.81e15) önüne geçiyor; süre ekseninde tersi.

## 6. §2.3 N_dev — K3.5'te okunan KAL2 doğrulukları (bilgi asimetrisi)

KAL2 CIFAR-100 val koşumları (47; `^KAL2_` — şef kararıyla N_dev dışı, 2026-10-19 04:53 (3)) "kalibrasyon" amaçlıydı, ama K3.5'te doğrulukları
okundu ve kart tasarımını değiştirdi: H06 c12 seviyesi çıkarıldı (c12 −4.79 pp), H09 yazıldı (b512 +3.0…+4.8 pp), H07b'nin TTA süre/kazanç
gerekçesi, H04'ün dürüstlük notu. B2 bu bilgiye erişmiyor. **Öneri (cömertlik yönü):** mühürde N_dev'e sabit **+47 değerlendirme ve +KAL2
CIFAR-100 duvar saati (≈1.0 GPU-sa; k3-kal2 kuyruğu 60 dk)** eklenir; `n_dev_say.py` değişmez, ek mühür metninde sabit olarak yazılır ve G
atamasına KAL2 koşumlarının ölçülen süreleriyle girer. Etki: K4+B2 ≈ 28.2 → 29.2 GPU-sa (SIRALAMA §4). Alternatif: ekleme yapılmaz, §10'da beyan
edilir (daha zayıf; rakip aleyhine bilgi farkı kalır).

## 7. §3.2 batch satırı ve §3.1 geri çekilme — H09 TUT olursa

§3.2 tablosunda "Whitening, optimizatör, batch | değişmez (kart yok)" → batch artık H09 kartına sahip. Öneri (mühürden önce, H09 sonucundan
bağımsız yazılır): "Batch (H09): TUT ve koşullu ablasyon (b512 @ 9.9 epoch) Δ_A ≥ 0.3 pp ise sürücü **K** (görev zorluğu → kritik batch;
alternatif n_c ataması mühürde yazılır), kural ayrık seçim {512, 1024} (2048 KAL2 e3'te −10 pp; 256 kalibre edilmedi = uygun değil). Ablasyon
Δ_A < 0.3 ise kazanç donanımın örnek-başı hızından → batch kurala girmez (Φ_T yazar reçetesinde kalır; B2 bu avantajı kendi uzayında kullanabilir,
raporlanır)."
**Şef kararı gerekir — IN32-100:** `hucre_uygunluk.json`'a göre IN32-100'de w1×b512 bellek-uygun DEĞİL (ayrılan tepe 0.925·kart); ön-kayıtlı geri
çekilme (aynı batch'te alt genişlik önce) → **w0.75×b512** verir (batch kaynaklı bir öneri genişliği de değiştirir). Seçenekler: (a) kural
olduğu gibi kalır, mühürde IN32 etkin hücresi açıkça yazılır (öneri: kural KAL2'den ÖNCE kayıtlıydı; doğruluk-kör de olsa şimdi değiştirmek
tasarım ayarı gibi görünür); (b) "batch kaynaklı önerilerde önce B=1024'e dön" sırası — B2 dahil bütün kollar için. Tiny'de w1×b512 uygun.

## 8. K3 ile doldurulabilen `[MÜHÜR-ÖNCESİ]` alanları
- §4 T_94 = **52.42 s** (B0_ab94 s0–4 medyanı, 5/5 `sure_gecerli`); T_95 = **174.94 s** (`B0_ab95v2`; eski B0_ab95 süresi yapıntılı); T_96 = **638.57 s**.
- §8 derleme: madde 5.
- §2.3 batch satırı `[MÜHÜR-ÖNCESİ: KAL2 uygunluk tablosunun son hücre listesi]`: CIFAR-100 12 hücreden 11 uygun (w2×b2048 dışlandı); Tiny: b2048'de
  w ≥ 1 uygun değil, diğerleri uygun; IN32-100: yalnız w0.75×{512, 1024} ve w1×1024 uygun (`sonuclar/kalibrasyon/hucre_uygunluk.json`).
- §5 σ_d: madde 1 (planlama değeri; kesin değer K4 sonunda).

## 9. §6/§9 — kalibrasyon tabanı ve "görülmemiş" eşiklerinin denetimi
- §6'ya: "Bütün airbench kolları CIFAR-100'de az-güvenli (ECE 0.21–0.30, T_opt 0.50–0.62; B1 0.06). ECE değişimleri tabana göre yönlü okunur:
  az-güvenli tabanda ECE düşüşü bedel değildir; bayrak yalnız güven − doğruluk > 0'a geçiş ya da ECE artışı > 0.05. Doğru tahminlerde medyan logit
  boşluğu (LS optimumuna oran) raporlanır. Sıcaklık ölçekleme yalnız betimsel (val'de uydurulur; testte T uydurulmaz)."
- §9 / kart şablonu denetimi: "Her kartın İNCELE eşiği, ebeveynin K3'te ölçülmüş CIFAR-100 değerinin %95 GA üst sınırının üstünde olmalı" (H07'nin
  eşiği 1.6 < ebeveyn g 1.78 idi). Global tavan 0.793 değişmez (≤2·T_94'te en yüksek gözlenen nokta: KAL2 w1.5 e9.9 73.72 @101.6 s).

## 10. §10 yeni sapma satırları (öneri metni)
- "Aynı-seed tekrarlar bit-aynı değil (cudnn.benchmark; KAL2 e3'te tek koşum gürültüsü ≈0.46 pp, e9.9'da ≈0.13 pp); deterministik kip hız
  protokolüyle çeliştiği için açılmadı; bu gürültü seed varyansına dahildir."
- "H07 kartı koşulmadan kapandı (eşiği ebeveyn tarafından aşılıyordu); H07b ile değiştirildi. H06'nın ızgarası KAL2 c12 ölçümüne dayanarak
  {4, 8}'e daraltıldı (val tabanlı; N_dev bilgisi madde 6)."
- "K4 doğrulama seed'leri ön-kayıtlı koşullu kuralla 10 → 15'e çıkarıldı (σ_d 0.50)."

# ON-KAYIT önerileri — K4 tur 2 hazırlığı, mühür öncesi (hipotez-tasarimcisi, 2026-10-19)

*`ON-KAYIT-TASLAK.md` DEĞİŞTİRİLMEDİ. Aşağıdakiler şef/kullanıcı onayına sunulan değişiklik önerileridir. Girdi: tur 1 ön sayıları (şef,
`orkestrasyon_durumu.md` 17:21/18:07; resmî tahlil `sonuclar/tahlil-tur1.md` henüz yazılmadı), `scripts/b2_tpe.py` UZAY, H05/H08/H09 kartları,
`sonuclar/hata-analizi.md`. Hiçbir öneri test kümesine ya da hedef-veri (Tiny/IN32) doğruluğuna dayanmaz. **H08 ve H02 hakkında hiçbir veri
yok** (koşulmadılar). Hesaplar elle (kabuk aracı yok); şef `n_dev_say.py` / `b2_tpe.py pareto-pay` ile doğrular.*

| # | Bölüm | Öneri | Onay | Zaman sınırı |
|---|---|---|---|---|
| 1 | §2.3 B2 uzayı | `head_lr_mult` üst sınırı = max(10, 2·m*) (m* = H05b kararından); formül H05b koşulmadan önce sabitlenir | ŞEF (+ kullanıcıya bilgi) | H05b koşumundan ÖNCE (formül); B2 başlamadan ve mühürden önce (uygulama) |
| 2 | §2.3 B2 uzayı denetimi | Diğer 14 boyut R'nin CIFAR-100 değerlerini kapsıyor ✓; B2-hedef Tiny'de R'nin hedef değerleri kapsanmalı | ŞEF | Mühürden önce |
| 3 | §3.2, §12-I | Global lr (H08) sürücüsü = **K** | ŞEF | **H08 tarama kuyruğu başlamadan ÖNCE** |
| 4 | §3.2 H05 satırı | a'nın H05b'den mekanik tanımı; hedefte m_h için ekstrapolasyon koruması (seçenek) | ŞEF | H05b'den önce (tanım); mühürden önce (koruma) |
| 5 | §3.2 "Etkileşim riski" | LS ve head-lr aynı mekanizmayı hedefliyor → birleşim adaylarında "TUT − LS" zorunlu | ŞEF | H02 koşumundan önce |
| 6 | §9 K4 durma | Durma kuralı tetiklenirse birleşim kartı (R'nin kurulumu) yine koşulur, sonra mühür | ŞEF | Tur 2 sonundan önce |
| 7 | §4 bütçe | K4+B2 en kötü durumda ≈30.9 (tavan 30), beklenen ≈29.6; aşım sırası | ŞEF (aşımda KULLANICI) | Tur 4 başında |
| 8 | §10 sapma | H05 ızgarasının sonuç görüldükten sonra genişletilmesi (H05b) + H05 tavanı tetiklenmesi | ŞEF | Mühürde |

---

## 1. B2 `head_lr_mult` üst sınırı — adalet (simetrik genişletme)

**Durum:** `b2_tpe.py` UZAY: `("head_lr_mult", "log", 0.25, 10.0)`. H05 taramasının argmax'ı m=10, yani tam bu üst sınırda. H05b R'nin
m'sini 20, 40 ya da 80'e taşıyabilir. Bu durumda B2'nin uzayı, kuralın CIFAR-100'de kullandığı değeri İÇERMEZ. O zaman H_P1'de (R − B2) bir
kazanç arama uzayının kısılmasından gelebilir. Bu, ON-KAYIT §2.3'ün "kuralın dokunabildiği her düğmeyi kapsar → B2 kısıtlanmaz" ilkesine
aykırıdır ve hakem için açık bir saldırı noktasıdır. m* = 10 kalsa bile R'nin değeri B2 uzayının **sınırında** durur. Q modeline göre
(H05b kartı) gerçek tepe m ≈ 14, yani [0.25, 10] uzayında B2'nin optimumu kesilmiş olur.

**Önerilen metin (§2.3 arama uzayı tablosu, "son-katman lr çarpanı" satırı):**
> son-katman lr çarpanı (yama gerekir, H05) | **[0.25, u]**, u = max(10, 2·m*) | log-düzgün
> m* = R'nin CIFAR-100'deki head-lr çarpanı: H05b TUT → H05b'nin doğrulanmış seviyesi; H05b ÖLDÜR → 10; H05 ÖLDÜR → 1 (u = 10).
> Formül H05b koşulmadan ÖNCE yazıldı (2026-10-19). Uygulama B2 başlamadan ve mühürden önce yapılır. Alt sınır değişmez.
> Gerekçe: B2 uzayı R'nin kullandığı her değeri, bir log-katlık payla **iç bölgede** kapsar (×2: TPE'nin tepeyi sınıra yapışmadan bulabilmesi için).

| H05b sonucu | m* | u (B2 üst sınırı) | Not |
|---|---|---|---|
| H05 ÖLDÜR (beklenmiyor) | 1 | 10 | değişiklik yok |
| H05b ÖLDÜR (birincil öngörü) | 10 | **20** | R'nin değeri artık sınırda değil |
| H05b TUT m*=20 / 40 / 80 | 20 / 40 / 80 | 40 / 80 / 160 | — |

- **Neden şimdi:** formül H05b sonucunun mekanik fonksiyonu. Sonuç görülmeden sabitlendiği için sınırın seçiminde serbestlik kalmıyor.
- **Uygulama (rakip-kurucu, mühürden önce):** `b2_tpe.py` UZAY satırı + `uzay_ozeti()` hash'inin değişmesi (beklenen) + `test_b2_istat.py`
  uzay testlerinin güncellenmesi. `varyantlar/B2_birlesik/airbench94_b2.py` değişmez (assert yalnız m > 0). B2 hiçbir aşamada başlamadıysa
  sapma değildir; ON-KAYIT §14 benzeri bir işleniş satırına yazılır.
- **Alternatif (b), daha cömert:** u = max(10, 2·m*, m_max_test), m_max_test = K4'te CIFAR-100'de ıraksamasız koşulmuş en büyük m (≤ 80).
  Artısı: B2, bizim keşfettiğimiz aralığın tamamını görür. Eksisi: m* = 10'da bile u = 80 olur. Tepenin çok sağındaki bölge TPE'nin ilk 20
  rastgele denemesinin bir kısmını harcar; bunun B2'yi güçlendirdiği açık değil. **Öneri (a).** Şef "cömertlik yönünde şüphe" ilkesini (b) lehine
  okursa (b) de savunulabilir. Her iki durumda da karar H05b'den ÖNCE verilmeli.

## 2. B2 uzayının diğer boyutları — kapsama denetimi (R'nin CIFAR-100'de kullanabileceği değerler)

| Boyut | B2 uzayı (`b2_tpe.py` UZAY) | R'nin kullanabileceği değer (kart ızgarası / kural) | Kapsıyor mu |
|---|---|---|---|
| `opt.lr` | [2.875, 46] log | H08 ızgarası {5.75, 8.13, 16.26, 23.0} | ✓ (ızgara ⊂ uzay, en uç 23 = uzayın yarısı) |
| `opt.batch_size` | {512, 1024, 2048} | H09: 512 (TUT ön sayı) / 1024 | ✓ |
| **epoch** | serbest değil: Φ_T bütçe doldurucusu `epoch_doldur(T, w, B, tta, …)` | R de AYNI doldurucuyu kullanır (b512 @T_94 → E = 10.6128, 924 adım). H03 seviyeleri G bütçesine ait, B2'nin ½T/2T aramaları ayrı | ✓ (ortak fonksiyon, aynı kalibrasyon sha `8671756e…`). H09 ablasyonunun 9.9-epoch b512 konfigürasyonu T doldurulmuş değil ve R'de kullanılmaz |
| `opt.label_smoothing` | [0, 0.75] düz | H02 ızgarası {0, 0.05, 0.1, 0.3, 0.5, 0.714} | ✓ (CIFAR-100'de) |
| `aug.cutout` | {0, 4, 8, 12} | H06 {4, 8} | ✓ |
| genişlik | {0.75, 1, 1.5, 2} + uygunluk geri çekilmesi | H04 {0.75, 1.5, 2} | ✓ (aynı geri çekilme kuralı) |
| `net.tta_level` | {0, 1, 2} | H07b: 2 (değişmez beklenir) | ✓ |
| normalizasyon | {kaynak, egitim} | H01 | ✓ |
| `head_lr_mult` | [0.25, 10] | H05: 10; H05b: {20, 40, 80} | **✗ → madde 1** |
| momentum, wd, bias_scaler, whiten_bias_epochs, translate, scaling_factor, BN momentum | reçete merkezli aralıklar | R'de reçete değerinde (kart yok) | ✓ |
| Birleşik konfigürasyon (ör. b512 + m* + ε*) | çarpım uzayı, `multivariate=True` | birleşim kartı adayları | ✓ (madde 1 sonrası) |

- **Ek-dahil sayım tutarlılığı:** H05b'nin 15–30 koşumu ve tur 2'nin bütün koşumları `n_dev_say.py` kuralıyla N_dev'e kendiliğinden girer
  (varyant adları `^KAL2_|^B2_|^R_FINAL` desenlerine uymuyor, seed'ler 100–104/200–214). Ek işlem gerekmez.
- **B2-hedef Tiny (İKİNCİL, hipotezsiz; şef kararı önerisi):** `b2_tpe.py --veri tinyimagenet32` aynı UZAY'ı kullanıyor. R, Tiny'de K'ye bağlı
  bileşenleri ekstrapole eder: head-lr m = 20^a (a=1 → 20; a=1.6 → 120), LS F3 seçilirse ε = 0.833, lr K'ye atanırsa 11.5·20^{a_lr}. Bu değerler
  CIFAR-100 uzayının dışına düşebilir. O zaman "hedefe özgü HPO ne kazandırır" betimsel kıyası B2-hedef aleyhine yanlı olur. **Öneri:** mühürde
  R'nin Tiny hyp JSON'u yazılınca B2-hedef Tiny uzayının sınırları mekanik olarak genişletilir. Çarpımsal düğmelerde
  u_Tiny = max(u_C100, 2·θ_R^Tiny); ε'da üst sınır max(0.75, min(0.95, θ_R^Tiny + 0.05)). B2-aktarım etkilenmez (donmuş CIFAR-100 konfigürasyonu).

## 3. §12-I — Global lr (H08) sürücü ataması: öneri **K** (H08 koşulmadan önce)

**Önerilen §3.2 satırı:**
> Global lr (H08) | **K** (alternatif atama n_c mühürde "atama-değiştirme kontrolü" olarak yazılır) | lr = lr^{Φ_T}·(K/10)^{a_lr};
> H08 ÖLDÜR → a_lr = 0 (lr aktarılır, Ψ'ye girmez); H08 TUT → a_lr = log(lr̂*/11.5)/log 10 | … | Tiny'de lr = 11.5·20^{a_lr};
> IN32-100'de lr = lr̂* (K=100). Alternatif n_c ataması: Tiny = lr̂*, IN32-100 = 11.5·(1216.9/5000)^{a'}, a' = log(lr̂*/11.5)/log(0.09)

**Mekanizma gerekçesi (sırayla):**
1. **Rejim:** T_94'te CIFAR-100 eksik uyumda (son-batch train 79.9; train hatası 20 pt > genelleme farkı 12 pt; hata-analizi §6b). Bu bölgede
   optimum adım boyunu belirleyen optimizasyon tarafıdır, genelleme tarafı değil. n_c'nin lr üzerindeki kanalı, SGD gürültüsünün örtük
   düzenlileştirme etkisidir (sınıf başına az örnek → ezber riski → daha çok gürültü yararlı). Bu kanal genelleme tarafındadır ve bu
   bütçede ikincildir (ezber kuralı tetiklenmedi, SIRALAMA §3).
2. **Optimizasyon kanallarının ikisi de K'ye bağlı:** (a) gradyan gürültü ölçeği B_noise = tr(Σ)/|G|². McCandlish ve ark. 2018 §3.2'ye göre
   "more complex datasets have larger noise scales" ve ε_opt(B) = ε_max/(1 + B_noise/B); çıkış uzayının karmaşıklığı K ile büyür.
   (b) eğrilik: softmax'in Hessian/Gauss-Newton katkısı p_i(1−p_i) terimleriyle ölçeklenir. K=100'de olasılık kütlesi yayılır (ab94
   C100 ort. güven 0.42, C10 0.74; hata-analizi §1a). Eğrilik küçülür, kararlı ve optimum lr büyür. İki kanalın öngördüğü YÖN zıt
   (a: lr ↓, b: lr ↑) ama sürücüleri aynıdır: K. Atama yön bilmez, a_lr veriden belirlenir.
3. **İç tutarlılık:** batch (H09) ve head-lr (H05) K'ye, sonuçları görülmeden atandı (2026-10-19 / 2026-10-12). lr ve batch, gürültü ölçeği
   üzerinden aynı düğmenin iki yüzüdür (Smith ve ark. 2018 B ∝ ε). Head grubunun etkin lr'si m·lr'dir. lr'yi n_c'ye atamak, Tiny'de batch'i
   değiştirip lr'yi değiştirmeyen (IN32'de tersini yapan) iç-tutarsız bir R üretir.
4. **Neden "yok" (sürücüsüz sabit kaydırma, lr̂* her hedefe aynen) seçilmedi:** iki K kanalının zıt yönlü olması, iki noktadan kestirilen
   a_lr'nin Tiny ekstrapolasyonunu kırılgan kılıyor. Bu, "yok" lehine meşru bir argüman (hiç ekstrapolasyon yok; Chrabaszcz 2017'nin
   "lr aralığı az değişir" bulgusuyla uyumlu). Yine de "yok", ön kaydın "her Ψ bileşeninin sürücüsü mekanizmayla önceden atanır" ilkesinden
   sapar. Ayrıca IN32 öngörüsü K atamasıyla, Tiny öngörüsü n_c atamasıyla aynı olur, yani iki eksenden hiçbirini yanlışlanabilir kılmaz.
   **İkinci tercih olarak şefe sunulur.**
5. **Dürüstlük beyanı:** atama yapılırken tur 1 sonuçları biliniyordu (H09 TUT ön sayı +0.75 pp, ablasyon ara +0.37; H05 m=10 +2.47 ara).
   H08 hakkında hiçbir veri yoktu. Gerekçe 1–3 tur 1 öncesi bilgiye dayanır (K3.5 tanısı ve H05/H09'un önceden yazılmış atamaları). H05'in
   büyük etkisi gerekçe 2b ile (küçük softmax eğriliği → büyük lr) tutarlı, ama atamanın dayanağı değil.
- **Zaman sınırı:** şef ataması H08 tarama kuyruğu başlamadan yazılır (ON-KAYIT §3.2 + §12-I "ÇÖZÜLDÜ"). Atanamazsa H08 yine koşabilir,
  ancak §10'a "global lr sürücüsü H08 sonucu görülerek atandı" sapması yazılır (öneri: bu durumu yaşamamak).
- **Not (önceki öneri n_c'den değişiklik):** ON-KAYIT §3.2'deki "n_c önerilir; atama zayıf" ifadesi 2026-10-12 tarihli ve K3.5'ten önce
  yazılmıştı. K3.5'in eksik-uyum tanısı, genelleme kanalını (n_c) bu bütçede ikincil kıldı. Değişikliğin gerekçesi budur, H08 verisi değil.

## 4. §3.2 H05 satırı — a'nın H05b'den tanımı ve hedefte ekstrapolasyon koruması

**Önerilen metin (§3.2 "Son-katman lr çarpanı" satırı, "Aday aileler" sütununa ek):**
> a mekanik: H05 ÖLDÜR → a = 0; H05 TUT ve H05b ÖLDÜR → **a = 1** (m* = 10; katsayısız "m ∝ K"); H05b TUT → a = log₁₀(m*_H05b).

**Ekstrapolasyon koruması (seçenek, ŞEF):** hedefte m_h = min((K/10)^a, m_kararlı). m_kararlı = K4'te CIFAR-100'de bir seviyenin bütün
seed'lerinde (≥5) ıraksamasız görülen en büyük m. Yalnız a > log(m_kararlı)/log 20 olduğunda bağlayıcıdır (m_kararlı = 80 → a > 1.46, yani
m* ≥ 40). Gerekçe: Tiny'deki bir ıraksama H_P6/H_P8'i doğruluktan bağımsız olarak çökertir. Koruma yalnız CIFAR-100 geliştirme bilgisinden
(kararlılık, doğruluk değil) gelir ve sonuçtan önce yazılır. Bedeli: kural tek bir kırılma noktası kazanır ve ayrıca raporlanır. B2-aktarım
bundan etkilenmez. **Öneri: kabul** (birincil öngörü a = 1 olduğundan büyük olasılıkla bağlamaz).

## 5. §3.2 "Etkileşim riski" — LS ve head-lr aynı mekanizma (logit ölçeği / güven)

H02 (ε) ve H05 (m) ikisi de logit ölçeğini ve güveni oynatır: ε↓ hedef boşluğu büyütür, m↑ ölçeği büyütür. H02 ebeveyni B0 KALIR (gerekçe
SIRALAMA §3 tur 2). Bu yüzden B0 üzerinde bulunan bir ε↓ kazancı, H05'li bir R'de kısmen çifte sayım olabilir.
**Önerilen ek metin:**
> H02 ve H05 (ya da H05b) birlikte TUT alırsa, birleşim kartının ≤3 adayından biri zorunlu olarak "TUT bileşenler − LS" (ε = 0.2) olur.
> Diğer aday "bütün TUT bileşenler"dir. Seçim 300–314 seed'lerinde T_94 ortalamasıyla yapılır, fark < 0.3 pp ise cimrilik gereği LS'siz
> aday seçilir. **Ön-kayıtlı öngörü:** birleşimde LS'nin katkısı, H02'nin B0 üzerindeki D_H02'sinden küçük olur.

## 6. §9 K4 durma kuralı — birleşim kartı istisnası

Kural: "ardışık 2 turda en iyi kural-adayı val_acc'ında (T_94, taze seed) Δ < 0.3 pp → mühür + K5". Tur 2 (H05b plato beklenir, H02/H08
küçük) ve tur 3 (H06 ÖLDÜR beklenir, H04 sınır fazlası belirsiz) +0.3 pp'lik iyileşme getirmeyebilir. O zaman kural, R'yi kuran birleşim
kartı (tur 4) koşulmadan K4'ü durdurur. **Önerilen ek metin:** "Durma kuralı tetiklenirse kalan kart turları iptal edilir. Birleşim kartı
(o ana kadar TUT alan bileşenlerle) yine koşulur, çünkü R'nin tanımı ve σ̂_d hücreleri (§5) onu gerektirir. Ardından mühür." Kural metnindeki
"kural-adayı" birleşimden önce tanımsız. Öneri: birleşim öncesi turlarda "o turun TUT kartlarının en iyi doğrulama Δ̄'sı (B0'a göre)"
olarak okunur.

## 7. §4 bütçe — K4+B2 tavanı (30) projeksiyonu

SIRALAMA §4 (2026-10-19 tur 2 revizyonu) ayrıntılı tablo. Özet (elle hesap):
- **En kötü durum** (her tarama doğrulamaya geçer, birleşim 3 aday): K4 ≈ 15.6 (tur 1 gerçek 5.5 + tur 2 3.0 + tur 3 3.2 + tur 4 3.9) +
  B2 ≈ 15.3 = **≈ 30.9 → +0.9 aşım**.
- **Beklenen** (H05b ÖLDÜR olasılığı ≈ 0.75, H06 tarama ÖLDÜR): **≈ 29.6** ✓.
- **Önerilen aşım sırası (değişmedi + açıklık):** tur 4 başında gerçekleşmiş N_dev/GPU-sa ile yeniden projeksiyon. > 30 ise birleşim kartı
  3 → 2 aday (−1.25 geliştirme, −1.25 B2, −0.04 duman → ≈ 28.3). B2 KISILMAZ. Genel tavan (~75): K3 12.7 + K4/B2 30.9 + K5 24.2 + B2-hedef 8 =
  **75.8 (en kötü) / 74.5 (beklenen)** → en kötü durumda +0.8 aşım → konu.md gereği kullanıcıya bildirim. Şefin açık sorusu (G-uç kolları
  74 seed, ≈ +4 GPU-sa) bu hesaba dahil DEĞİL.

## 8. §10 yeni sapma satırları (öneri metni)
- "H05'in ön-kayıtlı tarama ızgarasının optimumu kenarda çıktı (m=10, monoton). Izgara SONUÇ GÖRÜLDÜKTEN SONRA H05b kartıyla {20, 40, 80}'e
  genişletildi. Karar kuralı koşumdan önce sabitlendi, cimrilik yönü m=10'da tutuldu. Koşumlar N_dev'e girdi. B2'nin head_lr_mult üst sınırı
  önceden yazılı formülle (max(10, 2·m*)) genişletildi."
- "H05 kartının 'görülmemiş' tavanı (kaynaksız +2.0 pp) ön-uçuşta gerçek etkiyle aşıldı (+2.53, n=2). Denetim (veri/bütçe/varyant/metrik +
  GPU m=1 kontrolü) temiz çıktı. Kuyruk, H05 tavanı durdurucu olmayan kipte yeniden başlatıldı (`sonuclar/beklenti-ihlali.md`)."

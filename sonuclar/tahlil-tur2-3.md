# K4c — Tur 2 + Tur 3 resmî tahlili (H05b, H08, H02 · H06, H04)

*deney-tahlilci, mod 2 (tur tahlili), 2026-10-25, GPU kullanılmadı. Bütün sayılar `scripts/tahlil_tur23.py` ile koşum dosyalarından hesaplandı.
Yeniden üretmek için `"$PY" scripts/tahlil_tur23.py` çalıştırılır; çıktılar `sonuclar/tahlil-tur2-3/*.csv` ve `ozet.json` dosyalarına yazılır. Her sayının koşum
id'si ve karşı kolunun koşum id'si `sonuclar/tahlil-tur2-3/eslesik_kosumlar.csv` içinde. N_dev `n_dev_say.py` ile sayıldı (`n_dev_tur23.json`).
Bu tahlilin girdisi kart dosyalarındaki ön-kayıtlı kurallardır. Şefin ham kararları (H11 §0, TUR4-PLAN §5) bu kurallarla denetlendi.*

**Kapsam / dürüstlük beyanı.**
- Girdi kuyrukları: `k4-tur2-duman` (3), `k4-tur2` (8; aşama 2'de durdu, yalnız ön-uçuş ve sürüklenme kaydı olarak kullanıldı), `k4-tur2-v2`
  (68/68 rc=0), `k4-tur2-dogrulama` (30/30), `k4-tur3-duman` (2/2), `k4-tur3` (60/60). Karşı kollar tur 1 koşumlarıdır ve yeniden koşulmadı:
  `B0_ab94` 100–104 / 200–214, `H05_hl10` 100–104, H03 seviyeleri 200–214.
- Analize giren koşumlar: tur 2'de 90, tur 3'te 55, toplam 145. Bunların **hepsinde** `sure_gecerli=1`, termal durumu `GECERLI` ve başka GPU süreci yok.
  T_94 sınıfındaki koşumların hepsi tek tek [49.80, 55.04] s bandında. Bit-bit ebeveynle aynı sonuç veren seed sayısı 0.
- Seed seçimi yapılmadı. Duman, ön-uçuş (900/901) ve sürüklenme koşumları karar analizine girmedi; ayrı tabloda verildi (`onucus_duman_surukleme.csv`).
- Yalnız CIFAR-100 **val** kullanıldı. Hedef veri dizinleri (tiny/in32) ad süzgeciyle açılmadı. İncelenen hiçbir `metrics.json` dosyasında `test_*`
  anahtarı yok (anahtar görülseydi betik dururdu). `preds.pt`'den yeniden hesaplanan doğruluk her koşumda `val_acc` ile 1e-3 içinde (assert).
- Ön-kayıt sırası denetlendi. Kartların son yazımı: H05b/H08/H02 2026-10-19 22:12:22, H06/H04 2026-10-20 00:22:46. Beklenti dosyalarının yazımı: tur2-duman
  22:12:24, tur2-v2 22:31:20, tur2-dogrulama 00:14:00, tur3 00:22:46. İlk koşumların başlangıcı sırasıyla 22:13:47, 22:31:31, 00:14:14 ve 00:59:34.
  Kartların ve beklentilerin hepsi koşumdan önce yazılmış ✓.
- **Sürüklenme yok:** `B0_ab94` s900 üç kez tekrarlandı (tur 2, tur 2-v2, tur 3), `H05_hl10` s900 iki kez tekrarlandı. Sonuçlar tur 1 değerleriyle **bit-bit aynı**:
  0.6920 / 0.7210 (val ve notta). Tur 1 karşı kollarıyla eşleştirme bu yüzden geçerli. Belirleyicilik ek olarak da görüldü: `H08_lr2x` s900/s901 iki kuyrukta aynı değeri verdi.

---

## 1. Leaderboard (CIFAR-100 val, TTA dahil; Δ seed-eşli) — `leaderboard_tur23.csv`

err̄_B0 (200–214) = 30.48 % ve B0 100–104 ortalaması 69.664 %. r = Δ̄/err̄_B0 (ON-KAYIT §6). p iki yönlü eşleştirilmiş t ile hesaplandı.
T sütunu medyan `egitim_sure_sn` ve bunun beklenen süreye oranıdır.

| Kol | Rol (karşı kol) | n | val % ort ± std | Δ̄ pp | %95 GA | p | NLL (Δ) | ECE (Δ) | Δ notta | Δ TTA-kazancı | T s (oran) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H05b_hl20 | tarama (H05_hl10) | 5 | 71.57 ± 0.26 | **−0.41** | [−0.77, −0.05] | 0.035 | 1.300 (−0.009) | 0.223 (−0.008) | −0.09 | −0.32 | 52.51 (1.002) |
| H05b_hl40 | tarama (H05_hl10) | 5 | 68.62 ± 1.29 | **−3.36** | [−4.82, −1.89] | 0.0031 | 1.379 (+0.070) | 0.209 (−0.022) | −2.90 | −0.45 | 52.53 (1.002) |
| H08_lr0p5x (5.75) | tarama (B0) | 5 | 67.52 ± 0.39 | −2.14 | [−2.72, −1.56] | 5e-4 | 1.646 (+0.153) | 0.304 (+0.032) | −1.86 | −0.28 | 52.57 (1.003) |
| H08_lr0p71x (8.13) | tarama (B0) | 5 | 68.59 ± 0.60 | −1.08 | [−1.51, −0.64] | 0.0024 | 1.562 (+0.068) | 0.286 (+0.014) | −1.03 | −0.05 | 52.79 (1.007) |
| H08_lr1p41x (16.26) | tarama (B0) | 5 | 69.73 ± 0.34 | +0.07 | [−0.31, +0.44] | 0.64 | 1.455 (−0.039) | 0.256 (−0.015) | +0.19 | −0.12 | 52.84 (1.008) |
| H08_lr2x (23.0) | tarama (B0) | 5 | 70.07 ± 0.58 | +0.40 | [−0.22, +1.03] | 0.15 | 1.422 (−0.072) | 0.250 (−0.022) | +0.48 | −0.07 | 52.79 (1.007) |
| **H08_lr2x** | **doğrulama (B0)** | **15** | **70.06 ± 0.28** | **+0.544** | [+0.397, +0.691] | **1.5e-6** | 1.423 (−0.073) | 0.249 (−0.022) | +0.77 | −0.23 | 52.64 (1.004) |
| H02_ls0p00 | tarama (B0) | 5 | 68.85 ± 0.44 | −0.81 | [−1.67, +0.04] | 0.058 | 1.239 (−0.254) | 0.134 (−0.138) | −0.89 | +0.08 | 52.78 (1.007) |
| H02_ls0p05 | tarama (B0) | 5 | 69.54 ± 0.23 | −0.13 | [−0.57, +0.31] | 0.47 | 1.289 (−0.205) | 0.173 (−0.099) | −0.43 | +0.30 | 52.84 (1.008) |
| H02_ls0p10 | tarama (B0) | 5 | 69.68 ± 0.18 | +0.01 | [−0.44, +0.47] | 0.95 | 1.349 (−0.145) | 0.207 (−0.065) | +0.12 | −0.11 | 52.54 (1.002) |
| H02_ls0p30 | tarama (B0) | 5 | 69.40 ± 0.23 | −0.26 | [−0.70, +0.18] | 0.18 | 1.651 (+0.157) | 0.332 (+0.060) | +0.02 | −0.28 | 52.46 (1.001) |
| H02_ls0p50 | tarama (B0) | 5 | 69.35 ± 0.61 | −0.32 | [−0.95, +0.32] | 0.24 | 2.021 (+0.527) | 0.447 (+0.176) | −0.39 | +0.07 | 52.55 (1.003) |
| H02_ls0p714 | tarama (B0) | 5 | 67.19 ± 0.64 | −2.48 | [−3.37, −1.58] | 0.0015 | 2.601 (+1.107) | 0.542 (+0.270) | −2.25 | −0.22 | 52.52 (1.002) |
| **H02_ls0p10** | **doğrulama (B0)** | **15** | **69.30 ± 0.34** | **−0.217** | [−0.479, +0.044] | **0.096** | 1.358 (−0.138) | 0.204 (−0.067) | −0.06 | −0.15 | 52.83 (1.008) |
| H06_cut4 | tarama (B0) | 5 | 68.94 ± 0.45 | −0.72 | [−1.67, +0.22] | 0.10 | 1.505 (+0.011) | 0.265 (−0.006) | −0.42 | −0.30 | 52.99 (1.011) |
| H06_cut8 | tarama (B0) | 5 | 67.55 ± 0.23 | −2.12 | [−2.77, −1.46] | 8.5e-4 | 1.518 (+0.024) | 0.251 (−0.020) | −1.61 | −0.50 | 52.97 (1.010) |
| H04_w0p75x | ham (B0) | 15 | 66.01 ± 0.34 | −3.51 | [−3.77, −3.26] | 5e-14 | 1.645 (+0.149) | 0.280 (+0.008) | −3.63 | +0.12 | 39.17 (0.995 / 39.35) |
| H04_w1p5x | ham (B0) | 15 | 72.92 ± 0.41 | +3.40 | [+3.21, +3.59] | 1e-15 | 1.358 (−0.138) | 0.264 (−0.008) | +3.91 | −0.51 | 102.33 (1.007 / 101.60) |
| H04_w2x | ham (B0) | 15 | 74.51 ± 0.27 | +4.99 | [+4.81, +5.16] | 2e-18 | 1.309 (−0.187) | 0.264 (−0.007) | +5.58 | −0.59 | 141.03 (1.010 / 139.64) |

H05b'nin B0'a göre farkları: m20 **+1.91** pp (r 0.063), m40 **−1.04** pp. H05_hl10'un tur 1 tarama farkı +2.32 pp idi.
Tavanlar: analiz edilen en yüksek tek koşum 0.7496 (H04_w2x s208). 0.793 aşılmadı. H05b'nin 0.740 tavanı da aşılmadı (en yüksek 0.7194).

**Ön-uçuş, duman ve sürüklenme (karar dışı):** H05b m80 dumanı 0.4268 verdi; bu, m10 s900'e göre **−29.4 pp**. m80 ön-uçuşunun iki seed'i de **rc=95** ile kesildi
(adım 129'da val 0.011, adım 172'de val 0.031). H05b m40 ön-uçuşu 0.6944 / 0.6884. H08 ×2 ön-uçuşu 0.701 / 0.694. H02 ε=0.714 ön-uçuşu 0.668 / 0.673.
H06 s8 ön-uçuşu 0.671 / 0.676. H04 w2 ön-uçuşu 0.741 / 0.748 (duman 0.7432). Hiçbirinde kart tavanı aşılmadı.

## 2. Kart kararları (kartın ön-kayıtlı kuralı mekanik olarak uygulandı)

| Kart | Ön-kayıtlı kural | Ölçülen | Karar | Bayrak |
|---|---|---|---|---|
| **H05b** | Tarama: max_ℓ D̄_ℓ ≤ 0 (vs H05_hl10, 100–104) ise ÖLDÜR. Iraksayan seviye tamamen düşer | D̄(20) = −0.41 (p 0.035), D̄(40) = −3.36 (p 0.003). m80 tarama öncesi düştü (aşağıda). Max D̄ = −0.41 ≤ 0 | **ÖLDÜR** → m\* = 10, **a = 1**. Doğrulama koşulmadı (kurala uygun) | usul notu (m80), ayırıcı yanlış öngördü |
| **H08** | Tarama: max Δ̄ ≤ 0 ise ÖLDÜR, aksi argmax. Doğrulama n=15: Δ̄ ≥ +0.3 VE p < 0.05 ise TUT | Tarama monoton: −2.14 / −1.08 / +0.07 / +0.40, argmax ×2 (lr 23.0). Doğrulama Δ̄ = **+0.544** (sd 0.27), GA [0.40, 0.69], t = 7.94, p = 1.5e-6. Wilcoxon p = 6.5e-4, bootstrap GA [0.41, 0.67]. 15/15 seed pozitif, 11/15 seed ≥ 0.3 | **TUT** → lr̂\* = 23.0, a_lr = 0.30103 (sürücü K) | **ızgara kenarı** (a_lr alt sınır) |
| **H02** | Tarama: max Δ̄ ≤ 0 ise ÖLDÜR, aksi argmax. Doğrulama: Δ̄ < 0.3 VEYA p ≥ 0.05 ise ÖLDÜR | Tarama argmax ε=0.1, +0.012 pp (> 0 olduğu için doğrulamaya gitti). Doğrulama Δ̄ = **−0.217**, GA [−0.48, +0.04], p = 0.096 | **ÖLDÜR** (ε = 0.2 aktarılıyor). F3 (ε=0.714) **yanlışlandı**: −2.48 pp | yok |
| **H06** | Tarama: max_s Δ̄_s ≤ 0 ise ÖLDÜR | s=4: −0.72 (p 0.10), s=8: −2.12 (p 8.5e-4) | **ÖLDÜR** (cutout yok; n_c terimi yok). Doğrulama koşulmadı | yok |
| **H04** | Seviye başına seed-eşli sınır fazlası e_ℓ,s (n=15). TUT ⇔ en az bir seviyede ē ≥ +0.3 VE Holm-p (3 seviye) < 0.05 | ē: w0.75 **−0.72** [−0.97, −0.47]; w1.5 **+0.48** [+0.25, +0.71], Holm-p 1.1e-3; w2 **+1.74** [+1.56, +1.92], Holm-p 2.0e-11 | **TUT — KESİN** (iki seviye bağımsız olarak geçiyor). **w\* = 2** (argmax ē). **A adayı KALIR** | "görülmemiş" eşiğine yakın (1.74 vs 2.0); bütçe karışıklığı |

### 2a. H05b — şefin "m80 ön-uçuşta çöktü → düştü → ÖLDÜR" kararının denetimi

- **Karar doğru.** Kartın ÖLDÜR koşulu (max_ℓ D̄_ℓ ≤ 0) {20, 40} taramasıyla mekanik olarak sağlanıyor: max D̄ = −0.41.
  m80 tarama ızgarasında kalsaydı bile karar değişmezdi. m80'in dumanı (aynı seed s900, tam koşu) m10'a göre −29.4 pp verdi. Max D̄ ancak m80'in D̄'si
  > −0.41 olsaydı değişirdi, bu da fiilen olanaksız. Kenar kuralı (m80 argmax olursa) tetiklenmedi.
- **Usul notu (sapma kaydına girmeli, karar etkisi yok):** kartın ıraksama kuralı yalnız **dumanda** "`kayip_nan` ya da val_acc < 0.02" durumunda m80'i düşürüyor.
  Bu koşul **tetiklenmedi**: duman NaN vermedi ve son val değeri 0.4268. Ancak duman eğrisi ilk 3 epoch şans düzeyinde kaldı (val 0.010–0.026, kayıp ≈ ln 100); m80 daha sonra 0.43'e toparlandı.
  Ön-uçuştaki iki seed'i genel beklenti kapısı (`alt_sinir val_acc 0.05`, min_adim 129) erken durdurdu (rc=95). Kart ön-uçuşta seviye düşürmeyi öngörmüyor.
  Seviyenin düşmesi yürütücü uygulama notuna ("düşerse en büyük kalan m") ve şef usul kararına dayanıyor.
  Doğru tanım "m80 ıraksadı/çöktü" değil, **"m80 ilk ~3 epoch'ta öğrenmedi (şans düzeyi); tam koşuda −29 pp; ön-uçuş kapısı kesti"** olmalı.
  ON-KAYIT §10 madde 24'teki metin bu tanımla yazılmalı.
- **Iraksama sayısı:** tarama ve doğrulamada 0 (NaN yok; m20 ve m40 5/5 tamamlandı). m80'de NaN yok, 2/2 ön-uçuş erken durduruldu.
  m_kararlı = 40 tanımı ("K4'te 5/5 seed ıraksamasız görülen en büyük m") **harfiyen doğru**. Yine de m40'ta kararsızlık imzası belirgin:
  seed std 1.29 pp (m20'de 0.26), son-batch train doğruluğu 81.3 % (m10'da 86.2, B0'da 80.6), NLL +0.07.
  Ş1 koruması (etkin m·lr/11.5 ≤ 40) doğruluğun 3.4 pp düştüğü bölgeye izin veriyor; koruma kararlılığı garanti eder, doğruluğu garanti etmez.
- **Mekanizma ayırıcısı (önceden kayıtlı) yanlış öngördü.** H05_hl10'da doğru tahminlerin medyan logit boşluğu 5.66 (tur 1, 200–214; 100–104'te 5.662) ve 5.69'un altında.
  Bu yüzden kural S'yi (doyan eğri, m > 10 kazandırır) öngördü. Gerçekleşen Q oldu: plato sonra düşüş, D(20) −0.41, D(40) −3.36. Q öngörüsü D(20) ≈ 0, D(40) ≈ −0.3 idi; ölçülen düşüş bundan dik.
  Ayırıcı eşiği marjinaldi (5.66 / 5.69, %0.5 altı). m20'de boşluk 5.69'a, m40'ta 5.71'e çıktı. Yani LS tavanına (0.95 × 5.99) tam m20'de ulaşıldı.
  Bu, kartın (3) numaralı mekanizmasıyla ("ölçek doyunca ek head lr salınım ekler") tutarlı. Ayırıcının yanlış öngördüğü makalede yazılmalı.

### 2b. H04 — KESİN karar

**TUT, w\* = 2. TUR4-PLAN §1'deki geri çekilme koşulu ("tahlilci aksini bulursa A çıkar") TETİKLENMEDİ → A adayı kalır.**
- Seed-başı hesap, şefin seviye-ortalaması yöntemiyle elle bulduğu değeri doğruluyor. Şef w2 için +1.73 (n=12) bulmuştu. Seed-başı log-süre enterpolasyonu (kart tanımı)
  −0.721 / +0.481 / **+1.741** pp, seviye-ortalaması sınırı −0.721 / +0.482 / +1.741 pp veriyor (fark < 0.002). Hiçbir seed sınır aralığının dışında değil (ekstrapolasyon 0/45).
  w2'nin bütün seed'lerinde e ≥ +1.20 pp (min 1.20, max 2.22). w2 − w1.5 farkı +1.26 [0.95, 1.57], p = 5e-7.
- Karar, tek seviyeye bağlı değil: w1.5 de kuralı bağımsız olarak geçiyor (ē 0.48 ≥ 0.3, Holm-p 1.1e-3). w1.5'in GA alt ucu 0.25 < 0.3; yani w1.5 marjda.
  Holm'u bütün K4 testleriyle (11 test) genişletmek kararı değiştirmiyor: w2 6e-11, w1.5 2.8e-3.
- **Duyarlılık: FLOP ekseni (betimsel, kart ekseni değil).** "Bu GPU'da geniş ağ daha verimli" açıklamasını sınamak için sınır log-FLOP ekseninde kuruldu.
  w2 burada e_FLOP = **+1.46** [1.15, 1.77] veriyor. w2'nin FLOP'u 3.77× ve H03 3×'ün FLOP'unun ötesinde; bu yüzden 15/15 seed'de doğrusal ekstrapolasyon kullanıldı ve sonuç işaretlendi.
  w1.5'te e_FLOP +0.33 [0.11, 0.55] (sınırda). w0.75'te +2.70: FLOP verimli ama GPU'da yavaş (FLOP/s B0'ın 0.78×'i).
  w2'nin FLOP/s'i B0'ın 1.41×'i. Buna göre w2 avantajının yalnız ≈0.3 pp'si GPU kullanım verimliliğinden geliyor; ≥ 1.15 pp'si gerçek "genişlik > epoch" verimi.
- **"Görülmemiş" eşiği (e ≥ +2.0) tetiklenmedi, ama sınıra yakın:** ē = 1.74, GA üst ucu 1.92 < 2.0, ve 3/15 seed tek tek ≥ 2.0.
  Arıza imzası aranıp bulunmadı: param sayısı 7.90M (B0 2.00M ✓), süre kalibrasyonun 1.010×'i, split sha ve n_egitim/n_deger aynı, doz-yanıt w ile monoton.
  KAL2 w2 e9.9 s0 74.34 (n=1, kartta önceden beyan edilmişti) ölçülen 74.51 ± 0.27 ile tutarlı. Eğitim doğruluğu 79.9 → 92.0 %: val kazancı, train uyumuyla birlikte geliyor.
  Val'in train'den bağımsız yükselmesi (sızıntı imzası) görülmedi.
- **Yorum sınırı (raporlanmalı):** e bütçeyle karışık. Her genişlik ayrı bir sürede ölçüldüğü için e süreyle birlikte artıyor: 39 s'de −0.72, 102 s'de +0.48, 141 s'de +1.74.
  Bu tasarım genişlik etkisini bütçe etkisinden ayıramaz. **T_94'te w > 1 hiç ölçülmedi.** Kartın ablasyon planı ön kayıt gereği "TUT ise genişliğin sürücüsü K" diyor ve bu uygulanır.
  Ancak veri, "uzun bütçede genişlik epoch'tan verimli" (Φ_T tipi; airbench95/96'nın genişliği de bütçeyle büyür) okumasıyla da aynı ölçüde uyumlu.
  K-ataması H11-A'da, Tiny/IN32 hedeflerinde sınanır. H11'in "A @½T, T kaybetmesi öngörülüyor" öngörüsü bu desenle tutarlı.

## 3. Mekanizma (preds.pt; 100–104 tarama n=5, 200–214 doğrulama n=15) — `mekanizma_kalibrasyon.csv`

| Kol | NLL | ECE | doğru tahminde medyan logit boşluğu (LS opt. 5.99) | logit L2 | T_opt | son-batch train acc | tahmin sayısı std / min |
|---|---|---|---|---|---|---|---|
| B0 (100–104) | 1.494 | 0.272 | 5.22 | 8.52 | 0.538 | 80.6 % | 7.25 / 30.8 |
| H05_hl10 (100–104) | 1.309 | 0.231 | 5.66 | 9.68 | 0.594 | 86.2 % | 5.69 / 35.6 |
| H05b m20 | 1.300 | 0.223 | 5.69 | 9.83 | 0.601 | 86.1 % | 5.86 / 35.8 |
| H05b m40 | 1.379 | 0.209 | 5.71 | 10.19 | 0.622 | **81.3 %** | 6.35 / 33.2 |
| H08 ×2 (200–214) | 1.423 (−0.073) | 0.249 | 5.43 (+0.21) | 8.95 | 0.563 | 80.2 % (+0.2) | 6.71 / 32.3 |
| H02 ε=0 | **1.239** | **0.134** | 7.38 | 14.34 | 0.679 | 80.2 % | 6.73 / 32.4 |
| H02 ε=0.1 (200–214) | 1.358 | 0.204 | 6.01 | 10.52 | 0.596 | 79.3 % | 7.08 / 31.2 |
| H02 ε=0.714 | 2.601 | 0.542 | 2.77 | 3.64 | 0.301 | 75.8 % | 11.0 / 7.6 |
| H06 s8 | 1.518 | 0.251 | 5.31 | 8.97 | 0.552 | **73.0 %** | 8.25 / 25.2 |
| H04 w2 (200–214) | 1.309 (−0.187) | 0.264 | 5.39 | 8.01 | 0.551 | **92.0 %** (+12.1) | 5.56 / 36.0 |

- **H02:** ε küçüldükçe kalibrasyon monoton biçimde iyileşiyor (ECE 0.272 → 0.134, NLL 1.49 → 1.24) ve logit boşluğu büyüyor (7.38). **Doğruluk ise iyileşmiyor.**
  ε=0'da −0.81, ε=0.1'de doğrulamada −0.22 pp. Yani LS'nin kalibrasyon etkisi (beklenen yönde) doğruluk etkisinden ayrışıyor. Taban hâlâ az-güvenli (güven − doğruluk < 0, bütün seviyelerde).
  F3 (ε=0.714) logitleri aktif olarak sıkıştırıyor (boşluk 2.77, L2 3.64). En az tahmin edilen sınıf 7.6 / 50'ye düşüyor ve doğruluk −2.48 pp.
  Bu, K3.5 sonrası yazılan ek öngörüyle birebir aynı. **Öngörü kaydı:** birincil (a) "ε ≤ 0.1'de Δ > 0" **desteklenmedi**. Rakip F3 **yanlışlandı**.
  K3.5 ek öngörüleri (ε=0.714'te Δ̄ < 0; ε ∈ {0.3, 0.5}'te Δ̄ ≤ 0) **doğrulandı**.
- **H08:** lr ×2 kalibrasyonu az değiştirdi (NLL −0.073, boşluk +0.21) ve eğitim uyumunu fark edilir biçimde artırmadı (train +0.2 pt).
  Kazanç H05'ten (logit ölçeği) ve H04'ten (train +12 pt) farklı bir kanaldan geliyor; kanal ölçülen değişkenlerle tam açıklanamıyor (betimsel).
  lr ↓ simetrik zarar veriyor: ×0.5'te −2.14. Bu, düzgün bir doz-yanıt.
- **H06:** cutout eğitim uyumunu düşürdü (train 80.6 → 77.5 / 73.0 %). Kartın karşı mekanizması (eksik-uyum rejiminde ek augmentation öğrenmeyi yavaşlatır) doğrulandı.
  Süre +0.1 % (< %3, raporlanacak bir bedel yok).
- **H04:** genişlik eksik uyumu büyük ölçüde giderdi (train 92.0 %). NLL −0.19 düştü, ECE değişmedi, TTA kazancı −0.59 pp küçüldü (daha iyi model, TTA'dan daha az alıyor).
  Bellek tepesi w2'de 3850 MB (ayrılan) ve uygun.

## 4. Çoklu karşılaştırma (Holm; ON-KAYIT §6'ya göre K4 kararları Holm dışıdır, bu tablo yalnız duyarlılık içindir) — `holm_tur23.csv`

| Test | p | Holm (tur 2–3, 5 test) | Holm (K4 tümü, 11 test) |
|---|---|---|---|
| H08 doğrulama ×2 | 1.5e-6 | 6.0e-6 ✓ | 1.0e-5 ✓ |
| H02 doğrulama ε=0.1 | 0.096 | 0.096 ✗ | 0.29 ✗ |
| H04 e w0.75 (ters yön) | 2.7e-5 | 8.2e-5 ✓ | 1.6e-4 ✓ |
| H04 e w1.5 | 5.5e-4 | 1.1e-3 ✓ | 2.8e-3 ✓ |
| H04 e w2 | 6.7e-12 | 3.3e-11 ✓ | 6.0e-11 ✓ |

Tur 1 testleri (H03, H05, H09, H09 ablasyonu) 11'li ailede de reddediliyor: ablasyon p_Holm = 0.011. Hiçbir TUT ya da ÖLDÜR kararı Holm altında değişmiyor.

## 5. σ̂_d (tur 1–3 birleşik) ve K5 n — `sigma_hucre_resmi.csv`, `sigma_hucre_tum_K4.csv`, `sigma_vekil_aday.csv`, `sigma_d_esli.csv`

- **ON-KAYIT §5 mekanik kuralı (resmî):** hücreler B0 @T_94 (n=20, s 0.287), H03 0.5× @½T (0.425) ve H03 2× @2T (0.301). Tur 2–3 bu hücreleri değiştirmiyor.
  Kural adayı hücresi (H11, 300–314) **henüz yok**. Sonuç değişmedi: F testinde ½T için p 0.039 > 0.0167 → havuz kullanılır: **s\* = 0.338 → σ̂_d = 0.478 pp → n̂ = 37 ≤ 40 → K5 n = 40**.
- **Duyarlılık 1, bütün K4 hücreleri** (df ≥ 14, 14 hücre; tur 1–3): s\* = 0.334, σ̂_d = 0.472, n̂ = 36. Hiçbir hücre F testinde (0.05/14) ayrışmıyor.
- **Duyarlılık 2, aday hücresi için vekiller** (kural hücreleri + tek vekil):
  - B adayına yakın vekiller: H05_hl10 n̂ 35, H08 ×2 n̂ 35, H09 T94 n̂ 39.
  - A adayına yakın vekil: H04_w2x n̂ 34.
  - **Tek aşım: H04_w1p5x hücresi (sd 0.412) eklenirse s\* 0.356, σ̂_d 0.504 ve n̂ = 41 > 40.**
  - Yani H11'in seçilen aday hücresi ~0.41 pp ya da daha yüksek std gösterirse mühürde n̂ > 40 çıkar ve kullanıcıya bildirim gerekir. Bu durum şimdiden işaretlenmeli.
- **Ampirik eşleştirilmiş σ_d:** 16 çift (tur 1–3) havuzlandığında 0.384 pp ve formül n̂ 25 çıkıyor. En kötü çift H02 ε=0.1 − B0, 0.472 pp, n̂ 36. Kural eşleme kazancı varsaymaz; bu değer yalnız bilgi içindir.
- **Güç** (`guc_hesabi.guc_mc/mde_birlesik`, n=40, gerçek fark 0.3 pp, α_H = 0.05/9, MC 20 000):

  | σ̂_d | t-gücü | birleşik "Doğrulandı" gücü | birleşik %80 MDE |
  |---|---|---|---|
  | resmî 0.478 | 0.84 | 0.50 | 0.364 pp |
  | en kötü vekil 0.504 | 0.79 | 0.50 | 0.368 pp |

- **H_P5 n_uç = 69 değişmedi:** girdileri (H03 0.5× / 2× hücreleri) tur 2–3'te değişmedi.

## 6. N_dev ve bütçe — `n_dev_tur23.json`, `butce_tur23.csv`

- **N_dev** (`n_dev_say.py --baslangic 2026-10-19T07:35:00 --bitis 2026-10-20T03:17:04 --G 26.21 52.42 104.84`; tur 3 sonundaki sayım; açık uçlu sayım aynı, çünkü tur 3'ten sonra koşum yok) = **362**.
  - Dağılım: tur 1 sonu 217 + tur 2 **90** (H05b 10, H08 20+15, H02 30+15) + tur 3 **55** (H06 10, H04 45).
  - KAL2 ek-dahil koşum sayısı 47 (0.96 GPU-sa). Geliştirme GPU-sa **9.84**.
  - G dökümü ½T / T / 2T: **45 / 238 / 79** koşum (0.72 / 5.68 / 3.44 GPU-sa). H04'te w0.75 T'ye, w1.5 ve w2 2T'ye atandı.
  - Dışlanan: rc≠0 1 (bir KAL2 koşumu; m80 ön-uçuşları ön-uçuş seed kuralıyla dışlandı), ön-uçuş 50, veri_degil 41. Uyarı yok. TUR4-PLAN'ın tur 3 sonu öngörüsü (T 238, 2T 79) tuttu.
- **GPU-sa (Σ .done duvarı):**
  - Tur 2: **2.60** (109 koşum; analiz 90; duman/ön-uçuş/sürüklenme 0.44, bunun 0.17'si durdurulan `k4-tur2`).
  - Tur 3: **2.21** (62 koşum; analiz 55; M8 0.25).
  - K4 toplamı (tur 1–3): 5.51 + 2.60 + 2.21 = **10.32 GPU-sa**. TUR4-PLAN §2 tahminleri 2.6 / 2.3 idi ✓.
- **Durma kuralı** (ardışık 2 turda T_94 sabit-süre en iyi Δ < 0.3 pp):
  - Tur 2: H08 +0.54 → sayaç sıfırlandı.
  - Tur 3: T_94 kartı H06'nın en iyisi −0.72; H04 süre değiştirdiği için sayaca girmez → **sayaç 1/2**.
  - Tur 4 (H11) birleşim istisnasıyla zaten koşulur. H11'de en iyi aday T_94'te Δ < 0.3 kalırsa sayaç 2/2 olur → mühür.

## 7. Kırmızı bayraklar

1. **H05b usul sapması (karar etkisi yok):** m80'i kartın duman kuralı düşürmedi; ön-uçuşta genel beklenti kapısının erken durdurması düşürdü.
   "Çöktü" yerine "ilk 3 epoch şans düzeyi, tam koşu −29 pp" yazılmalı (§2a). Ön-kayıtlı mekanizma ayırıcısı S'yi öngördü; gerçekleşen Q.
2. **H08 ızgara kenarında:** argmax ×2 = ızgaranın üst kenarı (H05'teki m=10 durumunun benzeri). Kartın kenar kuralı yok. lr optimumu 23'ten büyük olabilir.
   **a_lr = 0.30103 bir alt sınırdır, nokta tahmin değildir.** B2 lr uzayı [2.875, 46] bu bölgeyi kapsıyor ✓.
3. **H05 × H08 etkileşim riski (B adayı için):** airbench'te head lr = m·lr. B adayında (m=10, lr 23) etkin head adımı tabanın 20 katı olur.
   Bu, H05b'nin m=20 rejimi (lr 11.5'te m10'a göre −0.41 pp, p 0.035, n=5). Gövde lr'si de değiştiği için doğrudan çıkarım yapılamaz; ancak toplamsallık beklenmemeli. H11 bunu doğrudan ölçer.
4. **H04 "görülmemiş" eşiğine yakın** (ē 1.74, GA üst 1.92, eşik 2.0; tetiklenmedi, arıza imzası yok) ve e **bütçeyle karışık** (§2b). K-ataması zayıf dayanaklı ve H11-A'da sınanır.
5. **σ̂_d vekil duyarlılığı:** yalnız H04_w1p5x benzeri bir aday hücresi (sd ≈ 0.41) n̂'yi 41'e çıkarıyor. Mühürde aday hücresiyle kural yeniden işletilmeli.

Süre ihlali, termal askı, bit-aynı sonuç, 0.793 aşımı ve sıfır ölçülü ikincil bedel görülmedi. Bunun tek istisnası H04 w0.75'in NLL artışı; bu zaten ÖLDÜR yönünde.

---

## Yönetici özeti

1. Tur 2 ve tur 3'te analize 145 koşum girdi (90 + 55). Bunlara 4.81 GPU-sa harcandı (K4 toplamı 10.32). N_dev 362 (G 45/238/79). Bütün süreler geçerli, termal durum temiz, sürüklenme 0 (bit-aynı tekrar).
2. **H05b ÖLDÜR:** m20 −0.41 [−0.77, −0.05], m40 −3.36 (n=5), m80 kullanılamaz (duman −29 pp, ön-uçuş kesildi) → m\* = 10, **a = 1**. Şefin kararı kural açısından doğru; "çöktü" ifadesi usul notuyla düzeltilmeli.
3. **H08 TUT:** lr ×2 doğrulamada +0.544 [0.40, 0.69], p 1.5e-6 (n=15, 15/15 seed pozitif) → a_lr = 0.301. Optimum ızgara kenarında, bu yüzden a_lr bir alt sınır.
4. **H02 ÖLDÜR:** ε=0.1 doğrulamada −0.22 [−0.48, +0.04], p 0.096. ε=0.2 aktarılıyor. F3 (ε=0.714, −2.48 pp) yanlışlandı. LS kalibrasyonu ε ile monoton değişiyor ama doğruluğu taşımıyor.
5. **H06 ÖLDÜR (tarama):** s4 −0.72, s8 −2.12 pp. Cutout kısa bütçede eksik uyumu artırıyor (train −8 pt). n_c terimi yok.
6. **H04 TUT — KESİN, w\* = 2:** sınır fazlası w2 +1.74 [1.56, 1.92] (Holm-p 2e-11), w1.5 +0.48 [0.25, 0.71], w0.75 −0.72. FLOP ekseninde de w2 +1.46. **A adayı KALIR** (geri çekilme koşulu tetiklenmedi).
   Sınırlılık: e bütçeyle karışık ve T_94'te w > 1 ölçülmedi.
7. σ̂_d resmî kuralda 0.478 pp ve n̂ 37 → **K5 n = 40** (değişmedi). Bütün K4 hücreleriyle n̂ 36. Tek vekil aşımı H04_w1p5x hücresiyle n̂ **41 > 40**; aday hücre mühürde kontrol edilmeli.
8. Durma sayacı 1/2. Tur 4 = H11 (istisna gereği koşulur).

## Şefe öneriler

1. ON-KAYIT §10 madde 24'teki H05b metni şöyle olsun: "m80, ön-uçuşta genel beklenti kapısıyla (val < 0.05 @ adım ≥ 129) kesildi. Kartın duman ıraksama ölçütü tetiklenmedi
   (duman 0.427, NaN yok). Seviye usul kararıyla düştü. Karar etkisi yok (max D̄ m20'de −0.41)." Bu metin rakip-kurucuya iletilmeli (o dosyaya ben dokunmadım).
2. H11 tahlilinde B adayının H05 × H08 etkileşimine (etkin head çarpanı 20) ve A adayının T_94/½T'deki performansına ayrıca bakılmalı. H04'ün e'si yalnız 102 s ve üzerinde pozitif.
3. Mühürde σ̂_d kuralı H11'in seçilen aday hücresiyle (300–314) yeniden işletilmeli. Aday std ≳ 0.41 pp çıkarsa n̂ > 40 olur → kullanıcıya bildirim.
4. a_lr = 0.301 ve a = 1 (head) "alt sınır" ya da "ızgara-kenarı" diye beyan edilmeli. H08 için ızgara genişletme kartı önerilmez: bütçe payı tur 4'e ayrıldı ve H11 doğrudan ölçecek.

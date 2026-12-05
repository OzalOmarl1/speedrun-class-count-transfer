# ÖN-KAYIT — Head yetersiz-eğitimi mekanizma ölçümü (post-hoc, makale için sonradan eklendi — deney-gelistirici)

- **Yazıldığı an:** 2026-10-27 13:30 (+03:00). Bu belge HİÇBİR mekanizma ölçümü (duman dahil) koşulmadan yazıldı.
  Ölçüm betiği o andaki hâli: `scripts/mek_head_olcum.py` sha256 `91b1066d858f155e3a2448a163055e208188b39d112a269134b134e8bce77ef8`.
  Bu belgeden sonra betikte yapılan her değişiklik (duman hatası düzeltmesi vb.) aşağıdaki "Değişiklik kaydı"na tarih + gerekçe ile
  yazılır. Öngörüler ve eşikler sonradan DEĞİŞTİRİLMEZ; yanlışlanan öngörü de raporlanır.
- **Statü:** post-hoc mekanizma ölçümü (K5 sonrası; mühürlü R kuralı, K5 kararları ve test sonuçları bu ölçümden ETKİLENMEZ).
  Yalnız train/val split (train'den ayrılmış val); test kümesi okunmaz (`--bolum val` sabit; `veri_sozlesmesi.alt_kumeler` val'de
  test.pt'yi açmaz). n = 3 seed/kol → **betimsel**; anlamlılık testi yapılmaz, Holm ailesine girmez.

## 1. Hipotez (mekanizma)
Softmax çapraz-entropide head satırı w_c'nin gradyanı G_c = s·Σ_i (p_ic − ỹ_ic)·h_i'dir. Kendi-sınıf (pozitif) terimi batch'in yalnız
~B/K örneğinden gelir; diğer-sınıf (negatif) terimi her örnekten gelir ama katsayısı p_ic ≈ 1/K mertebesindedir. İkisi de ~B/K ile ölçeklenir
→ sınıf-başı gradyan normu ve head'in adım-başı göreli güncellemesi ||Δw_c||/||w_c|| K büyüdükçe azalır (türetilmiş, başlangıç için ~1/K).
Gövdeye geri yayılan sinyal s·Wᵀ(p_i − ỹ_i) ise K'den büyük ölçüde bağımsızdır. Sabit adım sayısında (reçete 9.9 epoch) head yetersiz eğitilir;
m = K/10 head lr çarpanı (R'nin head bileşeni; aday C Ψ_K) gradyan kaynaklı güncellemeyi ~m kat büyüterek bunu telafi eder.
**Bilinen karıştırıcılar (önceden beyan):** (i) ayrık ağırlık bozunumu adım başına K'den bağımsız bir göreli güncelleme TABANI ekler
(head grubunda m ile lr·wd sabit tutulur) → rel_dw'deki K azalması bu tabanla sınırlanabilir; bu yüzden saf gradyan oranı ||g||/||w|| ikincil
ölçüt olarak raporlanır. (ii) B0'da val güveni/marjının K ile düşmesi görev zorluğu ile karışıktır; mekanizmaya özgü kanıt yalnız
(a) head–gövde karşıtlığı (P1c) ve (b) aynı K içinde RC − B0 farkıdır (P2, P3c). (iii) LS hedef marjı K ile BÜYÜR
(log(K(1−ε)/ε+1): K=10 → 3.71, 100 → 5.99, 200 → 6.69); bu yüzden marj LS optimumuna bölünerek de raporlanır.

## 2. Tasarım
- Model kodu: mühürlü `varyantlar/H05_headlr/airbench94_headlr.py` (sha `ceb3ce53…`), köprü `scripts/rakip_kos.py` AYNEN (K4 protokolü:
  `--isinma --isinma-epoch 1 --isinma-birak --norm kaynak`, `--bolum val`). Kanca yalnız çalışma zamanında, okur; eğitimi değiştirmez.
- Kollar: **B0** (m = 1; kaynak reçete) · **RC** = R'nin yalnız head bileşeni, m = `r_hyp_uret.psi(K,'C')['m']` = min(K/10, 40·11.5/lr):
  c100 m = 10, tiny m = 20 (lr 11.5, B 1024; diğer her şey kaynak). CIFAR-10'da RC ≡ B0 (m = 1) → **koşulmaz** (tanım gereği plasebo kol).
- Veri: cifar10 (K=10, 45 000 train / 5 000 val), cifar100 (K=100, 45 000 / 5 000), tinyimagenet32 (K=200, 90 000 / 10 000).
- Rejim: **birincil = aynı epoch (reçete 9.9 ep)** → CIFAR 426 adım, Tiny 862 adım. **İkincil = aynı adım**: Tiny 426 adım
  (train_epochs = 425.5/87 = 4.8908; varyant `MEK_*_tinyES`).
- Seed {100, 101, 102}. Koşumlar: B0_c10, B0_c100, RC_c100, B0_tiny, RC_tiny, B0_tinyES, RC_tinyES × 3 = **21**.
- Ölçüm: her 5 adımda (+ adım 1 + son adım) head / blok1–3 / gövde (= blok1–3 conv ağırlıkları) / bn_bias için ||g||, ||w||, ||Δw|| (optimizer
  adımının kendi güncellemesi), ||g||/||w||, pencere hareketi; head satır başına gradyan normu dağılımı, pozitif/negatif ayrışım,
  batch logit istatistikleri. Son: val (TTA'sız + TTA) ve 10 000'lik adımlı eğitim alt kümesinde acc, ort. p(doğru), doğru−en-iyi-diğer logit
  marjı, marj/LS-optimum, NLL; ağırlıkların başlangıçtan toplam göreli hareketi. **Koşum özeti** = adım 1 hariç ölçüm adımlarının ortalaması.
- Mekanik geçerlilik (her koşum): `mek_kanca_rec_hata_maks` (pozitif+negatif ayrışımın autograd head gradyanını yeniden kurma göreli hatası)
  ≤ 0.05; `mek_head_lr_orani_hata` ≤ 1e-6 (head grubu lr / gövde lr = m); `mek_adim_tutarli` = 1; `mek_olcum_sonlu` = 1.

## 3. Öngörüler ve yanlışlama ölçütleri (seed ortalamaları; `topla` → `ongoru.csv` bunları MEKANİK uygular)
Gösterim: H(x) = B0 kolunun head koşum-ortalaması rel_dw = ||Δw||/||w||; Gv(x) aynı, gövde; Sg(x) = sınıf-başı ort. gradyan normu.

| id | öngörü | DESTEK ölçütü | yanlışlanır |
|---|---|---|---|
| P1a | head rel_dw K ile azalır (B0) | H(c10) > H(c100) > H(tiny) | sıralama bozulursa (her çift ayrı satır) |
| P1b | azalma anlamlı büyüklükte | H(c100)/H(c10) ≤ 0.8 | > 0.8 |
| P1c | gövdede azalma çok daha küçük | [H(K)/H(c10)] / [Gv(K)/Gv(c10)] ≤ 0.6, K = 100 ve 200 | > 0.6 (ayrı ayrı) |
| P1d | sınıf-başı ort. gradyan normu K ile azalır | Sg(c10) > Sg(c100) > Sg(tiny) | sıralama bozulursa |
| P1e (ikincil) | saf gradyan oranı ||g||/||w|| de azalır (bozunum tabanından bağımsız) | head oranı c100/c10 ≤ 0.8 | > 0.8 |
| P2 | m = K/10 head rel_dw'yi K=10 düzeyine yaklaştırır | log-açık kapama f = 1 − \|log(RC_K/B0_c10)\| / \|log(B0_K/B0_c10)\| ≥ 0.5, K = 100 ve 200 | f < 0.5 (aşırı atış da f'yi düşürür) |
| P2t (ikincil) | aynı, head'in başlangıçtan toplam göreli hareketi | f ≥ 0.5 | f < 0.5 |
| P3a | B0 val ort. p(doğru) K ile düşer | c10 > c100 > tiny | bozulursa (zorlukla karışık — zayıf kanıt) |
| P3b | B0 val marj/LS-opt K ile düşer | c10 > c100 > tiny | bozulursa |
| P3c | RC kısmen toparlar | RC − B0 (seed-eşli ort.) > 0: val p(doğru), val marj; ikincil: eğitim-alt p(doğru); K = 100 ve 200 | ≤ 0 |
| P3d | toparlanma "kısmi" | RC_K val p(doğru) < B0_c10 val p(doğru) | ≥ (tam toparlanma — yine raporlanır) |

İkincil rejim (aynı adım, Tiny 426 adım): P1a-2, P1c-200, P1d-2, P2-tiny, P3c-tiny aynı ölçütlerle `rejim = esit_adim_426` satırlarında.
**Önceden beklenen büyüklükler (türetilmiş, kaba):** başlangıçta Sg ve head'in gradyan kaynaklı güncellemesi ~1/K → H(c100)/H(c10) gradyan
baskınsa ~0.1–0.3, bozunum tabanı baskınsa 0.5–0.8'e kadar çıkabilir; gövde oranı ~0.7–1.4. P2'de m = 10 gradyan kısmını ~10× büyütür;
bozunum tabanı m'den bağımsız olduğu için kapama f ∈ [0.5, 1.2] beklenir (aşırı atış mümkün).

## 4. Yorum kuralı (önceden)
- P1a–P1d + P2 DESTEK → "head, K ile seyrelen sınıf-başı sinyal yüzünden adım başına daha az hareket ediyor; m = K/10 bunu telafi ediyor"
  ifadesi makalede mekanizma kanıtı olarak (betimsel, n=3) kullanılabilir.
- P1c YANLIŞ (gövde de benzer azalıyorsa) → mekanizma head'e özgü değil; makalede "head-özgü" iddiası yazılmaz, yalnız ölçüm raporlanır.
- P2 YANLIŞ → head-lr kazancı güncelleme büyüklüğü telafisiyle açıklanamıyor; alternatif (logit ölçeği/kalibrasyon, P3) öne çıkar.
- P3c YANLIŞ → RC'nin doğruluk kazancı (H05: +2.4 pp) güven/marj artışıyla gelmiyor; raporlanır.
- Herhangi bir mekanik geçerlilik ölçütü düşerse o koşumun ölçümleri kullanılmaz ve neden raporlanır.

## Değişiklik kaydı (bu belgeden sonra betikte yapılan değişiklikler)
- 2026-10-27 13:33 (duman `20261027-133021_MEK_duman_c10_s100` SONRASI; öngörü/eşik DEĞİŞMEDİ): `mek_olcum_sonlu` bayrağı sıfır-başlatılmış
  bias'ların (bn_bias, beyaz_bias; ||w|| = 0) adım-1 `rel_*` oranlarını (0/0 = NaN, tanım gereği) sonlu-değil sayıyordu → bu durum hariç tutuldu.
  Duman verisinde yeni mantıkla sonlu-değil sayısı 0 (çevrimdışı doğrulandı). Ölçülen değerler değişmez.
- 2026-10-27 13:34 (`topla`/`ongoru` birim testi; ölçüm verisi yok): P3a/P3b bileşenlerinden biri eksikken durum "YANLIŞLANDI" yerine "VERİ_YOK".
  Kuyruk satırı zaman sınırı 15 → 30 dk (yalnız takılma koruması; dış GPU yükünde geçerli koşumu öldürmesin).
  Son betik sha256: `f3027c8ca662a05848a2524024626e7cda0de8b1858ae8de845e77a690ad45b9`.

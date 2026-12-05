# P2-DENETİM — "P2 YANLIŞLANDI" bir ölçüm hatası mı? (deney-gelistirici, 2026-10-27; GPU'suz, yalnız mevcut ölçümler)

**Karar: ölçüm doğru; P2 gerçek bir bulgu olarak YANLIŞLANDI kalıyor.** Yön, şefin özetinde varsayılanın TERSİ: RC'de head'in adım başı
göreli güncellemesi B0'dan KÜÇÜK değil, BÜYÜK (c100'de 2.5×, tiny'de 2.9×). m = K/10, güncellemeyi K=10 düzeyine "geri getirmiyor",
o düzeyi 1.7–1.8× **aşıyor**. Önceden yazılan formül aşırı atışı da cezalandırdığı için f < 0 çıkıyor (ONCEDEN.md §3: "aşırı atış da f'yi düşürür").
P2t'deki −333 ise formülün paydasının ≈ 0 olmasından geliyor (aşağıda §3): değer anlamsız, ama yanlışlama yine de doğru.
Kodda hata bulunmadı → düzeltme ve yeniden `topla` YAPILMADI. `ongoru.csv` değişmedi.
Denetim betiği: `scripts/mek_p2_denetim.py` (sha `169565c5…`). Çıktısı `sonuclar/mekanizma/p2_denetim.csv` (309 satır; bütün sayılar buradan).
Yeni öngörü ya da eşik yazılmadı; aşağıdakilerin hepsi betimseldir.

## 1. Tanımlar (kod: `scripts/mek_head_olcum.py`, sınıf `Olcer`)
- **rel_dw** = ||w_sonra − w_önce|| / ||w_önce||. `w_önce`, torch.optim step pre-kancasında alınıyor; `w_sonra` aynı `optimizer.step()`'in
  post-kancasında. Yani ölçülen şey tek bir SGD adımının kendi güncellemesi: Nesterov momentum (β = 0.85) ve PyTorch weight_decay terimi dahil;
  **lookahead hariç**. Airbench'te lookahead, step'ten SONRA ve her 5 adımda bir çalışıyor; o yüzden bu ölçüme girmiyor, `pencere_rel_dw`'ye giriyor.
  Koşum özeti = adım 1 hariç bütün ölçüm adımlarının ortalaması.
- **toplam_rel_hareket** = ||W_T − W_0|| / ||W_0||. W_0, adım-1 pre-kancasında alınan başlangıç ağırlığı. W_T, eğitim sonunda lookahead'in son
  `decay=1.0` kopyasından sonraki ağırlık. Head başlangıç normu küçük olduğundan (satır başına 0.579, nn.Linear varsayılanı) bu oran 1'i
  rahatça aşıyor (B0'da ≈ 2.5–2.9).
- **Ağırlık bozunumu airbench94'te lr'ye ve m'ye bağlı değil.** Grubun PyTorch weight_decay değeri wd/lr_grup. Adım başı bozunum
  lr_grup·sched(t)·(wd/lr_grup)·w = sched(t)·wd·w, burada wd = 0.0153·1024/kilostep = 0.001996. H05 varyantında head grubunun weight_decay'i
  wd/(m·lr) olduğu için bu çarpım m'den bağımsız kalıyor. Bu, ayrık parametrizasyonun tasarımı. **m yalnız gradyan terimini çarpıyor.**

## 2. RC'de head lr = m·lr gerçekten uygulanmış mı, ölçüm doğru mu?
- **Adım 1, doğrudan doğrulama.** Aynı seed iki kolda aynı başlangıç ağırlığını ve aynı ilk batch'i veriyor; head ||g|| oranı tam 1.000.
  O adımda ||Δw||_RC / ||Δw||_B0:
  - c100: **9.972 / 9.975 / 9.979** (m = 10)
  - tiny: **19.89 / 19.87 / 19.85** (m = 20)
  - gövde ||Δw|| oranı her ikisinde 1.000000.

  m'den küçük çıkan küçük fark beklenen bir şey: bozunum terimi m ile ölçeklenmiyor.
  → Kanca, lr ve ||Δw|| ölçümü doğru.
- **Eğitim boyunca m katlık etki neden 2.5–2.9×'e iniyor?** İki birbirini besleyen nedenle (koşum ortalamaları, `p2_denetim.csv` kosum_ort):

| kol | head satır normu (ort) | head ‖g‖ (ort) | ‖Δw‖ (ort) | rel_dw | lr·‖g‖/‖w‖ (gradyan kısmı) |
|---|---|---|---|---|---|
| B0_c10 | 1.69 | 68.6 | 0.101 | 0.0199 | 0.0113 |
| B0_c100 | 1.57 | 102.5 | 0.182 | 0.0133 | 0.0059 |
| RC_c100 | 3.57 | 68.3 | 1.045 | 0.0334 | 0.0176 |
| B0_tiny | 1.22 | 119.7 | 0.206 | 0.0127 | 0.0059 |
| RC_tiny | 4.15 | 65.3 | 1.999 | 0.0366 | 0.0186 |

  1. **||w|| büyüyor.** RC'de head satır normu B0'ın 2.3× (c100) ve 3.4× (tiny) katı. Son modelde head normu başlangıcın 6.4× ve 7.5× katı;
     B0'da 3.0× ve 2.4×.
  2. **||g|| küçülüyor.** RC daha iyi uyum sağladığı için head gradyanı B0'dakinin 0.67× ve 0.55× katı.

  Bu ikisi m = 10 / 20 çarpanının büyük kısmını sönümlüyor; sonuçta ||Δw|| oranı 5.7× ve 9.7×, rel_dw oranı 2.5× ve 2.9× kalıyor.
  Bozunumun burada bir payı yok: göreli bozunum her iki kolda aynı.
- **Bozunum tabanı (türetilmiş, yaklaşık).** Sabit yönde Nesterov kalıcı-durum çarpanı 1/(1−β) = 6.67. Buradan bozunumun tek başına
  ürettiği göreli adım ≈ 0.0133·sched(t) çıkıyor (koşum ortalaması 0.0072).
  - B0_c100'de eğitimin ikinci yarısında ölçülen rel_dw bu tahmine çok yakın: t/T = 0.5'te 0.0108 vs 0.0090, 0.75'te 0.0055 vs 0.0049,
    sonda 0.0013 vs 0.0011.
  - Yani B0'da, K = 100'de head'in adım başı hareketinin büyük kısmı K'den bağımsız ağırlık bozunumu. Gradyan kaynaklı kısım küçük.
  - B0_c10'da aynı noktalarda ölçüm tahminin 1.4–1.9× üstünde.
  - Bu, P1b'deki ölçülü 0.67 oranını da açıklıyor. Ham rel_dw K azalmasını sulandırıyor; saf gradyan kısmı lr·||g||/||w|| ise
    c100/c10 ve tiny/c10 için **0.52**.
  - Uyarı: vektörel ayrıştırma yapılmadı (momentum tamponu kaydedilmedi). Taban tahmini yön tutarlılığı varsayıyor, o yüzden bir üst-yaklaşık.

## 3. Formül: işaret/payda sorunu ve −333'ün kaynağı
Formül: f = 1 − |log(RC_K/B0_c10)| / |log(B0_K/B0_c10)|. Hesap `ongoru.csv` ile birebir aynı.

| | B0 log-açığı (payda, işaretli) | RC log-sapması (pay; + = aşırı atış) | f |
|---|---|---|---|
| P2-c100 (rel_dw) | −0.403 | +0.520 | −0.29 |
| P2-tiny (rel_dw) | −0.451 | +0.611 | −0.35 |
| P2-tinyES (rel_dw) | −0.288 | +0.755 | −1.62 |
| P2t-c100 (toplam hareket) | **+0.161** | +0.955 | −4.94 |
| P2t-tiny (toplam hareket) | **+0.0033** | +1.112 | **−333** |
| P2t-tinyES (toplam hareket) | −0.073 | +1.088 | −13.9 |

- **rel_dw satırları (P2) iyi tanımlı.** B0'da gerçek bir açık var (payda 0.29–0.45). RC bu açığı kapatmıyor, ters yönde açığın 1.3–2.6 katı
  kadar aşıyor; f < 0 doğru. İşaret sorunu yok: formül mutlak değer kullanıyor, bu da önceden yazılmış ve bilinçli bir seçim.
- **P2t satırlarında öngörünün öncülü yok.** Öncül, B0'da head toplam hareketinin K ile azalmasıydı. Gerçekte B0'da toplam hareket K'den
  bağımsız: c10 2.46, c100 2.89, tiny 2.47. Tiny'de payda 0.0033 → f = −333. Bu sayı büyüklük olarak anlamsız (sıfıra yakın bölmenin ürünü)
  ve makalede sayı olarak kullanılmamalı.
- Doğru okuma: B0'da "toplam hareket açığı" yok; RC toplam hareketi c10 düzeyinin 2.6–3.0 katına çıkarıyor. Önceden kayıtlı durum
  YANLIŞLANDI olarak kalır, çünkü "K=10 düzeyine yaklaştırır" iddiası bu ölçütte de tutmuyor.

## 4. Mekanizmayı doğru taşıyan büyüklük (betimsel; mevcut `olcum_son` / `olcum_adim`)
Son model değerleri, 3 seed ortalaması (`p2_denetim.csv` bolum = son):

| kol | head satır normu son (büyüme) | val doğru-logit / en-iyi-diğer | val marj (marj/LS-opt) | val p(doğru) | eğitim-alt p(doğru) / acc |
|---|---|---|---|---|---|
| B0_c10 | 1.70 (2.9×) | 3.02 / 0.43 | 2.60 (0.70) | 0.715 | 0.777 / 0.988 |
| B0_c100 | 1.73 (3.0×) | 4.31 / 3.28 | 1.04 (0.17) | 0.382 | 0.494 / 0.831 |
| RC_c100 | 3.73 (6.4×) | 4.78 / 3.56 | 1.22 (0.20) | 0.436 | 0.578 / 0.888 |
| B0_tiny | 1.38 (2.4×) | 3.45 / 3.61 | −0.16 (−0.02) | 0.177 | 0.213 / 0.520 |
| RC_tiny | 4.32 (7.5×) | 4.42 / 4.40 | 0.02 (0.003) | 0.259 | 0.331 / 0.635 |

Ölçümlerle tutarlı tek cümle:
**"K büyüdükçe B0'da head'in gradyan kaynaklı adım başı güncellemesi yarıya iner (lr·‖g‖/‖w‖: K=10 → 100/200 0.52×) ve adım başı hareketin çoğu
K'den bağımsız ağırlık bozunumuna kalır; head eğitim kümesinde bile LS hedefine uzak kalır (eğitim-alt p(doğru) 0.78 → 0.49 / 0.21; marj LS
optimumunun %70'inden %17'ye / ≈ 0'a düşer). m = K/10 head'in ağırlık normunu (dolayısıyla erişilebilir logit ölçeğini) 2.2–3.1× büyütür ve
uyumu kısmen toparlar (eğitim-alt p(doğru) +8.5 / +11.8 pp, val p(doğru) +5.4 / +8.2 pp, val marj +0.18); bunu adım başı göreli güncellemeyi
K=10 düzeyine eşitleyerek yapmaz, o düzeyi 1.7–1.8× aşar."**

Makale için uygun ifade, mekanizmayı **güncelleme büyüklüğünün eşitlenmesi** olarak değil, **head eksik uyumunun (logit marjı / doğru-sınıf
olasılığı / head normu) kısmen giderilmesi** olarak koymak. Bunu destekleyen ön-kayıtlı öngörüler P3a–P3d (hepsi DESTEK) ve P1a/P1b/P1d/P1e
(DESTEK). "Head-özgü" iddiası için P1c sınırda: c100 0.617 > 0.6 → YANLIŞLANDI, tiny 0.554 → DESTEK. Bu yüzden "head-özgü" iddiası yalnız ölçülü
yazılmalı. Gövde ||g||/||w|| c100/c10 oranı 1.10 (K'den bağımsız), head'inki 0.53. Bu karşıtlık betimsel olarak raporlanabilir.

## 5. Diğer gözlem (sorulmadı; ön-kayıtlı durum değişmez)
Aynı-adım rejiminde P1a-2 (B0_tinyES rel_dw 0.0149 > B0_c100 0.0133) ve P1c-200 (0.70) YANLIŞLANDI. Aynı adımda tiny'nin head'i c100'den daha az
değil, biraz daha çok hareket ediyor. Saf gradyan kısmı (0.0065 vs 0.0059) ve bozunum tabanı neredeyse aynı. Rejim farkı (whiten-bias 3 epoch =
261 adım, epoch-içi değerlendirme) dışında bir açıklama aranmadı. Betimsel olarak raporlanır.

# TASLAK — K4 tur 4 planı (birleşim kartı H11 → mühür → K5); 2026-10-20; şef onayı bekliyor; koşum/kuyruk YOK

*hipotez-tasarimcisi. Girdi: H11.md, ON-KAYIT-TASLAK.md (§2.3, §3, §4, §5, §9, §10, §13, §15), SIRALAMA.md, tahlil-tur1.md, orkestrasyon_durumu.md
(→ 01:06), tur 3 koşumları (H06 tarama 10/10; H04 12–13/15 seed, elle okundu). Hesaplar elle; şef `n_dev_say.py`, `b2_tpe.py pareto-pay` ve
`butce_doldurucu.py hesapla` ile doğrular. SIRALAMA.md bu turda yeniden yazılmadı; güncel sıralama/kapanış kaydı §5'te.*

## 1. Tur 4 içeriği (tek koşumlu kart: H11)
- **Adaylar** (H11 §1a): C = {H05} (ebeveyn) · B = {H05, H09, H08} · A = {H05, H09, H08, H04}. G = {26.21, 52.42, 104.84} s × seed **300–314**.
- **"TUT − LS" zorunlu adayı TETİKLENMEDİ** (H02 ÖLDÜR). H06 ÖLDÜR → cutout / n_c terimi yok. H10 tetiklenmedi (emekli).
- **Kuyruk sırası (öneri, deney-yürütücü):** a1 duman s900: A@½T (E 1.93: doldurucu/min_adim denetimi), A@T, B@T, C@T → a2 ön-uçuş: sürüklenme
  `B0_ab94` s900 [0.677, 0.707], `H05_hl10` s900 [0.706, 0.736] (±0.015) + A, B @T × 900/901. Tavan: H11 eşikleri (B: ön-uçuş ort ≤ B0 ön-uçuş ort
  0.694 + 5.4 = 0.748. A @T: yön kuralı yok, kaybetmesi öngörülüyor. Global 0.793) → a3 tam 135 koşum, seed-öncelikli serpiştirme
  (s300: C/B/A × ½T/T/2T, s301 …). Süre G ±%5 HER koşumda. Iraksama → aday düşer (kuyruk o adayın kalan satırlarını atlar; seed seçimi yok).
- **Ön koşul:** tur 3 kuyruğu bitmiş olmalı. H04 kararı (TUT, w\*=2) kalan seed'lerle değişemez (H11 §0). Tahlilci aksini bulursa önceden yazılı
  geri çekilme uygulanır: A çıkar.

## 2. Bütçe (GPU-sa, duvar; ek yük modeli SIRALAMA §1, w2 için ölçülmüş epoch-içi değerlendirme)

| Kalem | Koşum (N_dev) | GPU-sa | G (½T/T/2T) | Dayanak |
|---|---|---|---|---|
| Tur 1 (gerçek) | 170 (+ KAL2 ek-dahil 47) | 5.51 (N_dev 4.76 + KAL2 0.96 ayrıca) | 45/123/49 | tahlil-tur1 §7 |
| Tur 2 (gerçek ≈) | 90 (H05b 10, H08 20+15, H02 30+15) | ≈2.6 (N_dev ≈2.25) | 0/90/0 | k4-tur2(-v2), -dogrulama |
| Tur 3 (gerçek ≈) | 55 (H06 10, H04 45) | ≈2.3 (N_dev ≈2.00) | 0/25/30 (w0.75 → T; w1.5, w2 → 2T, log-en yakın) | k4-tur3 |
| **Tur 4 H11** | **135** | **3.76** (C 1.247, B 1.256, A 1.261) | 45/45/45 | H11 bütçe satırı |
| Tur 4 N_dev dışı (duman 4, ön-uçuş 4, sürüklenme 2) | (10) | 0.24 | — | — |
| **K4 toplam** | **N_dev 497** | **≈14.4** | **90/283/124** | 5.51 + 2.6 + 2.3 + 4.0 |
| **B2** (N_B2 ≥ 497 ve GPU-sa ≥ geliştirme) | ≥497 | **≈13.7–13.8** | 90/283/124 (hepsi ≥ 70 → taban eki yok) | geliştirme GPU-sa 5.72 + 2.25 + 2.00 + 3.76 = 13.73; N-eşitliği ≈ 90·60 + 283·90 + 124·150 s = 13.74 |
| **K4 + B2** | | **≈28.2** | | tavan ~31 → **pay ≈2.8** ✓ |

- B2 deneme sayısı (N−50)/2: ½T 20 · T 116 · 2T 37.
- **B0'ı 300–314'te koşmak (45 koşum ≈1.25 + B2 aynası 1.25 = 2.5 GPU-sa) ÖNERİLMEZ:** seçim adaylar arası eşleştirilmiş (C ebeveyn koludur).
  B0'a göre farklar vekil hücrelerle (B0_ab94 n=20; H03 0.5×/2× n=15) eşleşmemiş ve betimseldir. Tavan payı 2.8 bunu karşılasa da (30.7)
  belirsizlik ±1.3 ile sınırda kalır.
- **Genel toplam:** K3 ≈12.7 + K4/B2 ≈28.2 + K5 (n=40) ≈24.2 + H_P5 G-uç ek seed ≈3.4 + B2-hedef Tiny ≤8 ≈ **76.5** (tavan ~80 ✓).

## 3. Mühür öncesi kalan `[MÜHÜR-ÖNCESİ]` alanlar ve mühür adımları

**Doldurulacak alanlar (ON-KAYIT-TASLAK):**
1. §3.2 satır 241: R'nin son formülü (H11 §1 + seçilen aday), a_c (m: 1; lr: 0.30103; w: 0.30103 yalnız A seçilirse), sürücüler (hepsi K; n_c terimi
   yok), K_b, koruma yorumu (Ş1), her hedef için hyp JSON (T fonksiyonu; H11 §1b) + atama-değiştirme öngörüleri.
2. §3.2 tablo satırları: H02 → F1 (a=0, ε=0.2); H06 → Ψ'ye girmez; H08 → a_lr = 0.30103; H04 → sonuç (A seçilmezse "K-ataması yanlışlandı,
   genişlik Φ_T'de reçete").
3. §2.3: N_dev (`n_dev_say.py --baslangic 2026-10-19T07:35:00 --bitis <mühür anı> --G 26.21 52.42 104.84`, beklenen ≈497), geliştirme GPU-sa,
   G payları (`b2_tpe.py pareto-pay`). Uzay: `b2_tpe.py ara --head-lr-m-yildiz 10 --head-lr-m-max-test 40` (u = 40) + `uzay_ozeti` hash.
   B2-hedef: `--hedef-genislet R_tiny_params.json` + `b2_tpe.py uzay … --kapsama R_tiny_params.json` rc=0.
4. §3.1: kalibrasyon ve uygunluk sha256'larının yeniden doğrulanması (8671756e…, 0b82e28a…).
5. §5: σ̂_d kuralı, H11'in seçilen adayının @G hücreleri eklenerek yeniden işletilir (s\*, F testi, n̂). n̂ > 40 → kullanıcıya bildirim.
   n_uç = 69 yeniden denetlenir.
6. §10 madde 24 (K4 sapmaları): H05b m80 ön-uçuşta çöktü/düştü; sürüklenme bandı ±0.006 → ±0.015 (koşum öncesi şef); H04 sabit 9.9 epoch
   + "sınır fazlası"; H06 tarama ÖLDÜR; H10 emekli; H11 tasarım kararları (Ş1–Ş6); H11 yazılırken bütün bileşen sonuçlarının bilinmesi.
7. §13: sha256, tarih-saat, N_dev, G payları, R JSON'ları, σ̂_d/s\*/n̂/n.

**Mühür adımları (sıra):**
1. H11 koşulur → tahlilci (tur 2 + 3 + 4 resmî tahlil; H04 kesin) → S0–S3 ile R seçilir (kart Sonuç bölümü).
2. **R hyp üreticisi** (`scripts/r_hyp_uret.py`, henüz YOK; rakip-kurucu): girdi (veri, K, n_c, N, n_deger, T) → hyp JSON. Koruma (Ş1),
   ayrık batch (K_b), ızgara kırpma (Ş4), `geri_cekil`, `epoch_doldur` içerir. CPU testleri: K=10 → airbench94 aynen; CIFAR-100 → H11 §1a;
   Tiny/IN32 → H11 §1b tablosu (T = 106.78 / 143.23 örnekleriyle).
3. `R_cifar100_params.json`, `R_tiny_params.json`, `R_in32_params.json` (T parametrik; T_94^hedef K5'te B0'ın ilk 5 final seed'inin medyanı) üretilir.
4. B2 uzay kapsama denetimi (adım 3.3) rc=0; `n_dev_say` + `pareto-pay`; σ̂_d kuralı.
5. ON-KAYIT-TASLAK alanları doldurulur → son dosya + R JSON'ları + `butce_kalibrasyon.json` + `hucre_uygunluk.json` + B2 uzay özeti için
   **sha256** (`Get-FileHash -Algorithm SHA256`) → `orkestrasyon_durumu.md` ve `gunluk/deney-gunlugu.md`'ye yazılır. Mühürden sonraki her değişiklik §10'a girer.
6. Mühürden sonra: B2 (T_94 araması → ½T/2T, T_94 donmuşu ikinci başlangıç) → B2 donar → test kilidi (`TEST_KILIDI_ACIK`) → K5 tek oturum.

## 4. K5 kolları (mühürde sabit; ON-KAYIT §4–§5)

| Veri / bölüm | Kol | Bütçe noktaları | Seed | Hipotez |
|---|---|---|---|---|
| CIFAR-100 test | **R** (seçilen aday) | ½T_94, T_94, 2T_94 | 1000–1039 | H_P1, H_P2, H_P3, H_P4 |
| | **B0** (reçete; T_94'te 9.9 ep tanım; ½T/2T Ş2) | G | T: 1000–1039; ½T, 2T: **1000–1068** | H_P2, H_P5 |
| | **B2** (donmuş, her G kendi araması) | G | T: 1000–1039; ½T, 2T: **1000–1068** | H_P1, H_P4, H_P5 |
| | **B1@T_94** (ResNet-18, bütçe-farkında, derlemeli) | T_94 | 1000–1039 | H_P3 |
| | Ablasyon: R − head lr, R − batch, R − lr (R=B); + R − genişlik (R=A) | T_94 | 1000–1009 (10) | betimsel |
| | Betimsel: T_95/T_96 noktaları (≤10 seed) | T_95, T_96 | — | §4 betimsel |
| Tiny-ImageNet32 test (val 10k) | R (θ_R^Tiny), B0, **B2-aktarım** | T_94^Tiny | 2000–2039 | H_P6, H_P8 |
| | **B2-hedef** (İKİNCİL, konsol-maske, ≤8 GPU-sa; uzay R'nin Tiny değerlerini kapsayacak genişletilmiş) | T_94^Tiny | B2 arama 3000+ | betimsel |
| ImageNet32-100 test (val 5k) | R (θ_R^IN32: B/A'da w0.75×b512), B0, B2-aktarım | T_94^IN | 2000–2039 | H_P7, H_P9 |

H_P4 yalnız ortak 1000–1039'da. Holm tek aile H_P1–H_P9. Kollar serpiştirilir.

## 5. Sıralama güncellemesi (SIRALAMA.md §2–§5'in tur 4 karşılığı)
- **Tur 4 tek kart: H11** (puan hesabı gereksiz; R'yi kuran zorunlu kart, ON-KAYIT §9 birleşim istisnası). Yedek kart turu YOK (tur 5–8 iptal:
  bütçe payı 2.8 B0@300–314'e de, yeni karta da ayrılmıyor; mühür beklemede).
- **Kapanan / öldürülen kartlar:**
  - H02 öldü, çünkü ε=0.1 doğrulamada −0.217 pp [−0.48, 0.04] (n=15). LS 0.2 aktarılıyor, F3 (ε=0.714: −2.48) yanlışlandı.
  - H05b öldü, çünkü m=10'u geçen seviye yok: m20 −0.41, m40 −3.36 (n=5), m80 ön-uçuşta çöktü. Sonuç m\*=10, a=1, m_kararlı=40.
  - H06 öldü (taramada), çünkü s=4 −0.72, s=8 −2.12 pp (n=5). Cutout kısa bütçede yararsız, n_c terimi yok.
  - H03b ve H07b öldü (tur 1): epoch göreli ölçekte aktarılıyor; TTA verimli.
  - H01 iptal (KULLANICI A). H07 koşulmadan kapandı. **H10 emekli** (tetiklenmedi).
- **TUT:** H05, H09 (Ψ koşulu sağlandı, marj sınırda), H08, H04 (sınır fazlası; K-ataması H11-A'da sınanır), H03 (yalnız mutlak ölçekte).

## 6. Açık şef kararları (her biri için öneri; kullanıcı ön-onayı gereği öneri uygulanır)

| # | Karar | Öneri | Zaman sınırı |
|---|---|---|---|
| Ş1 | Ekstrapolasyon koruması m üzerinde mi, etkin head çarpanı m·lr/11.5 üzerinde mi? | **Etkin** (m·lr/lr_src ≤ m_kararlı = 40). Gerekçe: m_kararlı lr = 11.5'te ölçüldü, kararlılık mutlak head adımına bağlı. Tiny B/A'da m = 16.23 (mutlak 460; literalde 567 sınanmamış bölgede). Yalnız kararlılık bilgisi kullanılır, doğruluk değil. §10'a "koruma metni lr bileşeni TUT aldıktan sonra netleştirildi" yazılır | H11 koşumundan ÖNCE |
| Ş2 | K5'te B0@½T/2T epoch'u | B0 reçetesi + Φ_T doldurucu (E 4.826 / 19.850). B0@T_94 = 9.9 (tanım). R/B2 ile aynı kural. σ̂_d vekil hücreleri (H03 0.5×/2×) ön kayıttaki gibi kalır | Mühürden önce |
| Ş3 | Ayrık batch eşiği K_b | √(10·100) = 31.6 (iki hedefte de sonuç etkisiz) | Mühürden önce |
| Ş4 | Tiny genişlik 2.46 → ızgara | Kalibre ızgara üstü = 2 (yalnız A seçilirse geçerli) | H11'den önce |
| Ş5 | 300–314'te B0 kolu | Koşulmaz (§2) | H11 kuyruğundan önce |
| Ş6 | A@½T (E 1.93, 169 adım) min_adim / whiten_bias_epochs | Satır için min_adim muafiyeti; doldurucu reddederse DUR + şef | Kuyruk üretiminde |
| Ş7 | H10 id | Emekli; birleşim kartı H11 | — |

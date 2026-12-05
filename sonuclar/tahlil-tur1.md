# K4c — Tur 1 tahlili (H03 + H03b + H07b, H09 (+ablasyon), H05)

*deney-tahlilci, mod 2 (tur-tahlili), 2026-10-19 ~18:30, GPU'suz. Bütün sayılar `scripts/tahlil_tur1.py` ile koşum dosyalarından
hesaplandı (yeniden üretim: `"$PY" scripts/tahlil_tur1.py` → `sonuclar/tahlil-tur1/*.csv` + `ozet.json`). Her sayının koşum id'si
`sonuclar/tahlil-tur1/eslesik_kosumlar.csv`'de (kol, seed, run, ebeveyn run). Ham skill leaderboard'u (`$SK/leaderboard.py`, bütün seed'leri
karıştırır: K3 s0–4 + ön-uçuş 900/901 + ilk k4-tur1) yalnız kayıt için `sonuclar/tahlil-tur1/leaderboard_ham.md`; **karar tablosu aşağıdaki
`leaderboard_tur1.csv`'dir.***

**Kapsam / dürüstlük beyanı.**
- Girdi: `k4-tur1-v2` (153/153 rc=0), `k4-tur1-dogrulama` (31/31 rc=0), `k4-h05-kontrol` (1). İlk `k4-tur1` (aşama 3'te durdu, 9 koşum)
  analize GİRMEDİ, yalnız bütçede sayıldı. Duman ve ön-uçuş (900/901) analiz dışı.
- Seed seçimi yok: ebeveyn `B0_ab94` 100–104 ∪ 200–214 (n=20); H03 5 seviye × 200–214; H05 tarama 5 seviye × 100–104, doğrulama
  `H05_hl10` × 200–214; H09 100–104 ∪ 200–214 (n=20); ablasyon `H09_b512_ep9p9` × 200–214. Eksik/çift seed betikte durdurucu.
- Yalnız CIFAR-100 **val**. Hedef veri (tiny/in32) dizinleri ad süzgeciyle açılmadı; hiçbir analiz edilen `metrics.json`'da `test_*`
  yok (betik görürse durur). `coarse.pt`'den yalnız `fine_to_coarse` / `coarse_classes` kullanıldı.
- Şef denetimi: kart dosyaları 12:19:10'da yazılmış, ilk koşum 12:20:49 (kartlar koşumdan önce ✓); `k4-tur1-v2.beklenti.json` 12:37:56 <
  12:40:02 ✓; `k4-tur1-dogrulama.beklenti.json` 17:21:42 < 17:22:01 ✓. Ebeveyn zinciri kesintisiz (bütün kollar `--ebeveyn B0_ab94`).
- `preds.pt`'den yeniden hesaplanan doğruluk her koşumda `val_acc` ile 1e-3 içinde (assert); val indisleri bütün kol/seed'lerde aynı.

---

## 1. Leaderboard (CIFAR-100 val, TTA dahil; Δ seed-eşli vs `B0_ab94` aynı seed'ler) — `sonuclar/tahlil-tur1/leaderboard_tur1.csv`

err̄_B0 (ON-KAYIT §6: ebeveynin 200–214 ortalama hatası) = **30.48 %** → göreli sütun r = Δ̄/err̄_B0 (zorunlu, §6). Ebeveyn: 200–214 69.52 ±
0.25, 20 seed 69.56 ± 0.29. p = iki yönlü eşleştirilmiş t (kartın kendi testi §2'de). Süre: medyan `egitim_sure_sn`, beklenen = kart /
kalibrasyon değeri; bütün koşumlarda `sure_gecerli=1`.

| Kol | Rol | n | val_acc % (ort ± std) | Δ̄ pp | %95 GA | p (iki y.) | r (göreli) | NLL (Δ) | ECE (Δ) | Δ notta pp | T medyan s (oran) ±%5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0_ab94 | ebeveyn | 20 | 69.56 ± 0.29 | — | — | — | — | 1.495 | 0.271 | — | 52.90 (1.009) ✓ |
| H03_ep0p5x | eğri ½× | 15 | 61.47 ± 0.43 | −8.05 | [−8.26, −7.85] | <1e-7 | −0.264 | 1.813 (+0.317) | 0.281 (+0.010) | −7.63 | 26.78 (0.996) ✓ |
| H03_ep0p75x | eğri ¾× | 15 | 66.90 ± 0.32 | −2.62 | [−2.77, −2.48] | <1e-7 | −0.086 | 1.597 (+0.101) | 0.278 (+0.007) | −2.33 | 39.73 (0.996) ✓ |
| H03_ep1p5x | eğri 1.5× | 15 | 71.48 ± 0.32 | +1.97 | [+1.73, +2.20] | <1e-7 | +0.064 | 1.429 (−0.067) | 0.263 (−0.009) | +1.78 | 78.38 (0.996) ✓ |
| H03_ep2x | eğri 2× | 15 | 72.52 ± 0.30 | **+3.00** | [+2.81, +3.19] | <1e-7 | **+0.098** | 1.412 (−0.084) | 0.262 (−0.009) | +2.45 | 104.83 (1.002) ✓ |
| H03_ep3x | eğri 3× | 15 | 72.85 ± 0.31 | +3.33 | [+3.12, +3.54] | <1e-7 | +0.109 | 1.420 (−0.076) | 0.258 (−0.013) | +2.82 | 155.94 (0.996) ✓ |
| H05_hl0p25 | tarama | 5 | 63.75 ± 0.50 | −5.91 | [−6.84, −4.98] | 6.1e-5 | −0.194 | 1.878 (+0.385) | 0.334 (+0.062) | −5.58 | 52.95 (1.010) ✓ |
| H05_hl0p5 | tarama | 5 | 67.27 ± 0.53 | −2.39 | [−2.87, −1.92] | 1.5e-4 | −0.079 | 1.639 (+0.146) | 0.298 (+0.026) | −2.22 | 52.96 (1.010) ✓ |
| H05_hl2 | tarama | 5 | 70.80 ± 0.47 | +1.13 | [+0.66, +1.61] | 2.7e-3 | +0.037 | 1.406 (−0.088) | 0.254 (−0.018) | +1.34 | 53.10 (1.013) ✓ |
| H05_hl4 | tarama | 5 | 71.41 ± 0.31 | +1.75 | [+1.17, +2.32] | 1.1e-3 | +0.057 | 1.353 (−0.140) | 0.240 (−0.031) | +1.80 | 52.99 (1.011) ✓ |
| H05_hl10 | tarama | 5 | 71.98 ± 0.31 | +2.32 | [+1.77, +2.86] | 3.0e-4 | +0.076 | 1.309 (−0.185) | 0.231 (−0.040) | +2.43 | 53.02 (1.012) ✓ |
| **H05_hl10** | **doğrulama** | **15** | **71.93 ± 0.28** | **+2.41** | [+2.21, +2.62] | 3.7e-13 | **+0.079** | 1.310 (−0.186) | 0.232 (−0.039) | +2.63 | 52.60 (1.003) ✓ |
| **H09_b512_T94** | **karar** | **20** | **70.23 ± 0.38** | **+0.67** | [+0.48, +0.87] | 8.6e-7 | **+0.022** | 1.454 (−0.041) | 0.260 (−0.011) | +0.67 | 52.57 (1.002) ✓ |
| H09_b512_T94 | alt küme 200–214 | 15 | 70.27 ± 0.31 | +0.75 | [+0.55, +0.96] | 2.0e-6 | +0.025 | — | — | +0.83 | 52.57 |
| H09_b512_ep9p9 | ablasyon | 15 | 69.92 ± 0.37 | +0.40 | [+0.16, +0.63] | 2.7e-3 | +0.013 | 1.461 (−0.034) | 0.260 (−0.011) | +0.63 | 48.76 (0.995 / 49.00) ✓ |

- **Bit-bit aynı** (val_acc ve NLL ebeveynle aynı) seed: bütün kollarda **0** → plasebo değil. H05 m=1 GPU kontrolü
  (`20261019-123801_H05_hl1_kontrol_s900` vs `20261019-122706_B0_ab94_s900`): val_acc 0.6920 / 0.6920, notta 0.6726 / 0.6726 aynı; NLL
  1.4958630 / 1.4958644 (1.4e-6 kayan nokta farkı) → varyant m=1'de ebeveyne eşdeğer.
- **Süre:** 15/15 kol satırı medyan ±%5 içinde (oran 0.995–1.013); H09 bandı [49.80, 55.04] s içinde (52.57 s) → İNCELE-süre yok.
- **0.793 tavanı:** analiz edilen en yüksek tek koşum 0.7336 (H03 3×) → aşılmadı.

## 2. Kart kararları (kartın ön-kayıtlı kuralı, mekanik)

| Kart | Ön-kayıtlı test | Ölçülen | Karar | Bayrak |
|---|---|---|---|---|
| **H03** (mutlak) | Δ̄_2× > 0.94 pp VE tek yönlü t (H0: Δ ≤ 0.64) p < 0.05, n=15 | Δ̄_2× = +3.00 pp (sd 0.34), t = 26.8, p = 1e-13 | **TUT (mutlak ölçek)** | yok |
| **H03b** (göreli; birincil "epoch bozuldu mu") | TUT ⇔ r̄ > 0.1068 + δ_rel VE p(H0 r ≤ 0.1068) < 0.05; ters bozulma ⇔ r̄ < 0.1068 − δ_rel VE p(H0 r ≥ 0.1068) < 0.05; aksi ÖLDÜR | δ_rel = 0.3/30.48 = 0.00984 → bant [0.0970, 0.1166]; r̄ = **0.0984** ± 0.0107, GA [0.0925, 0.1044]; p(H0 r≤) = 0.995; p(H0 r≥) = 0.0045 | **ÖLDÜR** (göreli ölçekte aktarılıyor) | yok (r̄ < 0.358) |
| **H07b** | TUT ⇔ ē_TTA < −0.3 pp VE p < 0.05; aksi ÖLDÜR | ḡ = +2.13 ± 0.46 pp (n=20, GA [1.92, 2.35]); ē_TTA = **+2.09** ± 0.44 pp (n=15, GA [1.84, 2.33]); p(TUT yönü) ≈ 1 | **ÖLDÜR** (TTA tahsisi CIFAR-100'de de verimli) | yok (ḡ ∈ (0, 3.56)) |
| **H09** | n=20: TUT ⇔ Δ̄ ≥ +0.3 VE eşleştirilmiş t p < 0.05 | Δ̄ = **+0.67** pp (sd 0.42), GA [0.48, 0.87], t = 7.14, p = 8.6e-7; medyan süre 52.57 s | **TUT** | yok (Δ < 6; süre bandında) |
| H09 ablasyonu (önceden kayıtlı, koşullu) | Δ_A ≥ +0.3 VE p < 0.05 ⇒ kazanç adım sayısından → Ψ adayı | Δ_A = **+0.40** pp (sd 0.43), GA [0.16, 0.63], p = 0.0027 (862 adım, 48.76 s) | **adım bileşeni VAR → Ψ adayı (sürücü K)** | **sınırda**: GA alt ucu 0.16 < 0.3 (nokta tahmin marjın 0.10 pp üstünde) |
| **H05** | Tarama: max Δ̄ ≤ 0 → ÖLDÜR; aksi argmax → doğrulama n=15: TUT ⇔ Δ̄ ≥ +0.3 VE p < 0.05 (iki yönlü) | Tarama monoton: m 0.25 −5.91 / 0.5 −2.39 / 2 +1.13 / 4 +1.75 / 10 +2.32 → m=10; doğrulama Δ̄ = **+2.41** pp (sd 0.36), GA [2.21, 2.62], t = 25.6, p = 3.7e-13 | **TUT** (kart kuralı) | **"görülmemiş" tavanı (+2.0) aşıldı** — İNCELE kaydı açıldı ve kapandı (aşağıda) |

**H03 × H03b çapraz tablo:** mutlak TUT × göreli ÖLDÜR = **"ölçek yapıntısı" bulgusu** (A12 protokol bulgusu; kartın öngördüğü hücre).
Ayrıntı: r̄ 0.0984, C10 0.1068'in **altında** ve GA tamamen 0.1068'in altında (p = 0.0045), ama fark (−0.0084) ön-kayıtlı marjın (0.0098)
içinde → "ters bozulma" eşiğine 0.0014 kala ÖLDÜR. pp karşılığı (r̄ − 0.1068)·err̄_B0 = −0.26 pp. İkincil ölçek (rapor, karar değil):
log-odds kazancı Δℓ = 0.146 ± 0.017 vs C10 0.1198 → **log-odds ölçeğinde epoch C100'de daha değerli**. Yani "epoch aktarılıyor mu" sorusunun
cevabı ölçeğe bağlı: pp'de bozulmuş, göreli hatada aktarılmış (hafif eksik), log-odds'ta bozulmuş. Makale bunu üç ölçeği yan yana vererek
yazmalı; birincil (ön-kayıtlı) karar göreli → ÖLDÜR.

**H03 eğrisi (betimsel; `h03_egri.csv`):** 0.5× 61.47 · 0.75× 66.90 · 1× 69.52 · 1.5× 71.48 · 2× 72.52 · 3× 72.85 %. 2×→3× yalnız +0.33 pp
(doyum; ECE 0.26'da kalıyor). Göreli r_ℓ: −0.264 / −0.086 / 0 / +0.064 / +0.098 / +0.109. TTA kazancı bütçeyle **artıyor**: g_ℓ = 1.70 /
1.84 / 2.13 / 2.31 / 2.68 / 2.64 pp (C10'da Tablo 4'te ≈ sabit +0.76/+0.79) — H07b'nin ÖLDÜR'ünü bütçe boyunca güçlendirir.

**H05 İNCELE ("görülmemiş" Δ ≥ +2.0 pp) — durum: AÇILDI → TEŞHİSLE KAPANDI; karar kuralla TUT, bayrak raporda kalır.**
Doğrulamada Δ̄ = +2.41 pp, 13/15 seed'de fark ≥ 2 pp → tavan tam koşumda da aşıldı. Kayıt: `sonuclar/beklenti-ihlali.md` (2026-10-19
12:36; tavan kaynaksız sezgiseldi — kütüphane A1 tipik 1.0 × 2; CIFAR-100 head-lr için literatür değeri yok). Kapanış kanıtları (ölçülmüş):
(1) m=1 GPU kontrolü ebeveynle doğrulukta bit-aynı; (2) varyant sha tek değer `ceb3ce53…` (25 tarama + 15 doğrulama koşumu); (3) bütçe aynı
(426 adım, 52.60 s, n_egitim 45000 / n_deger 5000); (4) **doz-yanıt** pürüzsüz ve log m'de monoton (−5.91 → +2.32), m<1 simetrik zarar —
sızıntı/split hatası doz-yanıt üretmez; (5) mekanizma imzası beklenen yönde (§4: logit ölçeği ↑, NLL ↓, train kaybı ↓, az-tahmin edilen
sınıflar dengelendi). Tavan aşımı "görülmemiş kadar iyi = arıza" değil "kaynaksız tavan" olarak raporlanır; **kalan risk** yalnız K5'te taze
seed + kilitli testte sınanabilir (val seçim iyimserliği: m 5 seviyeden seçildi; doğrulama taze seed'de olduğu için seçim yanlılığı
doğrulama tahminine girmez).

## 3. Çoklu karşılaştırma (Holm) — `holm_tur1.csv`

ON-KAYIT §5'in Holm ailesi yalnız K5 doğrulayıcı testleri (H_P1–H_P9) içindir; K4 kararları "keşif" düzeyindedir ve §6'da **Holm dışı**
tanımlıdır. Bu yüzden aşağıdaki Holm **ön-kayıtlı karar kuralı değil, duyarlılık denetimidir** (karar değiştirmez):

| Test (kartın p'si) | p | Holm (5 kart testi) | Holm (+ablasyon, 6) |
|---|---|---|---|
| H03 mutlak (tek yönlü, H0 Δ ≤ 0.64) | 9.8e-14 | 4.9e-13 ✓ | 5.9e-13 ✓ |
| H05 doğrulama (iki yönlü) | 3.7e-13 | 1.5e-12 ✓ | 1.8e-12 ✓ |
| H09 n=20 (iki yönlü) | 8.6e-7 | 2.6e-6 ✓ | 3.4e-6 ✓ |
| H09 ablasyon (iki yönlü) | 2.7e-3 | — | **8.2e-3 ✓** |
| H03b TUT yönü | 0.995 | 1 | 1 |
| H07b TUT yönü | ≈1 | 1 | 1 |

Bütün TUT/Ψ kararları Holm altında da ayakta; en kırılgan olan ablasyon (8.2e-3) — p değil, **marj** (GA alt 0.16 < 0.3) kırılgan.

## 4. Mekanizma kanıtı (betimsel; preds.pt, seed 200–214, n=15/kol) — `mekanizma_*.csv`

| Ölçü (ebeveyn → kol; Δ, eşleştirilmiş p) | B0_ab94 | H05_hl10 | H09_b512_T94 | H09_ep9p9 | H03_ep2x |
|---|---|---|---|---|---|
| NLL | 1.496 | 1.310 (−0.186, p 5e-20) | 1.454 (−0.042) | 1.461 (−0.034) | 1.412 (−0.084) |
| ECE (15 kutu) | 0.271 | 0.232 (−0.039) | 0.261 (−0.011) | 0.260 (−0.011) | 0.262 (−0.009) |
| ort. güven − doğruluk | −0.271 | −0.232 | −0.261 | −0.260 | −0.262 |
| T_opt (NLL) | 0.539 | 0.591 (+0.053) | 0.546 | 0.550 | 0.552 |
| ortalama logit L2 normu | 8.52 | **9.67 (+1.15, +%13.5, p 5e-21)** | 8.40 (−0.12) | 8.55 (+0.03) | 7.52 (−1.00) |
| doğru tahminlerde medyan logit boşluğu (LS opt. 5.99) | 5.22 | 5.66 (+0.44) | 5.31 (+0.10) | 5.32 (+0.10) | 5.28 (+0.07) |
| sınıf başına tahmin sayısı std (ideal 0) / en az tahmin edilen sınıfın sayısı (50 gerçek) | 7.10 / 29.5 | **5.94 / 35.6** | 6.79 / 30.8 | 6.84 / 29.1 | 5.85 / 33.9 |
| son-batch train doğruluğu / kaybı (stdout) | 79.9 % / 2.099 | 85.2 % / 1.955 | 81.3 % / 2.051 | 79.7 % / 2.096 | 90.1 % / 1.832 |
| seed başına düzelen / bozulan örnek (5 000'den) | — | 374 / 253 | 303 / 265 | 282 / 262 | 407 / 256 |
| süper-sınıf içi / arası hata oranı (%) | 10.83 / 19.65 | 9.78 / 18.29 | 10.48 / 19.25 | 10.64 / 19.44 | 9.73 / 17.75 |
| Δ zor-25 sınıf / orta-50 / kolay-25 (pp) | — | +5.46 / +1.67 / +0.84 | +1.93 / +0.50 / +0.09 | +0.85 / +0.35 / +0.05 | +6.91 / +2.16 / +0.77 |
| Spearman(B0 sınıf doğruluğu, Δ sınıf) | — | −0.48 | −0.46 | −0.28 | −0.64 |
| artan / azalan sınıf sayısı | — | 81 / 19 | 68 / 31 | 57 / 39 | 84 / 16 |

**H05 (head lr ×10).** (i) Logit ölçeği büyüdü (+%13.5 norm, +0.44 boşluk), taban az-güvenli olduğu için NLL/ECE **iyileşti**; güven −
doğruluk hâlâ negatif (−0.232 < 0) ve ECE düştü → kartın bedel bayrağı (ECE > 0.321 veya güven − doğruluk > 0) **tetiklenmedi**.
(ii) Kartın mekanizması ("her sınıf satırı pozitif gradyanı örneklerin ~1/K'sından alır → head eksik öğrenir") ile uyumlu bağımsız imza:
ebeveynde bazı sınıflar sistematik az tahmin ediliyor (en az tahmin edilen sınıf 29.5/50), m=10 tahmin dağılımını dengeledi (35.6; std
7.10 → 5.94) ve **kazancın kütlesi zor sınıflarda** (zor-25 +5.46 pp vs kolay-25 +0.84; Spearman −0.48). En çok artan sınıflar otter
+22.3 pp (taban 25.7 %), seal +12.4 (22.8 %), rabbit +9.9, turtle +8.8, couch +8.7; süper-sınıf: aquatic_mammals +7.87 (taban 46.3, en zor),
small_mammals +5.60, large_omnivores +4.40, reptiles +3.95; tek negatif vehicles_2 −0.21. Hata türü: içi −1.05, arası −1.36 pt (ikisi de
düştü; iç pay 0.355 → 0.348). (iii) Sınıf profili **H03 2× epoch'la neredeyse aynı** (aynı sınıflar, aynı süper-sınıf sırası) → H05 bütçe
artışının head'e yoğunlaşmış eşdeğeri gibi davranıyor; **sonuç: H05 ile epoch/bütçe etkileşimi güçlü olası** (2T'de kazanç küçülebilir —
birleşim kartı G ızgarasında ölçmeli). Train doğruluğu 79.9 → 85.2 %: eksik uyum azaldı (sızıntı imzası değil: sızıntı val'i
train'den bağımsız yükseltirdi).

**H09 (b512 @T_94).** Kalibrasyon değişimi küçük (NLL −0.042), logit ölçeği değişmedi (−0.12) → H05'ten farklı mekanizma: daha çok
optimizasyon adımı (924 vs 426). Kazanç yine zor sınıflarda (zor-25 +1.93 / kolay-25 +0.09; seal +6.8, otter +5.1; aquatic_mammals +3.87).
**Ablasyon ayrıştırması (seed 200–214, eşleştirilmiş):** Δ_T94 = +0.75 pp = **adım bileşeni** Δ_A(b512 @ 9.9 ep, 862 adım, %7 DAHA AZ süre)
+0.40 [0.16, 0.63] + **ek epoch/örnek-hızı bileşeni** Δ(T94 − ep9.9) +0.35 [0.11, 0.59] (p 0.0068). İkinci bileşenin H03 eğrisinden
öngörüsü (1×→1.5× log-epoch eğimiyle +%7.2 epoch) **+0.34 pp** → ölçümle uyumlu. H03 sınırına göre sınır fazlası: H09_T94 +0.81 pp
(p 1e-6), ablasyon +1.08 pp (p 1.5e-7; daha az sürede daha yüksek). Okuma: kazancın yaklaşık yarısı görev-bağlı adım açlığı (Ψ adayı),
yarısı bu GPU'daki örnek-başı hız avantajının epoch'a dönüşmesi (Φ_T). Ancak adım bileşeninin %95 GA'sı marjı (0.3) kapsıyor.

**H03 2×.** Logit normu DÜŞTÜ (−1.00) ama güven arttı (ort. güven +0.039) → daha keskin değil, daha doğru sıralanmış logit; train 90.1 %
(eksik uyumun çoğu giderildi). **H10 tetikleyicisi (SIRALAMA §3):** H03 2× doğru tahminlerde medyan logit boşluğu 5.28 < 5.69 →
**tetiklenmedi** (yalnız H02 TUT alırsa yazılır).

## 5. σ_d yeniden ölçümü ve K5 n — `sigma_d.csv`, `sigma_hucre.csv`

Eşleştirilmiş fark std'leri (pp): H05 0.365 · H09 (n=20) 0.421 · ablasyon 0.425 · H03 0.5× 0.368 / 0.75× 0.262 / 1.5× 0.428 / 2× 0.341 / 3× 0.380.
Havuzlanmış (df-ağırlıklı, 8 çift) **σ_d = 0.379 pp**; yalnız H05/H09/H03-2× **0.382 pp** (çiftler ortak ebeveyni paylaştığı için bağımsız
değil; betimsel). Kollar arası korelasyon −0.14…+0.59 (yakın H03 seviyelerinde 0.50–0.59: eşleme orada kazandırıyor; uzak kollarda ≈0).

**ON-KAYIT §5 mekanik kuralı:** df ≥ 14 hücreler: B0_ab94 @T_94 (n=20) s = 0.287 pp; ½T_94 ≈ H03 0.5× (26.78 s; G 26.21) s = 0.425; 2T_94 ≈
H03 2× (104.83 s; G 104.84) s = 0.301. F testi (her hücre vs geri kalanı, eşik 0.05/3 = 0.0167): ½T hücresi F = 2.10, p = 0.039 → **eşik
altında değil** → havuz kullanılır: **s\* = 0.338 pp → σ̂_d = √2·s\* = 0.478 pp → n̂ = 37 ≤ 40 → K5 n = 40** (kural: aşağı inilmez; K4
varyansı görüldükten sonra n küçültülmez). Not: kural adayı hücresi (birleşim kartı, 300–314) henüz yok; mühürde bu hücre eklenip kural
yeniden işletilmeli (aday daha değişkense n̂ > 40 çıkabilir → kullanıcıya bildirim). Ampirik eşleştirilmiş σ_d (0.379) ile formül n = 25
çıkardı — yalnız bilgi; kural eşleme kazancı varsaymaz.
K5 çift testlerinin gücü (n = 40, σ̂_d 0.478, Holm en sıkı basamak, MC 20 000): t-gücü 0.84; birleşik "Doğrulandı" gücü gerçek fark δ'da
0.50; birleşik %80 MDE **0.364 pp** (planlama 0.37).

**H_P5 güç notu (ölçülmüş hata değerleriyle; `guc_hesabi.py` fonksiyonları):** planlamadaki err_B0 ½T ≈ 0.42 / 2T ≈ 0.26 yerine ölçülen
**0.385 / 0.275** (H03 0.5× / 2×, n=15), hücre std'leri 0.425 / 0.301 pp. d_s = r_s(½T) − r_s(2T) sd'si 0.0219 (hücre std'leriyle; s\* ile
0.0214) — planlama 0.0228. δ_rel = 0.00983 için formül n = **69** (s\* ile 66; planlama 74). n = 40'ta: t-gücü 0.47–0.50, birleşik güç
0.43–0.45 (planlama ≈0.40), birleşik MDE_rel **0.0131–0.0134** (T_94 ölçeğinde ≈0.40–0.41 pp). n = 74'te bile birleşik güç δ_rel'de 0.50
(birleşik kural gerçek fark marjdayken yazı-tura). **Sonuç:** ölçüm tabloyu az iyileştirdi ama değiştirmedi — H_P5 n = 40'ta δ_rel düzeyini
kaçırabilir; şefin önceden yazdığı "G-uç kollarını 74 seed'e çıkarma (≈+4 GPU-sa)" sorusu için gereken n artık ≈ 66–69 (≈+3.3–3.6
GPU-sa tahmini, aynı ek yük modeliyle orantılı). Uyarı: B2 hücrelerinin varyansı B0'ınkine eşit varsayıldı; B2/R konfigürasyonları
(muon örneğindeki gibi) daha değişken olabilir.

## 6. Kural (R) için çıkarımlar

- **Ψ'ye aday bileşenler (tek-değişkenli TUT, taze seed):** (1) **head lr çarpanı m_h (H05; sürücü K)** — m̂\* = 10 → a = log10(10)/log10(100/10)
  = **1** (doğrusal "m ∝ K"). Ancak **m̂\* tarama ızgarasının üst kenarında** ve eğri monoton (4 → 10 arasında +0.57 pp, hâlâ artıyor; yavaşlıyor:
  ikiye katlama başına ≈ +0.6 → +0.4 pp). Optimum ≥ 10 olabilir → a ≥ 1 alt sınır, nokta tahmin değil. **m > 10 sınanmadan a sabitlenmemeli**
  (H05b: örn. m ∈ {20, 40}, ebeveyn B0_ab94, taze 5+15 seed; karar kuralı aynı; kenar kuralı: yine kenarsa üst kenar a ile R yazılır ve
  "alt sınır" diye beyan edilir). (2) **batch (H09; sürücü K, ayrık {512, 1024})** — ön-kayıtlı koşul (ON-KAYIT §3.2: H09 TUT VE Δ_A ≥ 0.3, p < 0.05)
  **sağlandı**, fakat marj sınırda (GA alt 0.16). Ψ'ye alınırsa ayrık eşik (hangi K'da 512) mühürde yazılmalı; Tiny'de (K=200) 512, IN32-100'de
  (K=100) 512 → **IN32-100'de w1×b512 bellek-uygun DEĞİL** → ON-KAYIT §3.1 `[ŞEF — yalnız H09 TUT alırsa]` seçeneği (a) w0.75×b512 / (b)
  "batch kaynaklı önerilerde önce B=1024'e dön" **şimdi şef kararı gerektiriyor**.
- **Φ_T'de kalanlar (Ψ'ye girmez):** epoch (H03b ÖLDÜR: göreli ölçekte aktarılıyor; Φ_T doldurucusu yeterli), TTA düzeyi 2 (H07b ÖLDÜR; g bütçeyle
  artıyor). H09'un ≈ yarısı (örnek-başı hız → +%7 epoch) Φ_T/donanım katmanı.
- **Etkileşim uyarısı:** H05, H09 ve H03 aynı hata kütlesini (zor sınıflar, eksik uyum) hedefliyor; sınıf profilleri benzer → toplamaları
  **toplamsal olmayabilir** ve 2T_94'te H05/H09 kazancı küçülebilir. Birleşim kartı (tur 4) G = {½,1,2}·T_94'te bunu ölçmeli; özellikle
  H_P4/H_P5 için bütçe-etkileşim imzası.
- **B2 adaleti (önemli):** `scripts/b2_tpe.py` arama uzayında `head_lr_mult` log-[0.25, **10.0**]. CIFAR-100'de B2 R'nin değerine (10) ancak
  sınırda erişir; R hedeflerde m_h = (K/10)^a ile Tiny'de (K=200) **≥ 20** üretir → B2-hedef (Tiny TPE) bu değere **erişemez**, B2-aktarım
  CIFAR-100 değerini taşır. "B2 kuralın dokunabildiği her düğmeyi kapsar" ilkesi (ON-KAYIT §2.3) için üst sınır, R'nin herhangi bir hedefte
  kullanacağı en büyük m'yi (H05b sonucuna göre; en az 20, a > 1 çıkarsa daha fazla) kapsamalı. Bu değişiklik B2 lehine (cömertlik yönü) ve
  B2 koşulmadan önce yapılırsa ön-kayıt sapması olarak §10'a yazılır; yapılmazsa hakem "B2 R'nin bölgesine giremiyordu" der. Batch uzayı
  {512, 1024, 2048} H09 değerini zaten kapsıyor ✓.

## 7. Bütçe sayacı (`butce_tur1.csv`, `n_dev_tur1.json`)

| Kalem | Koşum | GPU-sa (Σ .done duvarı) | Kuyruk açıklığı |
|---|---|---|---|
| `k4-tur1` (ilk, aşama 3'te durdu; analiz dışı) | 9 | 0.248 | 0.255 sa (12:20–12:36) |
| `k4-h05-kontrol` (m=1) | 1 | 0.023 | — |
| `k4-tur1-v2` | 153 | 4.527 (duman/ön-uçuş 0.459) | 4.680 sa (12:40–17:21) |
| `k4-tur1-dogrulama` | 31 | 0.711 (duman 0.022) | 0.739 sa (17:22–18:06) |
| **Tur 1 toplam (gerçek)** | **194** | **5.51** | 5.70 sa duvar |

- Plan: 4.88 (+0.36 ablasyon) = 5.24 GPU-sa; gerçek 5.51 (+0.27: ilk kuyruğun durması 0.25 + kontrol 0.02). M8 (duman/ön-uçuş/durma/kontrol) 0.75.
- **N_dev** (`n_dev_say.py --baslangic 2026-10-19T07:35:00 --G 26.21 52.42 104.84`; ara sayım): **217** = K4 tur 1 **170** (B0 20, H03 75,
  H05 40, H09 20, ablasyon 15; 4.76 GPU-sa) + KAL2 ek-dahil 47 (0.96 GPU-sa); geliştirme GPU-sa 5.72; G dökümü ½T 45 / T 123 / 2T 49 koşum
  (0.72 / 2.96 / 2.04 GPU-sa); dışlanan: ön-uçuş 24, rc≠0 1, veri_degil 41; uyarı yok.
- **Kalan K4 + B2 (tavan 30):** harcanan K4 5.51 + B2'nin bugüne kadarki aynası ≥ 5.72 = 11.23 taahhüt. SIRALAMA §4 planıyla tur 2–4
  geliştirme ≈ 8.60 (H02 1.12, H08 0.87, H01 0.50, H04 1.75, H06 0.62, birleşim 3.74) + M8 ≈ 0.6 + B2 aynası ≈ 8.6 → K4+B2 ≈ **29.0**
  (+ B2 G-taban düzeltmesi ≈ +0.3) → tavana **≈0.7–1.0 GPU-sa** kalıyor. **H05b (25 koşum ≈ 0.62 + B2 aynası 0.62 + M8 ≈ 0.07 ≈ 1.3) sığmaz**;
  ön-kayıtlı kesme sırası: (1) yedek kaldırılır, (2) birleşim kartı aday sayısı 3 → 2 (−2.5 K4+B2). Alternatif: H01 kontrol kartı (0.50 +
  0.50 B2) yerine H05b — şef/kullanıcı kararı. Genel toplam (K3 ≈12.7 + K4/B2 ≈29–30 + K5 n=40 ≈24.2 + B2-hedef ≤8) ≈ 74–75 / 75.

## 8. Durma kuralı denetimi (konu.md: ardışık 2 turda en iyi val Δ < 0.3 pp, sabit süre bütçesinde → K5)

Tur 1'in sabit süre (T_94) altındaki en iyi kazancı: **H05_hl10 +2.41 pp** (H09 +0.67). ≥ 0.3 pp → sayaç **0/2**, **tetiklenmedi**.
(H03 bütçeyi değiştirdiği için bu sayaca girmez.) Tur ≤ 8 sınırına 7 tur var.

## 9. Kırmızı bayrak özeti

1. **H05 "görülmemiş" tavanı aşıldı** (+2.41 > +2.0; 13/15 seed) — İNCELE açıldı/kapandı (beklenti-ihlali.md + bu raporun §2/§4 kanıtları);
   karar TUT, bayrak raporda ve makalede kalır. Kalan doğrulama: K5 kilitli test.
2. **H09 ablasyonu marjda** (Δ_A +0.40, GA [0.16, 0.63]) — Ψ'ye girişi mekanik olarak sağlandı ama kırılgan; mühürde beyan.
3. **H05 optimumu ızgara kenarında** (m=10) — a = 1 bir alt sınır; R yazılmadan önce m > 10 sınanmalı.
4. (bilgi) H03b r̄ ters-bozulma eşiğine 0.0014 yakın; göreli ölçekte CIFAR-100'de epoch istatistiksel olarak biraz DAHA AZ değerli ama marj içinde.
Bit-aynı yok, süre ihlali yok, 0.793 yok, ikincil metrikte bedel yok (bütün TUT kollarında NLL/ECE iyileşti; süre değişmedi).

---

## Yönetici özeti

1. Tur 1 bitti: 194 koşum, 5.51 GPU-sa (plan 5.24; fark ilk kuyruğun durması). N_dev +170 (toplam 217, KAL2 dahil); hepsi rc=0, süreler ±%5 içinde.
2. **H05 (head lr ×10) TUT:** +2.41 pp (n=15, GA [2.21, 2.62], p 4e-13; göreli r = 0.079); turun en büyük sabit-süre kazancı.
3. H05 "görülmemiş" tavanını aştı; İNCELE teşhisle kapandı (m=1 kontrol bit-aynı, doz-yanıt pürüzsüz, logit ölçeği/NLL/az-tahmin imzası mekanizmayla uyumlu).
4. **H09 (b512 @T_94) TUT:** +0.67 pp (n=20, p 9e-7); ablasyon ≈ yarı adım sayısı (+0.40, Ψ adayı, marj sınırda) + yarı örnek-hızı/epoch (+0.35 ≈ H03 eğrisi öngörüsü +0.34).
5. **H03 mutlak TUT (+3.00 pp) ama H03b göreli ÖLDÜR** (r̄ 0.098 vs C10 0.107, marj içinde) → "ölçek yapıntısı" protokol bulgusu (A12); log-odds'ta ise epoch C100'de daha değerli.
6. **H07b ÖLDÜR:** TTA tahsisi aktarılıyor (ē_TTA +2.09 pp; TTA kazancı bütçeyle 1.7 → 2.7 pp artıyor).
7. Bütün kazançlar zor sınıflarda (aquatic_mammals, small_mammals; otter +22 pp H05'te) — H05, H09, H03 aynı eksik-uyum kütlesini hedefliyor → etkileşim olası.
8. σ̂_d (ON-KAYIT kuralı) 0.478 pp → n̂ 37 → **K5 n = 40 kalır**; H_P5 için ölçülmüş hatalarla gereken n ≈ 66–69, n=40'ta birleşik güç ≈ 0.44.
9. Durma kuralı tetiklenmedi (0/2). K4+B2 tavanına plan sonrası ≈0.7–1.0 GPU-sa kalıyor; H05b sığmıyor → kesme/ikame kararı gerekir.
10. B2 uzayında head_lr_mult üst sınırı 10 = R'nin CIFAR-100 değeri; R hedefte ≥20 kullanacak → B2 uzayı B2 koşulmadan genişletilmeli (adalet).

## Şefe öneriler (tur 2)

1. **H05b (m > 10; örn. {20, 40}, 5 tarama + 15 doğrulama)** — R'nin a üssü için gerekli (optimum kenarda). Bütçe için: H01 (kontrol) yerine
   ya da birleşim aday sayısını 3 → 2'ye indirerek (ön-kayıtlı sıra). hipotez-tasarimcisi kartı koşumdan önce yazmalı; "görülmemiş" tavanı
   bu kez H05 ölçümünden türetilmeli (kaynaksız sezgisel değil).
2. **ŞEF KARARI gerekiyor (ON-KAYIT §3.1, H09 TUT ile tetiklendi):** IN32-100'de batch-kaynaklı b512 önerisi için (a) w0.75×b512 / (b) önce B=1024'e dön.
   Ayrıca H09'un Ψ girişi marjda → mühürde "ayrık eşik + sınırda kanıt" beyanı; K5 ablasyonunda "R − batch" zorunlu.
3. **B2 `head_lr_mult` üst sınırını** R'nin hedeflerde kullanacağı en büyük m'yi kapsayacak şekilde genişlet (B2 koşulmadan; §10 sapma, B2 lehine).
4. Tur 2 planı (H02, H08, H01) korunabilir; H08 (global lr) H09 ve H05 ile birlikte yorumlanmalı (üçü de "adım başına ilerleme"). H02'nin
   F3 dalı: H05 logit ölçeğini zaten büyüttü (boşluk 5.66) → H02 sonucu H05'siz tabanda yorumlanır; birleşimde ε × m etkileşimi beklenir.
5. Birleşim kartı (tur 4) G ızgarasında H05 × bütçe etkileşimini ölçmeli (sınıf profili H03-2× ile örtüşüyor → 2T'de kazanç küçülebilir; H_P4/H_P5 için kritik).
6. Mühürde σ̂_d kuralı birleşim adayı hücresiyle (300–314) yeniden işletilmeli; H_P5 için 66–69 seed seçeneği (≈+3.5 GPU-sa) kullanıcıya sorulmalı.

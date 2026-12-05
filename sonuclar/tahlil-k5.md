# K5 final tahlili — kilitli test (BİR KEZ), 2026-10-27

**Kaynak:** `scripts/k5_tahlil.py` (sha256 a00ab3c9…, HİÇBİR test/hedef doğruluğu görülmeden yazıldı ve `orkestrasyon_durumu.md`'ye
kaydedildi) → `sonuclar/k5/aile.json` (825a1ee3…), `aile_girdi.json` (8ae4038b…), `ikincil.json` (47ce36a0…), stdout `runs/k5_tahlil.stdout.log`.
Karar kuralı ON-KAYIT §5: iki yönlü eşleştirilmiş t, tek Holm ailesi H_P1–H_P9 (α = 0.05), δ = 0.3 pp (H_P5: δ_rel = 0.003/0.3052 = 0.00983),
"Doğrulandı" ⇔ p_Holm < 0.05 ∧ ortalama ≥ δ ∧ bootstrap %95 GA alt > 0. Duyarlılık: Wilcoxon + bootstrap GA (10 000, seed 20261013).
Bütün çiftlerde eşleşmeyen seed yok. Ön koşul (RUNBOOK 4.9): `denetle --dogruluk` bütün K5 kuyruklarında 0 sorunlu / 0 eksik; son-aşama
beklenti kapıları GEÇTİ (tek uyarı min_kosum sayım artefaktı).

## 1. Birincil aile (doğrulayıcı)

| Id | Karşılaştırma | n | Ortalama fark | %95 GA (bootstrap) | p_t | p_Holm | p_Wilcoxon | d_z | Karar |
|---|---|---|---|---|---|---|---|---|---|
| H_P1 | R − B2 @T_94, CIFAR-100 | 40 | **+0.140 pp** | [+0.047, +0.231] | 5.8e-3 | 0.0116 | 6.7e-3 | 0.46 | **ANLAMLI, MARJ ALTI** |
| H_P2 | R − B0 @T_94, CIFAR-100 | 40 | **+2.631 pp** | [+2.532, +2.729] | 7.4e-38 | 4.4e-37 | 3.6e-8 | 8.33 | **DOĞRULANDI** |
| H_P3 | R − B1 (ResNet-18) @T_94, CIFAR-100 | 40 | **+26.62 pp** | [+25.98, +27.27] | 9.9e-45 | 7.0e-44 | 1.8e-12 | 12.6 | **DOĞRULANDI** |
| H_P4 | A(R, B2) log-T yamuk, G = {½, 1, 2}·T_94 | 40 | **+0.382 pp** | [+0.316, +0.445] | 7.7e-14 | 3.8e-13 | 6.0e-11 | 1.78 | **DOĞRULANDI** |
| H_P5 | Λ_rel(½T) − Λ_rel(2T) (göreli hata) | 69 | **+0.0739** (7.39 % puan) | [+0.0706, +0.0770] | 1.5e-52 | 1.4e-51 | 5.2e-13 | 5.46 | **DOĞRULANDI** |
| H_P6 | R − B0, Tiny-ImageNet32 | 40 | **+6.331 pp** | [+6.205, +6.451] | 1.3e-48 | 1.0e-47 | 3.6e-8 | 15.8 | **DOĞRULANDI** |
| H_P7 | R − B0, ImageNet32-100 | 40 | **+0.838 pp** | [+0.676, +0.997] | 1.8e-12 | 7.2e-12 | 1.1e-7 | 1.60 | **DOĞRULANDI** |
| H_P8 | R − B2-aktarım, Tiny-ImageNet32 | 40 | **+0.436 pp** | [+0.340, +0.530] | 6.0e-11 | 1.8e-10 | 1.1e-7 | 1.41 | **DOĞRULANDI** |
| H_P9 | R − B2-aktarım, ImageNet32-100 | 40 | **−0.096 pp** | [−0.223, +0.034] | 0.158 | 0.158 | 0.255 | −0.23 | **DESTEKLENMEDİ** |

**7 / 9 doğrulandı; H_P1 anlamlı ama δ altında; H_P9 desteklenmedi** (fark sıfırla uyumlu; GA alt −0.22 pp, üst +0.03 pp).

## 2. Önceden kayıtlı yorum (ON-KAYIT §11 — çerçeve sonuçtan sonra değiştirilmez)

- **H_P1:** §5 ayrı yazım kuralı: "istatistiksel olarak anlamlı, pratik marjın altında". T_94'te R, B2'yi +0.14 pp geçer (p_Holm 0.012)
  ama 0.3 pp marjına ulaşmaz → **"R, T_94'te B2'yi geçti" İDDİA EDİLMEZ**; doğru ifade: "T_94'te R ve eşit bütçeyle ayarlanmış B2 pratikte
  denk (fark 0.14 pp, GA [0.05, 0.23])". §11 satır 2'nin ruhu (kural kör aramayı T_94'te pratik marjla geçemiyor) geçerli; ama R ≤ B2 değil.
- **H_P4 doğrulandı:** R'nin süre–doğruluk eğrisi G üzerinde B2'ninkinin üstünde (A = +0.38 pp ≥ δ). Kaynağı kısa bütçe: ikincil
  R − B2 @½T_94 +1.32 pp, @T_94 +0.14, @2T_94 −0.08 (GA [−0.16, +0.02]; denk). **Doğru çerçeve:** avantaj kısa bütçede yoğunlaşır,
  bütçe büyüdükçe kapanır; 2T_94'te R ve B2 denk.
- **H_P8 doğrulandı, H_P9 desteklenmedi, H_P1 marj altı** → §11 satır 5 ("H_P8/H_P9 desteklenir, H_P1 desteklenmez") yalnız Tiny ekseninde:
  **"Kural CIFAR-100'de (T_94) B2'ye pratikte denk; hedefe aktarımda Tiny-ImageNet32'de B2-aktarımdan iyi (+0.44 pp), ImageNet32-100'de
  denk."** Genel "hedefte B2-aktarımı geçer" iddiası YOK; sınırlı, eksen adıyla.
- **H_P6 ve H_P7 doğrulandı:** kural iki hedefte de naif portu (B0) geçer — Tiny'de büyük (+6.33 pp), IN32'de küçük ama marj üstü (+0.84 pp).
  Kural R = B'nin bütün sürücüleri **K** (n_c terimi yok); Tiny (K = 200) ve IN32-100 (K = 100) farkı K'nin kaynak-uzaklığıyla tutarlı
  (betimsel; mühürdeki öngörüyle yorum §6).
- **H_P5 doğrulandı (birincil göreli ölçek):** B2'nin B0'a göre giderdiği göreli hata payı ½T_94'te 2T_94'tekinden 7.4 % puan büyük
  (½T: (38.39 − 33.22)/38.39 ≈ 13.5 %; 2T: (26.86 − 25.23)/26.86 ≈ 6.1 %; kol ortalamalarından, betimsel). İkincil pp hâli de aynı yönde
  (+3.54 pp). **"Aktarım kaybı bütçeyle azalır" iddiası hem göreli hem mutlak ölçekte desteklenir** (§11'in "yalnız mutlak" uyarı satırı
  tetiklenmez).
- **H_P3:** B1 (ResNet-18 @T_94 = 52 s) 46.25 ± 2.12 % — kısa bütçede standart mimari çok geride; seed varyansı airbench kollarının ~8 katı.
  Bağlam karşılaştırması; ana katkı B2'ye karşı.

## 3. İkincil / keşif (Holm dışı; karar yok — `ikincil.json`)

| Karşılaştırma | n | Ortalama fark | %95 GA |
|---|---|---|---|
| R − B2 @½T_94 (CIFAR-100) | 40 | +1.324 pp | [+1.217, +1.432] |
| R − B2 @2T_94 (CIFAR-100) | 40 | −0.076 pp | [−0.163, +0.017] |
| R − B0 @½T_94 / @2T_94 | 40 | +6.473 / +1.579 pp | [+6.34, +6.60] / [+1.48, +1.69] |
| H_P5 pp hâli Λ(½T) − Λ(2T) | 69 | +3.535 pp | [+3.42, +3.64] |
| R − B2-hedef (Tiny; B2-hedef azaltılmış ≤ 8 GPU-sa, §10-26d) | 40 | +0.198 pp | [+0.080, +0.311] |
| B2-hedef − B2-aktarım (Tiny) | 40 | +0.238 pp | [+0.144, +0.331] |
| Ablasyon R − R∖batch @T_94 | 10 | +1.267 pp | [+1.11, +1.43] |
| Ablasyon R − R∖head-lr @T_94 | 10 | +1.368 pp | [+1.19, +1.58] |
| Ablasyon R − R∖lr @T_94 | 10 | −0.047 pp | [−0.18, +0.08] |

- **Tiny'de R, hedefte doğrudan ayarlanmış B2'yi de geçiyor** (+0.20 pp; keşif). Uyarı: B2-hedef ön-kayıtlı "azaltılmış" bütçeyle (8 GPU-sa
  tavanı, 62/224 deneme) arandı — tam bütçeli hedef araması değil; makalede bu sınırla yazılır.
- **Ablasyon:** batch ve head-lr bileşenleri her biri ≈ 1.3 pp taşıyor; global-lr bileşeninin T_94'te katkısı sıfırla uyumlu (−0.05 pp).
  Makalede "lr sürücüsü bu bütçede etkisiz" olarak raporlanır (n = 10, keşif).

## 4. Kollar (test_acc, TTA dahil; ort ± std)

| Kol | ½T_94 (26.21 s) | T_94 (52.42 s) | 2T_94 (104.84 s) |
|---|---|---|---|
| B0 (naif port) | 61.61 ± 0.36 (n 69) | 70.24 ± 0.25 | 73.14 ± 0.25 (n 69) |
| B2 (eşit-bütçe TPE) | 66.78 ± 0.24 (n 69) | 72.73 ± 0.24 | 74.77 ± 0.21 (n 69) |
| **R (kural)** | **68.12 ± 0.29** | **72.87 ± 0.23** | 74.71 ± 0.24 |
| B1 (ResNet-18) | — | 46.25 ± 2.12 | — |

| Hedef (T_94^hedef) | B0 | B2-aktarım | B2-hedef | **R** |
|---|---|---|---|---|
| Tiny-ImageNet32 (107.06 s) | 44.37 ± 0.34 | 50.26 ± 0.23 | 50.50 ± 0.24 | **50.70 ± 0.27** |
| ImageNet32-100 (144.17 s) | 60.74 ± 0.38 | **61.67 ± 0.38** | — | 61.57 ± 0.31 |

Betimsel T_95/T_96 (B0 ab95 / ab96 reçeteleri, n = 5): 75.46 ± 0.28 (eğitim süresi medyanı 176.8 s) / 78.71 ± 0.13 (642.2 s).
Eğitim süresi medyanları her hücrede ±%5 bandı içinde (en büyük sapma B0 @T_94: oran 1.019; eşit-süre protokolü korunmuş). [Düzeltme 2026-10-27 13:40: ilk sürüm yanlışlıkla "±%1" diyordu; Faz 1 manifesti yakaladı.]

## 5. Dürüstlük notları

- Test kümesi bu tahlilde **bir kez** açıldı; hiçbir seed atılmadı (nan_kes kapalı, §10-25b), Holm ailesi ve δ değişmedi.
- Çıkarım eğitim rastlantısallığı üzerinedir, sabit test kümesine koşulludur.
- H_P1'in marj altı oluşu ve H_P9'un desteklenmemesi makalede ana metinde, özetle tutarlı biçimde yazılır.

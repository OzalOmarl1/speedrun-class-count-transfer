# Beklenti ihlali kayıtları (konu 2.6)

## 2026-10-19 12:36 — k4-tur1 aşama 3 (ön-uçuş): H05_hl10 "görülmemiş kadar iyi" tavanı
**Bulgu:** H05_hl10 (yalnız son katman lr ×10) val 0.7210 / 0.7176 (s900/901) vs B0_ab94 0.6920 / 0.6960 → Δ̄ +2.53 pp > kart tavanı +2.0 pp
(kaynak: manipülasyon kütüphanesi A1 tipik üst sınır 1.0 pp × 2; CIFAR-100 head-lr için literatür değeri YOK). Kuyruk KUYRUK-DURDU (rc=3).
Diğer bütün kurallar OK (H09 yön +0.78 pp, süreler 52.7–53.3 s, çıpa, 0.793/0.816).

**Hata hipotezleri ve denetim (şef, aynı gün):**
| Hipotez | Denetim | Sonuç |
|---|---|---|
| Veri/split farkı (sızıntı) | metrics n_egitim=45000, n_deger=5000 her iki kolda; argv aynı (--veri cifar100 --bolum val --norm kaynak) | YOK |
| Bütçe farkı (daha çok hesap) | adim 426, epoch 9.694, egitim_sure_sn 53.0–53.3 her iki kolda | YOK |
| Varyant dosyası başka şey de değiştiriyor | `varyantlar/H05_headlr/airbench94_headlr.py` sha ceb3ce53 = metrics varyant_sha256; diff yalnız 'VARYANT(H05)' etiketli satırlar: head ağırlığı ayrı param grubu lr·m, wd/(m·lr) (adım başı ayrık bozunum ebeveynle aynı); CPU'da m=1 ebeveynle bit-aynı (test_port F9) | YOK; GPU m=1 kontrolü ek olarak koşulacak (k4-h05-kontrol) |
| Metrik hesabı | aynı köprü (rakip_kos), aynı TTA; TTA'sız doğruluk da +2.4 pp (0.6964/0.6992 vs 0.6726/0.6742) | tutarlı |
| Mekanizma uyumu | K3.5: tabanda az-güven (ECE 0.27) ve küçük logit ölçeği; H05 NLL 1.31 vs 1.49, ECE 0.23 vs 0.27 → beklenen yönde | tutarlı |

**Karar (şef):** Hata/sızıntı bulunamadı; tavan kaynaksız bir sezgisel üst sınırdı ve işlevi (durdur + denetle) yerine getirildi.
`k4-tur1-v2`: aynı 153 satır, aynı kurallar; YALNIZ H05 tavan kuralları durdurucu olmaktan çıkarıldı (`_incele_notlari`'nda saklı,
raporda İNCELE olarak anılır). Önce `k4-h05-kontrol` (m=1, s900; |acc − 0.6920| ≤ 0.006 şartı) koşulur. Etki büyüklüğü n=2'dir; karar
kartın 5-seed tarama + 15-seed doğrulama kuralıyla ve K5 test kilidiyle verilir. 0.793 İNCELE ve 0.816 tavanı yerinde.
Makalede: "ön-uçuşta görülmemiş-kazanç kapısı tetiklendi; denetim ve m=1 kontrolü; sonra tam koşum" olarak raporlanır.

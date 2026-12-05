# HAZIRLIK — kuyruk `mek-head` (post-hoc head mekanizma ölçümü; makale için sonradan eklendi — deney-gelistirici, 2026-10-27)

**Durum:** kuyruk YAZILDI, BAŞLATILMADI (uzun koşum kuralı: şef başlatır). Öngörüler ve yanlışlama ölçütleri ölçümden önce yazıldı:
`sonuclar/mekanizma/ONCEDEN.md` (13:30; değişiklik kaydı içinde).

## Dosyalar
| dosya | ne | sha256 |
|---|---|---|
| `scripts/mek_head_olcum.py` | ölçüm betiği (`kos` / `topla` / `kuyruk-yaz`); mevcut hiçbir dosyayı değiştirmez | `f3027c8c…ad45b9` |
| `kuyruk/mek-head.jsonl` | 21 satır: aşama 2 = seed 100 × 7 kol; aşama 3 = seed 101–102 × 7 kol | `321499ee…6db1c` |
| `kuyruk/mek-head.beklenti.json` | ön-kayıtlı kapı (mekanik + bilinen doğruluk yönü; P1–P3 kapıya GİRMEZ) | `4921ae25…51be1` |
| `sonuclar/mekanizma/ONCEDEN.md` | hipotez, tasarım, P1–P3 + yanlışlama ölçütleri, yorum kuralı | — |

## Kollar (7) × seed {100, 101, 102}
| varyant | veri (K) | m | rejim | adım |
|---|---|---|---|---|
| MEK_B0_c10 | cifar10 (10) | 1 | reçete 9.9 ep | 426 |
| MEK_B0_c100 / MEK_RC_c100 | cifar100 (100) | 1 / 10 | reçete 9.9 ep | 426 |
| MEK_B0_tiny / MEK_RC_tiny | tinyimagenet32 (200) | 1 / 20 | reçete 9.9 ep (**birincil**) | 862 |
| MEK_B0_tinyES / MEK_RC_tinyES | tinyimagenet32 (200) | 1 / 20 | aynı adım (ikincil; 4.8908 ep) | 426 |

RC = R'nin yalnız head bileşeni, m = `r_hyp_uret.psi(K,'C')['m']` (lr 11.5, B 1024, gerisi kaynak). CIFAR-10'da RC ≡ B0 (m=1) → koşulmaz.
Bütün kollar mühürlü `varyantlar/H05_headlr/airbench94_headlr.py` (sha ceb3ce53…) + köprü `rakip_kos.py` (K4 protokolü, `--bolum val`). Test okunmaz.

## Başlatma (ŞEF; Git Bash, aynı yanıtta iki kanal)
```bash
source /e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f/env/env.sh
# ÖN KOŞUL: GPU boşta olmalı (aşağıdaki "Donanım teşhisi")
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv ; nvidia-smi --query-compute-apps=pid,process_name --format=csv
# Kanal 1 (Bash run_in_background=true):
"$PY" $SK/kuyruk.py --kok $WS kos mek-head --kademeli
# Kanal 2 (Monitor, timeout ≈ 70 dk):
"$PY" $SK/kuyruk.py --kok $WS izle mek-head --aralik 5 --asili-sn 600
# Bitince (GPU'suz, saniyeler):
"$PY" $SK/beklenti_kontrol.py --kok $WS --kuyruk mek-head --asama 3      # son aşamanın kapısını kuyruk koşmaz
CUDA_VISIBLE_DEVICES="" "$PY" $WS/scripts/mek_head_olcum.py topla       # → sonuclar/mekanizma/*.csv
```

## Beklenen süre
- Normal GPU (K4 ölçümleri: CIFAR-100 B0 koşumu 96 s duvar, Tiny 9.9 ep 147 s): CIFAR koşumu ≈ 100–110 s, Tiny 9.9 ep ≈ 160 s, Tiny 426 adım
  ≈ 100 s (+ kanca ve son değerlendirme payı) → seed başına ≈ 14 dk; **toplam ≈ 42 dk GPU** (aşama 2 ≈ 14 dk, aşama 3 ≈ 28 dk).
  Kanca ek süresi dış yük altında ayrıştırılamadı (aşağıda); aşama 2'de `egitim_sure_sn` K4 değeriyle (B0_ab94 s100: 53.07 s) kıyaslanmalı
  (teşhis amaçlı; kapı kuralı DEĞİL).
- **Donanım teşhisi (2026-10-27 13:30–13:36):** duman sırasında ve sonrasında GPU kullanımı %94–98, 83 W, 1466 MiB — bizim hiçbir sürecimiz
  yokken. `nvidia-smi` hesap (Type C) süreci göstermiyor; C+G listesinde `FindTheNeedle.exe` (oyun) var. Duman ısınma epoch'u 44.8 s
  (kancalar KAPALI; normalde ≈5 s) → **dış grafik yükü ≈7× yavaşlatıyor**. Bu yük sürerse kuyruk ≈ 5 saat sürer ve süre geçerliliği anlamsız olur
  (bu bir süre deneyi değil, doğruluk etkilenmez; ama GPU-dakika hedefi aşılır). **Öneri: kuyruk, GPU boşta (kullanım < %10) iken başlatılsın.**

## Duman (yapıldı, foreground, kosum.py ile)
- `runs/20261027-133021_MEK_duman_c10_s100` (cifar10, B0, 2 epoch = 86 adım, seed 100; kuyruk dışı): rc 0, val_acc 0.8394 (2 ep).
  CUDA doğrulandı (`torch.cuda.is_available()` True, RTX 4050 Laptop; betik cihazı günlüğe yazıyor, CUDA yoksa rc=4 — CPU düşüşü yok).
- Kanca head'i yakalıyor: pozitif+negatif ayrışım autograd head gradyanını göreli **1.2e-3** (maks) hatayla yeniden kurdu; head grubu lr/gövde lr = m
  (hata 0); adım kanca = köprü = beklenen (86); ölçüm sayısı 19 (= 1 + 17 + son); ölçek tutarlılığı (out = s·z) 2e-4.
- Bulunan kusur (düzeltildi, ONCEDEN değişiklik kaydı): sıfır-başlatılmış bias oranı (0/0) `mek_olcum_sonlu`'yu 0 yapıyordu.
- Duman değerleri makul: head w satır normu başlangıçta 0.60 (nn.Linear varsayılanı ≈ 0.577 ✓), sınıf başına batch örneği 102.4 (= 1024/10 ✓).

## Öngörüler (özet; tam metin ONCEDEN.md §3) ve yanlışlama
- **P1** B0'da head rel_dw ve sınıf-başı gradyan normu K = 10 → 100 → 200 azalır; c100/c10 ≤ 0.8; head oranı / gövde oranı ≤ 0.6.
  Yanlışlanır: sıralama bozulursa, oran > 0.8, ya da gövde de benzer azalırsa (> 0.6 → "head-özgü" iddiası yazılmaz).
- **P2** m = K/10, head rel_dw'nin B0_c10'a log-açığının ≥ %50'sini kapatır (K = 100, 200). Yanlışlanır: f < 0.5 (aşırı atış dahil).
- **P3** B0 val ort. p(doğru) ve marj/LS-optimum K ile düşer; RC − B0 > 0 (seed-eşli); RC hâlâ B0_c10'un altında ("kısmi").
  Yanlışlanır: RC − B0 ≤ 0. (B0 düşüşü zorlukla karışık → zayıf kanıt; mekanizmaya özgü kanıt P1c, P2, P3c.)
- Mekanik değerlendirme: `topla` → `sonuclar/mekanizma/ongoru.csv` (DESTEK / YANLIŞLANDI / VERİ_YOK / BETİMSEL). n = 3 → betimsel; test yok.

## Çıktı şemaları (`topla`; hepsi uzun format, `run_id, varyant, veri, K, kol, m, rejim, seed` önekli)
- `olcum_adim.csv`: `adim, adim_toplam, t_oran, varlik ∈ {head, blok1–3, govde, bn_bias, beyaz_bias, batch, opt}, olcut, deger`
  (g_norm, w_norm, dw_norm, rel_dw, rel_g, pencere_rel_dw; head: sinif_g_{ort,p10,med,p90}, sinif_rel_dw_*, sinif_gpos/gneg_ort,
  sinif_pos_pay_ort, kanca_rec_hata; batch: dogru_logit_ort, marj_ort, p_dogru_ort, acc, logit_norm_ort; opt: lr_govde, lr_head, lr_bn)
- `olcum_son.csv`: `kume ∈ {val_notta, val_tta, egitim_alt_notta, agirlik}, varlik, olcut, deger` (acc, p_dogru_ort/med, marj_ort/med,
  marj_ls_orani, nll, logit_norm_ort; ağırlık: w_norm_bas/son, toplam_rel_hareket)
- `olcum_sinif.csv`: `sinif, olcut, deger` (val_acc_notta, val_p_dogru, val_marj, egitim_alt_p_dogru, w_norm_bas/son, toplam_rel_hareket,
  kosum_ort_rel_dw, kosum_ort_g)
- `olcum_egri.csv` (figür verisi): t/T 20 kutu × kol × (varlik, olcut) seed ortalaması
- `ozet.csv`: `varyant, veri, K, kol, m, rejim, olcut, n, ort, sd, min, maks, seedler` (koşum-düzeyi `mek_*` + val_acc/nll/ece)
- `ongoru.csv`: `id, rejim, aciklama, deger, esik, durum`

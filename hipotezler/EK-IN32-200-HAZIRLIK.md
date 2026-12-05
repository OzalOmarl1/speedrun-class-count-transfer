# EK hazırlık raporu — ImageNet32 K ∈ {50, 100, 200} @ n_c 500 (ŞEF KARARI (C)); deney-yürütücü, 2026-10-27; yalnız CPU

Ön-kayıt taslağı: `hipotezler/EK-ONKAYIT-IN32-200.md` (MÜHÜRSÜZ; şef mühürler). Hiçbir test/val doğruluğu okunmadı/yazdırılmadı;
mühürlü hiçbir dosya, mevcut `runs/` ve önceden var olan `kuyruk/` dosyaları değişmedi (test Z). GPU'ya dokunulmadı (şefin mek-head
kuyruğu koşuyordu).

## 1. Yapılanlar

| Kalem | Dosya |
|---|---|
| Veri (CPU, BelowNormal; sınıf başına 550 seed'li çekme, 50 val) | `scripts/ek_veri_hazirla_imagenet32_ek.py` → `data/hazir/imagenet32_{50,100_n500,200}/`, `data/splits/<v>_val.json`; log `data/loglar/ek_veri_hazirla_in32_ek.log` |
| Sızıntı (IN32-100 ile aynı betik) | `scripts/veri_sizinti.py --veri <v>` → `data/hazir/<v>/{sizinti,dhash_dup_idx}.json` |
| Manifest (elle sayı yok) | `scripts/ek_veri_manifest_in32.py` → `data/EK-data_manifest-in32.md` |
| Kayıt sarmalayıcısı | `scripts/ek_veri_kayit.py` (3 veri; yalnız YENİ anahtar; `uygun_mu` + `t_sabit` dar yamaları; EK mühür denetimi; n_c = 500 tasarım denetimi) |
| Giriş noktaları | `scripts/ek_rakip_kos.py`, `ek_r_hyp_uret.py`, `ek_kalibrasyon.py`, `ek_k5_kuyruk_uret.py` |
| EK mühür aracı (şef) | `scripts/ek_muhur.py liste / muhurle / dogrula` |
| Tahlil (koşumdan ÖNCE; mühüre girer) | `scripts/ek_tahlil_in32.py` — Holm-6 + betimsel (GA ⊂ ±δ, K eğimi, n_c etkisi, Tiny-dışı) |
| Kalibrasyon kuyrukları (başlatılmadı) | `kuyruk/ek-in32-50-kal.jsonl` `96677a07…` (+ beklenti `c990b629…`), `kuyruk/ek-in32-100n500-kal.jsonl` `146005c2…` (+ `597ea531…`), `kuyruk/ek-in32-200-kal.jsonl` `995f3aaa…` (+ `eea8c602…`) |
| CPU testleri | `scripts/testler/test_ek_in32.py`; log `scripts/testler/loglar/test_ek_in32_20261027.log` |

| veri | K | n_c | N eğitim | val | test | test∩train bayt-özdeş | dHash ≤4 | Tiny∩ |
|---|---|---|---|---|---|---|---|---|
| imagenet32_50 | 50 | 500 | 25 000 | 2 500 | 2 500 | 0 | %1.8 | 11 |
| imagenet32_100_n500 | 100 | 500 | 50 000 | 5 000 | 5 000 (= ana IN32-100 test.pt, bayt-özdeş) | 3 | %2.2 | 14 |
| imagenet32_200 | 200 | 500 | 100 000 | 10 000 | 10 000 | 11 | %2.7 | 45 |

## 2. Komutlar (Git Bash, `source $WS/env/env.sh`; GPU'yu yalnız ŞEF başlatır, GPU boşken, tek kuyruk)

```bash
cd $WS
# 0) MÜHÜR (ilk GPU koşumundan ÖNCE)
"$PY" scripts/ek_muhur.py liste && "$PY" scripts/ek_muhur.py muhurle && "$PY" scripts/ek_muhur.py dogrula
# 1) KALİBRASYON (küçükten büyüğe) → uydur
for v in in32-50 in32-100n500 in32-200; do "$PY" $SK/kuyruk.py --kok $WS kos ek-$v-kal --kademeli; done   # her biri ayrı bg + izle
for v in in32_50 in32_100n500 in32_200; do "$PY" scripts/ek_kalibrasyon.py uydur --veri $v; done          # rc=0 + OLCULMUS; rc=1 RED → DUR
mkdir -p sonuclar/r_hyp/ek
for v in in32_50 in32_100n500 in32_200; do "$PY" scripts/ek_r_hyp_uret.py uret --veri $v --aday B --cikti sonuclar/r_hyp/ek/R_${v}_params.json >/dev/null; done
sha256sum sonuclar/kalibrasyon/ek_*_kalibrasyon.json sonuclar/r_hyp/ek/*.json        # → orkestrasyon_durumu.md
# 2) B0 2000–2004 (T_94^h)
for v in in32_50 in32_100n500 in32_200; do "$PY" scripts/ek_k5_kuyruk_uret.py hedef-b0 --veri $v; done
#    kos ek-in32-50-b0 / ek-in32-100n500-b0 / ek-in32-200-b0 (--kademeli); sonra denetle --kuyruk <ad>; t-hedef --veri <v>
#    beklenen T: 29.5 / 58.9 / 118.8 s
# 3) Ana kuyruklar (115 satır/veri)
for v in in32_50 in32_100n500 in32_200; do "$PY" scripts/ek_k5_kuyruk_uret.py hedef --veri $v; done
#    kos ek-in32-50 / ek-in32-100n500 / ek-in32-200 (--kademeli); her biri denetle; HEPSİ bitince denetle --dogruluk (6 kuyruk)
"$PY" scripts/ek_tahlil_in32.py      # BİR KEZ → sonuclar/ek_in32/
```

## 3. Test sonuçları
`test_ek_in32.py` (CPU): A kayıt · B uygunluk/t_sabit yamaları (mühürlü 36 hücre ve t_sabit EZİLMEZ) · C 3 kal kuyruğu (yazılan dosyalarla
birebir) · D ek_rakip_kos (mühürsüz/bozuk mühür/ana veri → rc=2; küçük gerçek alt kümede CPU val koşumu uçtan uca, doğruluk yok) ·
E R (IN32-50 m 5 / lr 18.67; IN32-100@500 m 10 / lr 23 / 1×512, 97 adım/ep; IN32-200 Ψ = Tiny Ψ) · F K5 kuru üretim (3 veri × 5 + 115
satır; test/split/konsol-maske; test_acc'siz beklenti; kuru yazım ve mühürsüz gerçek üretim reddi) · G tahlil (sentetik; Holm-6; eksik
seed → DUR) · H ek_muhur · Z mühürlü dosyalar + kuyruk/ + runs/.

## 4. GPU-sa tahmini
kalibrasyon ≈ 0.35 · IN32-50 ≈ 2.0 · IN32-100@500 ≈ 3.2 · IN32-200 ≈ 5.3 · tekrar payı ≈ 0.3 → **≈ 11.2 GPU-sa**.

## 5. Açık riskler
1. IN32-50'nin t_sabit(2500)'ü yeni mekanik ölçüm (t_adim mühürlüden sabit); süre modeli %5'i aşarsa kalibrasyon RED → DUR + şef.
2. IN32-50 çok kısa bütçe (T ≈ 29.5 s, 238 adım): R 1×512'de E ≈ (29.5 − t_sabit)/(0.0557·48) ≈ 10.8 ep; B2-akt whiten_bias_epochs 4
   ile uyumlu. Ana min_adim kuralı final satırlarda uygulanmaz (nan_kes kapalı).
3. IN32-100@500 testi ana K5'te açılmış görüntüler (beyan §0); R hücresi ana IN32-100'den farklı (1×512 vs 0.75×512) çıkabilir (beyan §2).
4. Kalibrasyon kuyruklarında aynı (varyant, seed) iki kez (tekrar 1/2) — KAL2 deseni.
5. `ON-KAYIT-TASLAK.md` ana MUHUR.txt'den farklı (§10-26 sapmaları; beklenen) → `ek_muhur` ana-mühür denetiminde muaf; EK mühüre güncel sha'sıyla.
6. `ek_rakip_kos` her koşumda EK mühürlü dosyaları (≈ 0.75 GB) hash'ler: zamanlanan bölge dışında, duvar ≈ +2–4 s/satır.
7. Tam IN32-200 6 GB'ta uygulanamaz (≈ 1.6–1.8·kart) — n_c = 500 bu yüzden; ön-kayıt §0/§1.2 beyanı.

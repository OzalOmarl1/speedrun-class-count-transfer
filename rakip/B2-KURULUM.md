# B2 KURULUMU — eşit HPO bütçeli airbench (Optuna TPE) + ortak bütçe doldurucu + analiz araçları

*rakip-kurucu (B2), hafif mod, GPU'suz, 2026-10-13. HİÇBİR GPU koşumu yapılmadı, kuyruk yazılmadı. Kaynak: `hipotezler/ON-KAYIT-TASLAK.md`
§2.3, §3.1, §4, §5; `orkestrasyon_durumu.md` Kararlar (21:50: KARAR 1 Pareto {½,1,2}·T_94, KARAR 2 tek Holm ailesi, KARAR 3 B2-hedef
yalnız Tiny, min(N_dev, 8 GPU-sa), ikincil).*

*Güncelleme 2026-10-14 (rakip-kurucu, hafif mod, GPU'suz): şefin §6-2/§6-3/§6-6 kararları (ON-KAYIT-TASLAK §2.3 "KARAR (şef, 2026-10-14 …)",
"Seed düzeni", "N_dev sayım kuralı") koda geçirildi: `pareto_pay` tabanı + aktarım, `ara --ek-baslangic`, `scripts/n_dev_say.py`.
Yedekler `*.mühür_karar_oncesi.bak`. Kuyruk yazılmadı, koşum başlatılmadı.*

*Güncelleme 2 (2026-10-14, şef kararları 1–5): tasarım kararları ONAYLANDI; `k3-b0-tekrar` = K3 B0 (dışlanır); `^B1_` varsayılan dışlamada;
`sure_gecerli=0` koşumlar N_dev/gpu_sa'ya sayılır ama G atamasından dışlanır; yeni `scripts/b2_aktarim.py`; `--ek-baslangic` veri alanı zorlanır.
Yedekler `*.sef_karar2_oncesi.bak`. Kuyruk yazılmadı, koşum başlatılmadı.*

## 1. Dosyalar
| Dosya | İş |
|---|---|
| `scripts/butce_doldurucu.py` | Φ_T ORTAK doldurucu: `doldur(T, t_sabit, t_birim)` çekirdeği; `epoch_doldur` (airbench `train_epochs`), `adim_doldur` (B1: ⌊(T−t_eval)/t̂⌋); kalibrasyon tablosu şeması + `kalibrasyon_uydur` (koşumlardan en küçük kareler); `gecerlilik` (±%5, medyan). B1, B2, R, kartlar AYNI modülü kullanır. |
| `scripts/sablonlar/butce_kalibrasyon.SAHTE.json` | Şema örneği, **durum=SAHTE** (uydurma yer tutucu; gerçek kip reddeder). |
| `scripts/b2_tpe.py` | B2 sürücüsü (ara [`--ek-baslangic`] / durum / butce / pareto-pay [`--taban`, varsayılan 70]). |
| `scripts/n_dev_say.py` | N_dev mekanik sayacı (ON-KAYIT §2.3 kuralı; yalnız stdlib, torch YOK): n_dev, geliştirme GPU-saati, varyant dökümü, dışlananlar nedenleriyle, `g_atama` (G'den dışlanan süre-geçersizler), `dev_sureler.json` (pareto-pay girdisi), `--G` dökümü. |
| `scripts/b2_aktarim.py` | Donmuş B2 konfig → hedef T (ve hedef veri) için Φ_T doldurucuyla epoch + `rakip_kos.py` komut satırları; kuyruk.py biçiminde `.jsonl` + `hyp/<özet>.json` + `.ozet.json` **ÜRETİR, BAŞLATMAZ**, `WS/kuyruk/` altına yazmaz (rc=2). Pareto `aktarim` G'leri ve B2-aktarım (Tiny/IN32) için. Varyant `B2_akt_<veri>_T<T>_<özet>` (N_dev'e sayılmaz). |
| `scripts/istatistik.py` | Eşleştirilmiş fark, t (KARAR), Wilcoxon + bootstrap GA (duyarlılık), Holm (tek aile), etki büyüklüğü, karar kuralı, güç→seed sayısı. scipy yok. |
| `scripts/pareto.py` | Pareto cephesi, sabit-bütçe kesitleri, H_P4 log-T yamuk alanı; eksenler egitim_sure_sn / epoch / ornek_gecis / flop_tahmini; CSV+JSON (pgfplots). |
| `scripts/testler/test_b2_istat.py` | 46 CPU testi (sahte amaç; 2026-10-14: +4 taban, +7 ek-başlangıç, +3 aktarım; veri zorlaması alt-testlerde); kendi koşucusu → `scripts/testler/SONUC_B2.md`. |
| `scripts/testler/test_n_dev.py` | 15 CPU testi (geçici sahte runs ağacı; torch yok) → `SONUC_B2.md` sonuna "n_dev_say testleri" bölümü. |

Kurulum: `uv pip install --python "$PY" optuna==4.9.0` (+ alembic, sqlalchemy 2.1.4, … — `env/KURULUM.md` "Ek kurulum — Optuna"; `env/requirements.lock` güncel).

## 2. Ön-kayıt eşlemesi (birebir)
| Taslak §2.3 | Uygulama |
|---|---|
| `TPESampler(multivariate=True, seed=<sabit>, n_startup_trials=20)`, budama yok | Aynı; `NopPruner`, `trial.report` hiç çağrılmaz. `<sabit>` = `TPE_TOHUM = 20261013` (mühüre yazılır). Durdur-devam determinizmi için örnekleyici her deneme öncesi `seed = SeedSequence([20261013, k])` ile yeniden kurulur (k = karara bağlanmış deneme sayısı) — sabit tohumun deterministik türevi, aramanın kendisini değiştirmez. |
| Deneme 0 = B0 (`enqueue_trial`) | `B0` sözlüğü (lr 11.5, mom 0.85, wd 0.0153, bias_scaler 64, ls 0.2, wbe 3, batch 1024, translate 2, cutout 0, genişlik 1, sf 1/9, bn_mom 0.6, tta 2, head 1.0, norm kaynak). Epoch'u da doldurucu verir (T_94'te ≈ reçete 9.9). |
| Arama uzayı (15 boyut) | `UZAY` = taslak tablosu aynen (log/düzgün/kategorik, aynı uçlar). Genişlik çarpanı üç bloğa birden: 0.75→48/192/192, 1.5→96/384/384, 2→128/512/512. |
| Epoch serbest değil | `epoch_doldur(T, tablo, genişlik, batch, tta, N, n_deger)`. |
| konfig × 2 seed, blok 3000+ | `ARAMA_SEEDLERI = (3000, 3001)` — bütün denemelerde ORTAK (bizim taramanın 100–104 ortak seed düzeninin aynası; §6-3 şefçe onaylandı 2026-10-14). Değer = 2 seed ortalama `val_acc`. |
| En iyi 10 × 5 taze seed; 7-seed ortalaması en yüksek donar | `DOGRULAMA_SEEDLERI = 3100–3104`; 10 FARKLI konfig (konfig özeti) arama değerine göre; eşitlikte arama sırası. Çıktı `dondurulmus.json` (hyp_json + norm + varyant + epoch). |
| Deneme sayısı = (N_B2 − 50)/2 | `deneme_sayisi = ⌈(N_B2−50)/2⌉` (tek N_B2'de yukarı = cömertlik yönü); N_B2 < 70 reddedilir. |
| GPU-saati ≥ geliştirme (ikisinden büyüğü) | `--gpu-sa-hedef H`: sayı hedefine ulaştıktan sonra (arama duvar süresi + 50 × ort. değerlendirme duvarı) ≥ H olana dek deneme eklenir. |
| ±%5 süre denetimi | Her deneme: `sure_gecerli=1` seed'lerin MEDYAN `egitim_sure_sn` ∈ [0.95T, 1.05T]; değilse deneme FAIL("butce_disi"), dizinleri yeniden kullanılmaz, sürücü **rc=4** ile durur (yeniden kalibrasyon). Termal/başka-süreç nedeniyle `sure_gecerli=0` olan seed'ler denetime girmez (doğruluk geçerli, §8). |
| Pareto: N_B2'nin G'ye aynı oranda bölünmesi | `pareto_pay(N_B2, dev_süreleri, G, taban=70)` — her geliştirme koşumu log-ölçekte en yakın G noktasına (eşitlikte küçük bütçe); varsayılan yuvarlama `tavan` (toplam ≥ N_B2), `hamilton` seçeneği (toplam = N_B2). Her G noktası ayrı çalışma. **KARAR (a)** 0 < pay < 70 → 70 (`taban_ek` raporlanır; toplam N_dev'i aşabilir); **(b)** dev_sayim = 0 → pay 0, `aktarim` listesi (arama yok, T_94 donmuş konfig doldurucuyla taşınır); `yetersiz` taban sonrası (≥70'te boş). `--taban 0` = eski davranış. |
| KARAR (c): ½T/2T aramaları T_94'ten SONRA, donmuş T_94 konfig 2. başlangıç | `ara --ek-baslangic sonuclar/b2/c100_T94/dondurulmus.json`: deneme 0 = B0, deneme 1 = donmuş konfig (`params`; 15 UZAY anahtarı birebir, aralık/seçenek denetimi, aksi rc=2; gerçek kipte SAHTE dosya rc=2; dosyanın `veri` alanı `--veri`'ye EŞİT olmalı — alan yok/farklı → rc=2, sürdürmede de [şef 2026-10-14]). Epoch yeni T'de doldurucudan. Normal deneme sayılır (deneme sayısı/bütçe değişmez). Ayar DB'de (`ayarlar.ek_baslangic`); farklı değer/ek'siz sürdürme rc=2 (dosya yolu serbest). Donmuş konfig B0 ile ÖZDEŞSE yeniden eklenmez (`b0_ile_ozdes`; aynı noktayı ikinci kez ölçmek bilgi eklemez ve doğrulamayı 9×5'e düşürürdü). |
| Seçim yalnız val | Komut `--bolum val` sabit; `metrics.json`'da `test_*` görülürse sürücü durur; istatistik/pareto taramaları `test_*` metriğini rc=3 ile reddeder. |

## 3. Kullanım (K4 sonunda, mühürden ÖNCE; uzun koşumu ŞEF başlatır)
```bash
source /e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f/env/env.sh
# 0) N_dev sayımı (ON-KAYIT §2.3 kuralı; mühürde --bitis = mühür anı; torch yok, saniyeler)
"$PY" $WS/scripts/n_dev_say.py --kok $WS --baslangic <K3.5 başı ISO> --bitis <mühür ISO> --G <½T94> <T94> <2T94> \
   --cikti $WS/sonuclar/n_dev/n_dev.json            # → n_dev, gpu_sa, G dökümü (G başına n + GPU-sa), sonuclar/n_dev/dev_sureler.json
# 1) bütçe + Pareto payı (taban 70 varsayılan: 0<pay<70 → 70; dev_sayim=0 → "aktarim" = o G'de arama YOK)
"$PY" $WS/scripts/b2_tpe.py butce --n-b2 <N_dev>
"$PY" $WS/scripts/b2_tpe.py pareto-pay --n-b2 <N_dev> --dev-sureler $WS/sonuclar/n_dev/dev_sureler.json --G <½T94> <T94> <2T94>
# 2) KANAL 1 — şef, Bash(run_in_background=true); her G noktası ayrı çalışma, SIRAYLA (aynı GPU'da ikinci eğitim yok).
#    ÖNCE T_94 (KARAR c): ½T/2T aramaları T_94 araması BİTİP dondurulmus.json yazıldıktan SONRA başlar.
"$PY" $WS/scripts/b2_tpe.py ara --kip gercek --calisma c100_T94 --n-b2 <pay_T94> --T <T_94> \
   --kalibrasyon $WS/sonuclar/kalibrasyon/butce_kalibrasyon.json --gpu-sa-hedef <n_dev.json g_dokum: gpu_sa @T94>
#    sonra (pay > 0 olan) ½T_94 ve 2T_94 — deneme 0 = B0, deneme 1 = T_94 donmuş konfig:
"$PY" $WS/scripts/b2_tpe.py ara --kip gercek --calisma c100_T94x05 --n-b2 <pay_½T94> --T <½T_94> \
   --kalibrasyon $WS/sonuclar/kalibrasyon/butce_kalibrasyon.json --gpu-sa-hedef <gpu_sa @½T94> \
   --ek-baslangic $WS/sonuclar/b2/c100_T94/dondurulmus.json        # (2T_94: --calisma c100_T94x2; sürdürmede AYNI --ek-baslangic, aksi rc=2)
#    "aktarim" listesindeki G (pay 0): arama YOK; donmuş T_94 konfig bütçe doldurucuyla o G'ye taşınır (komutlar ÜRETİLİR, başlatılmaz):
"$PY" $WS/scripts/b2_aktarim.py --donmus $WS/sonuclar/b2/c100_T94/dondurulmus.json --T <G...> --veri cifar100 \
   --kalibrasyon $WS/sonuclar/kalibrasyon/butce_kalibrasyon.json --seedler <seedler> --cikti $WS/sonuclar/b2/aktarim/c100_G.jsonl
#    B2-aktarım (BİRİNCİL; hedefte SIFIR değerlendirme): aynı betik, --veri tinyimagenet32|imagenet32_100 --T <hedefin T'si>
#    (K sınıf: rakip_kos veri sözleşmesinden; Tiny n_deger=10000 kalibrasyon kaydı yoksa rc=4). Şef .jsonl'ı inceleyip kuyruğa kendisi alır.
# KANAL 2 — şef, Monitor (kuyruk.py değiştirilmeden çalışır; sürücü kuyruk dosyalarını taklit eder)
"$PY" $SK/kuyruk.py --kok $WS izle b2-c100_T94
# durum / sürdürme (aynı komut; ayarlar DB'dekiyle aynı olmalı, aksi rc=2)
"$PY" $WS/scripts/b2_tpe.py durum --calisma c100_T94
# rc=4 (bütçe dışı) sonrası: kalibrasyonu yenile → aynı komut + --kalibrasyon-yenilendi
# B2-hedef (Tiny, İKİNCİL, azaltılmış): --veri tinyimagenet32 --calisma tiny_T94 --n-b2 <N_dev> --gpu-sa-tavan 8 (+ Tiny n_deger=10000 kalibrasyonu)
# sahte deneme (GPU yok): --kip sahte --calisma SAHTE_x --kalibrasyon scripts/sablonlar/butce_kalibrasyon.SAHTE.json
```
Her değerlendirme = `kosum.py --kuyruk b2-<calisma> --gpu-zorunlu --zaman-siniri-dk 30 --kural {"nan_kes":false,"sabit_sn":600} -- rakip_kos.py
--betik airbench94 --varyant <birleşik> --veri <v> --bolum val --seed <s> --cihaz cuda --isinma --isinma-epoch 1 --norm <n> --hyp-json
sonuclar/b2/<calisma>/hyp/<özet>.json --cikti {RUN_DIR}` (K3-PLAN B0 satırıyla aynı ısınma). Koşum dizinleri `runs/<zaman>_B2_<calisma>_a<k>_<özet>_s<seed>`
(doğrulama `_v_<özet>`) → `kosum.py durum` ve N sayımında görünür. Çıktılar: `sonuclar/b2/<calisma>.db` (Optuna RDB), `sonuclar/b2/<calisma>/{denemeler.csv,
dogrulama.csv, dondurulmus.json, durum.json, hyp/}`. Çıkış kodları: 0 bitti · 2 ayar/ön-uçuş · 3 kilit · 4 bütçe dışı/kalibrasyon eksik · 5 başarısızlık · 6 altyapı.
Durdur-devam: süreç ölürse aynı komut yeniden verilir; RUNNING deneme FAIL("kesinti") olur, aynı k aynı parametrelerle yeniden önerilir, tamamlanmış seed dizinleri yeniden kullanılır (test edildi).

Analiz: `istatistik.py analiz --girdi aile.json --cikti-dir sonuclar/istatistik/<ad>` (girdi: `istatistik.py kosumlardan ... --kol-a --kol-b`);
`pareto.py --kok $WS --kol 'B0=^B0_ab94$' --kol 'B2=^B2_c100' ... --butce <½T> <T> <2T> --kesit epoch=5,10,20 --cikti-dir sonuclar/pareto/<ad>`.

## 4. Bütçe sayımı
- **N_B2 = N_dev** (+ GPU-saati cömertliği). Sayılan B2 değerlendirmeleri = 2 × (COMPLETE deneme) + 5 × (doğrulanan konfig). Sayılmayanlar (B2 lehine,
  `dondurulmus.json:butce`'de ayrı raporlanır): iki kez çöken değerlendirme (FAIL, en çok 10), bellek yetersiz / T ≤ t_sabit (PRUNED: koşum YOK ya da OOM),
  kesinti ve bütçe-dışı denemeler (yeniden koşulur).
- Örnek: N_dev = 455 → 203 deneme (406) + 50 = 456 değerlendirme. T_94 ≈ 60 sn + ~20 sn ek yük → ≈ 10.1 sa tek süreç (kesintili sürdürülebilir).
- Pareto örneği (yalnız biçim): dev 40 koşum 10/25/5 → N_B2=455 için pay 114/285/57 (tavan). **57 < 70 → o G noktasında taslak prosedürü (≥10 deneme + 10×5) kurulamaz** (§6-6).
  2026-10-14 KARAR sonrası (taban 70): pay **114/285/70**, `taban_ek` = 13, toplam 469 (> 455; fazlalık rakip lehine, raporlanır), deneme 32/118/10. Bir G'ye hiç
  geliştirme koşumu düşmezse o G `aktarim`'dadır (pay 0, arama yok).

## 5. K3'te ölçülecek kalibrasyon girdileri (şef; GPU kapısı açılınca, B2/R/B1/kartlar ORTAK tablo)
1. Varyant adı `KAL_<...>`, seed 0, CIFAR-100 val, `--isinma --isinma-epoch 1`, `--norm kaynak`, kollarla aynı derleme kararı; yalnız `sure_gecerli=1`.
2. Her genişlik w ∈ {0.75, 1, 1.5, 2}: (batch 1024, tta 2) **iki farklı epoch** (ör. 3 ve 9.9) + batch 512 ve 2048 (tta 2, bir epoch) + tta 0 ve 1 (batch 1024)
   → 6 koşum/w, 24 koşum; gürültü için ×2 → ~48 kısa koşum (T_94 = 60 sn varsayımıyla ≲ 1 GPU-sa). `butce_doldurucu.py uydur --desen '^KAL_'` → `sonuclar/kalibrasyon/butce_kalibrasyon.json`
   (artık bağıl RMS < %1 beklenir; tanımlanamayan tasarımı fonksiyon reddeder).
3. Cutout: w=1, batch 1024'te cutout 0 vs 12 bir kez; fark ≥ %1 ise `--cutout-ayri` ile cutout-açık adım kayıtları da ölçülür.
4. Bellek: batch 2048 × genişlik 2 (taslak `[MÜHÜR-ÖNCESİ]`) — OOM olursa sürücü PRUNED işaretler; ön kayıtta 2048'in uzaydan çıkarılması mı yoksa PRUNED mı kalacağı KARAR.
5. Hedef veriler (B2-aktarım/B2-hedef/R): Tiny n_deger=10 000 için tta×w sabit kayıtları (aynı tasarım, yalnız tta parçası); IN32-100 n_deger=5 000 (CIFAR-100 ile aynı).
6. T_94 (≥5 seed medyan, B0_ab94) ve tablo üretildikten sonra B0 reçetesinin doldurucu epoch'u 9.9'a yakın olmalı (sağlık denetimi; %5 dışı → tasarım/ölçüm hatası).

## 6. Açık kararlar ve riskler (şef)
1. **[ÇÖZÜLDÜ 2026-10-13: `varyantlar/B2_birlesik/airbench94_b2.py`, test_b2_varyant 8/8]** ~~ENGEL — birleşik varyant yok.~~ Uzay head-lr (H05) ve cutout (H06) içeriyor; mevcut iki varyant ayrı dosya, `--varyant` tek dosya alır ve köprü bilinmeyen
   hyp anahtarını reddeder. `varyantlar/B2_birlesik/airbench94_b2.py` (H05+H06 birleşimi) `_varyant_uret.py` ile üretilip testlenmeli (m=1, cutout=0 → ebeveynle
   bit-bit aynı). Mevcut dosyalara dokunmadım; sürücü gerçek kipte bu dosya yoksa rc=2 ile başlamaz (`--varyant-yolu` ile başka yol verilebilir).
2. **[ÇÖZÜLDÜ 2026-10-14: şef KARARI ON-KAYIT §2.3 "N_dev sayım kuralı"; mekanik sayaç `scripts/n_dev_say.py` (test_n_dev 13/13). Pencere
   [K3.5 başı, mühür) config.json `baslangic`'ına göre (yoksa dizin adı öneki); kurallar sırayla: ad deseni `^KAL_|^B2_|^R_FINAL` → seed 900–901 →
   **K3 B0 = seed 0–4 VE (varyant `^B0_` VEYA kuyruk `^k3-b0`)** (seed blokları çakışmaz: K4 ebeveyni aynı `B0_ab94` adını 100–104/200–209'da kullanır;
   `k3-b0-tekrar` da K3 B0) → `.done` yok/rc≠0 → meta.json veri=cifar100 & bolum=val → `val_acc`. `-tekrar` ve aynı-saniye `-1` dizinleri ayrı sayılır.
   Penceredeki herhangi bir koşumda `test_*` (CIFAR-10 resmî-test replikasyonu hariç) → rc=3. GPU-sa = Σ `.done:sure_sn`/3600; `--G` ile G başına n/GPU-sa.]**
   **[ÇÖZÜLDÜ 2026-10-14, şef kararları 2. tur: (1) `k3-b0-tekrar` = K3 B0 → DIŞLANIR (K3 kalibrasyonu iki tarafa ortak bilgi, tekrarları da öyle;
   "-tekrar DAHİL" kuralı YALNIZ K4 tekrarları içindir — n_dev_say.py başlığında yazılı). (2) `^B1_` varsayılan dışlamada (rakibin koşumu, bizim
   geliştirmemiz değil); K3.5 sonrası diğer `k3-*` kuyruk koşumları SAYILIR + uyarı. (3) `sure_gecerli=0` koşumlar N_dev'e ve gpu_sa'ya SAYILIR ama G
   ATAMASINDAN (dev_sureler.json + `--G` dökümü) DIŞLANIR (termal askı süreyi şişirir → yanlış G); `sure_gecerli` alanı olmayan / egitim_sure_sn'siz
   koşumlar da G'den dışlanır; sayı ve oran `g_atama`'da, oran > %10 → uyarı. `--G` dökümünde `gpu_sa_olcekli` = toplam N_dev GPU-saatinin G'lere
   atanan-duvar oranında bölüşümü (toplamı N_dev GPU-sa; `ara --gpu-sa-hedef` için önerilen değer, dışlananların saatleri de B2'ye verilir).
   (4) aktarım betiği `scripts/b2_aktarim.py`. (5) `--ek-baslangic` veri alanı zorlanır. test_b2_istat 46/46, test_n_dev 15/15.]**
   ~~N_dev sayımı (öneri):~~ `runs/*` içinde `.done rc=0` ve `val_acc` içeren, CIFAR-100 val, K3.5–mühür arası bütün K4 koşumları (B0 ebeveyn 100–104/200–209, kart seviyeleri,
   kural adayları, `-tekrar` koşumları DAHİL); seed 900–901 (ön-uçuş), K3 B0 0–4, `KAL_*` kalibrasyon ve B2'nin kendi koşumları HARİÇ. Çöken (rc≠0) koşumlar sayılmaz.
   Geliştirme GPU-saati B2 ile AYNI tanımla: aynı kümenin `.done:sure_sn` (duvar) toplamı. Sayım komutu mühürden önce yazılmalı (desenler varyant adlandırmasına bağlı).
3. **[ÇÖZÜLDÜ 2026-10-14: şef KARARI ON-KAYIT §2.3 "Seed düzeni" — bütün B2 denemeleri ORTAK 3000/3001, doğrulama 3100–3104 (kodda zaten böyle:
   `ARAMA_SEEDLERI`, `DOGRULAMA_SEEDLERI`; değişiklik gerekmedi).]** ~~Seed düzeni:~~ bütün denemeler ortak 3000/3001 (eşleşmiş sıralama; tarama düzenimizin aynası) varsaydım; alternatif deneme başına farklı seed. Taslak belirtmiyor → şef onayı.
4. ±%5 dışı → otomatik değil, DUR (rc=4) + şefin yeniden kalibrasyonu; çok sık olursa uzun koşumu böler.
5. Uygulanamaz konfig (T ≤ t_sabit, OOM) → PRUNED (koşum kesilmesi değil; TPE en kötü sayar), N_B2'ye sayılmaz. Iraksayan konfig (sonlu olmayan val_acc) → değer 0.0 + `iraksama` etiketi.
6. **[ÇÖZÜLDÜ 2026-10-14: şef KARARI ON-KAYIT §2.3 (a)(b)(c) — (a) `pareto_pay(..., taban=70)` / `pareto-pay --taban 70` (varsayılan): 0 < pay < 70 →
   70, `taban_ek` + `pay_tabansiz` raporlanır, toplam N_dev'i aşabilir (rakip lehine); (b) dev_sayim = 0 → pay 0 + `aktarim` listesi (arama yok;
   donmuş T_94 konfig `butce_doldurucu.py hesapla` ile taşınır); `yetersiz` taban sonrası (taban ≥ 70 → boş); `--taban 0` = eski davranış (200 rastgele
   girdide yedekle birebir); (c) `ara --ek-baslangic <T_94 dondurulmus.json>`: B0'dan sonra deneme 1 (B0 ile özdeşse eklenmez). test_b2_istat +11.]**
   ~~Pareto payı küçük G noktaları:~~ ½T_94 ve 2T_94'e düşen geliştirme koşumları azsa (yalnız H03/H09) pay < 70 → taslak prosedürü kurulamaz; taslakta çözüm yok
   (seçenek: nokta başına en az 70 tabanı / doğrulamayı orantılı küçültmek) — mühürden önce KARAR; sürücü <70'i reddeder, `pareto_pay` `yetersiz` listesinde bayraklar.
7. Optuna sürümü DB'ye yazılır; farklı sürümle sürdürme rc=2 (determinizm). 4.9.0 pinli.
8. Süre: N≈455'te ~10 GPU-sa tek süreç; K4+B2 tavanı (30) içinde, ancak T_94 > 60 sn ise SIRALAMA.md §4 hesabı yenilenmeli.

## 7. Testler (GPU'suz) — `CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_b2_istat.py [-k desen]`
2026-10-14 son koşu (şef kararları 2. tur sonrası): **test_b2_istat 46/46 GEÇTİ, 73.2 sn** + **test_n_dev 15/15 GEÇTİ, 2.4 sn** (bn_kos.ps1, BelowNormal,
2 iş parçacığı, torch içe aktarılmadı); uyum denetimi `test_b2_varyant.py -k K3_B2TpeGercekKip` 3/3 (cuda_init=False; `SONUC_B2V_kismi.md`). Ayrıntı `scripts/testler/SONUC_B2.md`
(n_dev bölümü sonda). Önceki: 2026-10-13 21:27 32/32, 50.4 sn (`SONUC_B2.md.mühür_karar_oncesi.bak`).
Yeni (2026-10-14): taban 57→70 / sıfır pay → `aktarim` / taban 0 = karar öncesi sürümle birebir (200 rastgele girdi) / CLI `--taban`; ek-başlangıç: deneme 0 = B0,
deneme 1 = donmuş konfig, bütçe 20+50 = 70 değişmez, kesinti sonrası aynı dizi, donmuş = B0 ise yeniden eklenmez, sürdürmede farklı/eksik değer rc=2, uzay dışı/
eksik/aralık dışı/sonlu olmayan/seçenek dışı/tür/bool rc=2 (DB oluşmaz), gerçek kipte SAHTE dosya rc=2; n_dev_say: her dışlama nedeni, `-tekrar` dahil, rc≠0,
yarı açık pencere, test_* rc=3 (dışlanan adlı/çökmüş koşumda da), CIFAR-10 test replikasyonu muaf, `--G` dökümü = pareto-pay ataması, çıktı pareto-pay'e girer.
2. tur: `^B1_` dışlama, `k3-*` uyarısı, sure_gecerli=0 / alan yok → N_dev'de var G'de yok (dev_sayim 200 sn'lik şişmiş koşumu 120'ye ATAMAZ), %10 eşiği
(1/11 uyarı öneksiz, 2/12 önekli), ölçekli GPU-sa toplamı = N_dev GPU-sa; ek-başlangıç veri farklı/yok → rc=2 (yeni çalışmada DB oluşmaz, sürdürmede de);
b2_aktarim: satır şeması kuyruk.py `oku_kuyruk` ile okunur, epoch = doldurucu (CIFAR-100 ve Tiny n'leriyle), epoch dışı hyp donmuşla aynı, kalibrasyon eksik /
T ≤ t_sabit rc=4, test kilidi / .jsonl değil / WS/kuyruk yolu / var olan çıktı / gerçek kipte SAHTE / hyp↔params tutarsız / uzay dışı rc=2, WS/kuyruk ve
WS/runs'a hiçbir testte yazılmadı.
TPE determinizmi, deneme 0 = B0, durdur-devam (k=5'te kesinti → aynı 25 deneme/değer/donmuş konfig, tamamlanmış seed dizini yeniden kullanıldı), 10×5 doğrulama ve
bütçe sayımı (100 = 50+50), bütçe-dışı durma/yeniden koşum, ayar değişikliği reddi, gerçek kip ön-uçuşu ve komut satırı (çalıştırmadan), `kuyruk.py izle` uyumu,
Holm/t/Wilcoxon elle hesaplanmış değerler, bootstrap tekrar üretilebilirliği, güç kuralı, Pareto cephesi/kesit/yamuk alanı.

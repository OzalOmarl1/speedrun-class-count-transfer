# Rakip Kurulumu — airbench (Keller Jordan) · Konu 2.6

*Hazırlayan: rakip-kurucu (hafif mod, GPU'suz) · 2026-10-12. GPU ile ilgili maddeler K3 kapısında doldurulur.*

## 1. Pin (R1)

| Alan | Değer |
|---|---|
| Repo | https://github.com/KellerJordan/cifar10-airbench (dal `master`) |
| **Commit** | **`4c1b6d1e3889b037efadcfd5c0ea65b246592362`** — 2025-11-15T22:31:56Z, "Update README.md" (GitHub API'de en son commit; literatur-cipa.md §1.2) |
| Yerel kopya | `WS/rakip/cifar10-airbench/` — HEAD **detached** bu commit'te, çalışma ağacı temiz (`git status --porcelain` boş) |
| Lisans | MIT — "Copyright (c) 2024 Keller Jordan" (`LICENSE`). Port/varyantlar atıf + lisans başlığını korur. |
| Makale | Jordan, K. *94% on CIFAR-10 in 3.29 Seconds on a Single GPU*, arXiv:2404.00498v2 |
| Rakibe yama | **YOK** (R2). Uyum değişiklikleri rakip dışında: `WS/varyantlar/ortak/` (port) + `YAMALAR.md` orada. Bu yüzden `rakip/YAMALAR.md` açılmadı. |

Doğrulama (kopyala-çalıştır, Git Bash; exFAT sahiplik kaydetmediği için `safe.directory` YALNIZ komut başına verilir, global config değişmez):
```bash
source /e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f/env/env.sh
cd "$WS/rakip/cifar10-airbench"
git -c safe.directory='*' checkout --detach 4c1b6d1e3889b037efadcfd5c0ea65b246592362
git -c safe.directory='*' rev-parse HEAD          # → 4c1b6d1e3889b037efadcfd5c0ea65b246592362
git -c safe.directory='*' status --porcelain      # → (boş)
```
Sıfırdan klon (gerekirse): `git clone https://github.com/KellerJordan/cifar10-airbench "$WS/rakip/cifar10-airbench"` + yukarıdaki checkout.
Birim testi `G_Yapisal.test_rakip_pin_ve_temiz` pin + temizliği her test koşumunda denetler.

## 2. Bağımlılıklar
Rakip betikleri yalnız `torch` + `torchvision` ister (setup.py: airbench 0.1.9, Python 3.7–3.11). Deney ortamında
**yeni paket kurulmadı**: `WS/env/.venv` (Python 3.11.17, torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.4.6;
`WS/env/requirements.lock` değişmedi). Yazarın sürümleri: torch 2.1.2+cu118 (legacy), 2.4.0/2.4.1 (güncel) → sürüm farkı
protokol farkları tablosunda (§5). `torch.compile` yolu için `triton-windows<3.7` K3'te ŞEF kararıyla denenecek
(2026-10-14: **kuruldu** `triton-windows==3.6.0.post26`, yalnız import doğrulandı — `env/KURULUM.md`; derleme KARARI K3'te `k3-derle` +
`K3-RUNBOOK.md` §1 ölçütüyle; kuyruklar `scripts/k3_kuyruk_uret.py` ile üretildi, varsayılan derlemesiz).

## 3. Dosya listesi ve rolleri

| Dosya | Rol bu çalışmada |
|---|---|
| `legacy/airbench94.py` | **BİRİNCİL replikasyon** (CIFAR-10 test, 94.01%, std 0.128 pt, Tablo 4 bu konfigürasyon). Derlemesiz → Windows-güvenli. Port: `varyantlar/ortak/airbench94.py`. B0 airbench94-ölçeği. |
| `legacy/airbench95.py` | Süre–doğruluk Pareto'nun orta noktası (95.01% @ 10.4 A100-s). Port: `airbench95.py`. |
| `legacy/airbench96.py` | Uzun bütçe ucu (96.03% @ 34.7 A100-s, 37 ep). Makaledeki CIFAR-100 Tablo 5 sonucu (79.27/79.76%) **makale sürümü** airbench96'ya (40 ep, 46.3 s) aittir; bu dosya ondan farklıdır (literatur-cipa §1.2 notu). Port: `airbench96.py`. |
| `airbench94_muon.py` | Güncel 94% rekoru (Muon, 2.59 A100-s). İkincil replikasyon satırı; optimizatör karşılaştırması (Muon vs SGD) için. `@torch.compile` + `max-autotune`. Port: `airbench94_muon.py`. |
| `airbench96_faster.py` | Güncel 96% (27.3 A100-s): proxy ağla veri filtreleme (her 1024'lük batch'ten en yüksek kayıplı 512). Derlenmiş. Port: `airbench96_faster.py`. |
| `legacy/airbench94_compiled.py` | airbench94'ün derlenmiş eşi (3.09 s); ayrı port yapılmadı (mantık airbench94 ile aynı, yalnız derleme + iki model). |
| `airbench/` (paket: `lib_airbench9x.py`, `utils.py`) | pip paketi sürümü; kullanılmıyor (bağımsız betikler referans). |
| `research/airbench94_muon_simple.py` | araştırma notu; kullanılmıyor. |

## 4. Hiperparametre tabloları (pin commit'te, kaynak koddan) — bileşen aktarım analizi (katkı i) için ağaç tabanı

Ortak (5 betik): GPU'da önceden yüklü veri (fp16, channels_last), **alternating flip** (epoch 0 rastgele çevirme, sonra her tek
epoch hepsi ters), reflect-pad ile rastgele kaydırma, whitening katmanı (2×2 yama, genişlik 24 = 12 öz-vektör ±, eps 5e-4,
**ilk 5000 eğitim görüntüsünden** öz-ayrışım, ağırlık donuk), Dirac (özdeşlik) konv. başlangıcı, GELU, BN ağırlığı donuk (yalnız bias),
BN eps 1e-12, kayıp **toplam** indirgemesi, Nesterov momentum, TTA (2 = ayna + 1 px kaydırma; 6 görünüm), süre = CUDA event
(whitening init + eğitim + final TTA; epoch-içi değerlendirme hariç).

| Bileşen | `legacy/airbench94` | `legacy/airbench95` | `legacy/airbench96` | `airbench94_muon` | `airbench96_faster` |
|---|---|---|---|---|---|
| Epoch | 9.9 | 15 | 37 | 8 | 45 |
| Batch | 1024 (drop_last) | 1024 | 1024 | 2000 (drop_last) | 1024 (epochlar arası batch; geri-yayılım 512 seçilmiş) |
| Optimizatör | SGD Nesterov | SGD Nesterov | SGD Nesterov | **Muon** (konv filtreleri; NS-5, 3 adım, bf16, ağırlık normalizasyonu) + SGD Nesterov fused (whiten bias, BN bias, head) | SGD Nesterov |
| lr | 11.5 / 1024 örnek (ayrık parametrizasyon: lr_sgd = 11.5 / (1024·(1+1/(1−m)))) | 10.0 | 9.0 | Muon 0.24; bias 0.053; head 0.67 | 9.0 |
| BN-bias lr çarpanı | ×64 (`bias_scaler`) | ×64 | ×64 | (bias lr 0.053 ayrı) | ×64 |
| Momentum | 0.85 | 0.85 | 0.85 | SGD 0.85, Muon 0.6 | 0.85 |
| Weight decay | 0.0153 / 1024 örnek (lr'den ayrık) | 0.0153 | 0.012 | 2e-6 × batch = 0.004 (grup başına wd/lr) | 0.012 |
| lr çizelgesi | lineer ısınma 0.2→1.0 (%23 adım), lineer iniş →0.07 | aynı (94) | ısınma %10, iniş → **0** | ısınma yok, lineer → 0 (whiten bias: 3 epoch'ta → 0) | ısınma %10 (0.2→1), iniş → 0 |
| Label smoothing | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| Whitening bias eğitimi | ilk 3 epoch | 3 | 3 | ilk 3 epoch (adım bazlı) | `whiten_bias_epochs: 3` **ama etkisiz** (§6-K1: bias tüm eğitim boyunca öğrenir) |
| Augmentation | flip(alt.) + translate 2 | flip + 2 | flip + **translate 4 + cutout 12** | flip + 2 | flip + 4 + cutout 12 |
| Genişlik (block1/2/3) | 64/256/256 | 128/384/384 | 128/384/512 | 64/256/256 | ana 128/384/512, proxy 32/64/64 |
| Derinlik (ConvGroup başına konv.) | 2 | 2 | 3 (+ son iki konv üzerinde artık bağlantı) | 2 | ana 3 (artık), proxy 2 |
| BN momentum (airbench notasyonu) | 0.6 (PyTorch 0.4) | 0.6 | PyTorch varsayılanı 0.1 (= 0.9) | 0.6 | PyTorch varsayılanı |
| Çıkış ölçeği | ×1/9 | ×1/9 | ×1/9 | ÷256 (head(x)/genişlik); head std=1 başlangıç | ×1/9 |
| Lookahead / EMA | lookahead her 5 adım, decay 0.95⁵·(t/T)³, sonda tam kopya | aynı | aynı | **yok** | aynı (ana ağ) |
| TTA | 2 | 2 | 2 | 2 | 2 |
| torch.compile | yok | yok | yok | `@torch.compile` (NS) + `model.compile(max-autotune)` | 3 model `max-autotune` |
| Isınma koşusu (`__main__`) | `#main('warmup')` **yorum satırı** | yorum satırı | yorum satırı | var (rastgele etiket) | yok (yalnız derleme) |
| `__main__` koşum sayısı | 25 | 25 | 25 | 200 | 200 |
| Seed | tohumlanmıyor (her koşum rastgele) | ← | ← | ← | `random` modülünden (set_random_state) |
| Literatür (CIFAR-10 test, TTA) | 94.01% (n=1000 docstring; Tablo 4 n=10⁴, std 0.128) / 3.83 s | 95.01% (n=200) / 10.4 s | 96.03% (n=400) / 34.7 s | 94.01% (n=200) / 2.59 s | 96.00% (n=200) / 27.3 s |

Sınıf sayısının sabit yazıldığı yerler: `nn.Linear(..., 10)` (5 betik) ve ısınmadaki `torch.randint(0, 10, ...)` (legacy + muon).
Port bu iki noktayı ve veri yükleyiciyi değiştirir (B0 = naif port: çıkış K sınıf, gerisi aynı) — `varyantlar/ortak/YAMALAR.md`.

## 5. Protokol farkları (R3) — rakip makale/README ↔ bizim kurulum

| # | Fark | Neden | Beklenen etki |
|---|---|---|---|
| 1 | Donanım: RTX 4050 Laptop 6 GB (Ada sm89), turbo kapalı / Dengeli güç; yazar: A100 (400 W) | Kullanıcı donanımı (prompt §3) | Doğruluk etkilenmez; **mutlak süre kıyaslanmaz**, yalnız aynı makinede oranlar (prompt §5.3). |
| 2 | torch 2.11.0+cu128 (yazar 2.1.2 / 2.4.x) | Ortam pin'i (P25 ile ortak, CUDA doğrulanmış) | cuDNN/fp16 sayısal farklar; replikasyon toleransı (0.26 pt) bunu karşılar. |
| 3 | `torch.compile` varsayılan KAPALI (muon/faster rakipte açık) | Windows'ta Triton gerekir; K3'te `triton-windows<3.7` denenecek. Başarısızsa bütün kollar derlemesiz koşar (adil süre). | Doğruluk etkisi beklenmez (derleme anlamı değiştirmez); süre ↑ (yazar: derlemesiz 3.83 s vs derlenmiş 3.09 s). |
|   | **K3 KARARI (2026-10-18, k3-derle 5/5 rc=0): DERLE = EVET** (muon, faster, B1; legacy ab94/95/96 + KAL rakipteki gibi derlemesiz). Ölçüt (RUNBOOK §1): (1) 5/5 rc=0 ✓; (2) muon s900 val_acc evet 0.6724 − hayır 0.6700 = +0.0024 ≤ 0.015 ✓; (3) eğitim süresi muon 16.87 s vs 50.53 s (0.33×), faster3ep 12.49 vs 27.79 s (0.45×) ≤ 0.95× ✓; (4) ısınma duvarı (sıcak önbellek) evet s901 69.5 − hayır s900 18.8 = 50.7 s ≤ 180 ✓ (soğuk önbellek: 719/776 s, bir kez); (5) `Recompiling` 8 (muon) / 5 (faster) — HEPSİ ısınma koşusunda (grad_mode değişimi, son batch boyu, whiten_bias_grad açma/kapama, NS5 matris boyları), ölçülen koşumda 0 ✓. | Ölçüt (3) için süre geçerliliği: köprü 5 koşumda da `sure_gecerli=0` yazdı — neden §5-11'deki GPU-süreç denetiminin Windows WDDM `C+G` masaüstü süreçlerini (Edge WebView, Terminal, SearchHost, claude.exe…) rakip sayması (YANLIŞ POZİTİF). Termal yeniden denetim 5/5 GECERLI; listelenen süreçlerin hiçbiri Type `C` değil. Düzeltme: `rakip_kos.gpu_baska_surecler` artık nvidia-smi tablosunun Type sütununu okur (C veya python/kosum adlı = rakip); `test_gpu_surec.py` 5/5; canlı sınama: ikinci CUDA python süreci yakalandı. k3-derle `metrics.json` dosyaları DEĞİŞTİRİLMEDİ (kademesiz, analize girmez); karar bu kayda dayanır. |
| 4 | Her seed **ayrı süreç**, tek ölçülen koşum (rakip `__main__` 25/200 koşumu tek süreçte koşar) | kosum.py damgası/izleme; airbench issue #2 (koşumlar arası durum sızıntısı) | Doğruluk dağılımı aynı; ilk-koşum cudnn.benchmark maliyeti ısınmayla giderilir. |
| 5 | **Seed tohumlanır** (`random.seed`, `torch.manual_seed`); rakip tohumlamaz | R5 (seed bağlı + eşleştirilmiş tasarım) | Dağılım aynı; tekrar üretilebilirlik (CPU'da bit-bit doğrulandı; GPU'da cudnn.benchmark yüzünden yaklaşık). |
| 6 | Isınma koşusu (`--isinma`, rastgele etiket) ölçümden önce **bütün** betiklerde; legacy'de rakip yorum satırı yapmış | Prompt §5.3 (ısınma şartı); airbench makalesi sahte-veri ısınmasına izin verir | Süre ölçümü adilleşir; doğruluk etkilenmez (ölçülen koşum aynı RNG durumundan başlar). |
| 7 | Veri: torchvision indirmesi yerine WS veri sözleşmesi (`data/hazir/<veri>/{train,test}.pt`), aynı uint8 NHWC biçim | Tek veri kaynağı (V1–V3), val ayrımı | CIFAR-10'da içerik aynı (torchvision'dan üretilirse bit-bit). |
| 8 | CIFAR-10 replikasyonu: tam 50k train → resmî test (literatür protokolü; makale bu kümeyi "validation" da diyor) | Çıpa ile birebir kıyas | Yok. CIFAR-10 seçim kümesi DEĞİLDİR. |
| 9 | CIFAR-100/2. veri: eğitim = train − 5k val; değerlendirme = val (test kilitli). Whitening'in "ilk 5000" görüntüsü kalan train'den | Prompt §5.3, V4–V5 | Eğitim verisi %10 az (CIFAR-10 replikasyonunda yok). |
| 10 | CIFAR-10 dışı veride normalizasyon istatistiği eğitim alt kümesinden (`--norm egitim`); CIFAR-10'da rakip sabitleri | Rakip sabitleri CIFAR-10'a özgü; ön-işleme verinin kendisinden (saman adam önlemi) | Küçük (whitening katmanı ölçeği yeniden türetir). `--norm kaynak` ile rakip sabitleri de koşulabilir (ablasyon). |
| 11 | Süre CPU yolunda geçersiz (`sure_gecerli=0`); GPU'da başka süreç / termal askı → `sure_gecerli=0` | Prompt §5.3 | Doğruluk geçerli; süre için yeniden koşum. |

Epoch/augmentation/lr KISALTMASI YOK; bütün kollar rakibin varsayılan hiperparametreleriyle (override boş = rakip; test E).

## 6. Rakip kodunda saptanan tuhaflıklar (DEĞİŞTİRİLMEDİ; R2/R3 — davranış korunur, makalede belirtilir)
- **K1 — airbench96_faster whitening-bias dondurması hiç tetiklenmiyor:** `elif epoch == hyp['opt']['whiten_bias_epochs'] * steps_per_epoch`
  `epoch` (0..44) ile 3×48=144'ü karşılaştırır → asla doğru olmaz; `model_freezebias` kullanılmaz, whitening bias 45 epoch boyunca
  öğrenir. (Muhtemel niyet: `current_steps == ...`.) Rakibin 96.00% sonucu bu davranışla elde edildi → port aynen korur.
- **K2 — legacy betiklerde ısınma yorum satırı:** `#main('warmup')`; 25 koşumun ilki cudnn.benchmark seçimi içerir. Bizde her süreçte ısınma var (fark #6).
- **K3 — muon modül düzeyinde `open(sys.argv[0]).read()`** (kendi kaynağını loglamak için): içe aktaran betiğin kaynağını sistem
  kodlamasıyla (Windows'ta cp1254) okur. Köprü içe aktarırken `sys.argv[0]`'ı port dosyasına çevirir; port dosyalarına eklenen
  satırlar ASCII tutulur (üretici denetler).
- **K4 — airbench96_faster `__main__` ısınma yapmaz** ve `main()` içinde rastgele-etiket dalı yoktur → köprü ısınmayı veri
  katmanında rastgele etiketle verir (`port_ortak.AYAR['isinma_rastgele_etiket']`), betikler arası aynı.
- **K5 — muon whitening-bias lr'si** `1 − step/whiten_bias_train_steps` 3 epoch'tan sonra negatife döner; bias o andan sonra
  `detach` edildiği için grad'ı yok → SGD adımı atlanır (zararsız).

## 7. Koşturma (köprü) — K3 GPU kapısı açılınca
```bash
source .../env/env.sh
# replikasyon satırı (örnek; kuyruğa yazılır, foreground'da koşulmaz):
python "$SK/kosum.py" --kok "$WS" --varyant rep94 --seed 0 --asama 3 --gpu-zorunlu -- \
  "$PY" "$WS/scripts/rakip_kos.py" --betik airbench94 --veri cifar10 --bolum test --seed 0 \
  --cihaz cuda --isinma --isinma-epoch 1 --cikti {RUN_DIR}
```
Ayrıntılı plan, kuyruk taslağı ve beklenti dosyası taslağı: `WS/rakip/K3-PLAN.md`.

## 8. Süre / donanım kaydı (R6)
| Kalem | Değer |
|---|---|
| Hafif mod hazırlık (pin, port, köprü, testler) | 2026-10-12 17:30–18:10; CPU birim testleri 44/44, 378 sn (BelowNormal, 2 iş parçacığı) |
| GPU koşum toplamı | K3'te doldurulacak (`kosum.py durum` + damgalar) |
| GPU | RTX 4050 Laptop 6141 MB, sürücü 617.42 (nvidia-smi; K1 ortam raporu) — CUDA doğrulaması K3 ilk adımı |

---

# B1 — ResNet-18 standart CIFAR-K eğitimi (DeVries & Taylor 2017 resmî kodu) · 2026-10-13

*rakip-kurucu (hafif mod, GPU'suz): pin + port + köprü + CPU testleri + kuyruk/beklenti DOSYALARI. GPU'da hiçbir şey koşulmadı.*

## B1.1 Pin (R1)
| Alan | Değer |
|---|---|
| Repo | https://github.com/uoguelph-mlrg/Cutout (dal `master`) |
| **Commit** | **`287f934ea5fa00d4345c2cccecf3552e2b1c33e3`** — 2020-03-15T23:28:26-04:00, "Update scheduler" (orkestrasyon KARAR B1) |
| Yerel kopya | `WS/rakip/Cutout/` — HEAD **detached**, `git status --porcelain` boş (test `J7_Yapisal.test_cutout_pin_temiz_lisans`) |
| Lisans | **ECL-2.0** (Educational Community License 2.0 = Apache 2.0 + eğitim kurumlarına özgü patent maddesi; `LICENSE.md`). Kullanım/değiştirme/atıflı yeniden dağıtıma izin verir; yeniden dağıtım yapmıyoruz (yalnız `model/resnet.py` içe aktarılır). |
| Makale | DeVries, T. & Taylor, G. W. *Improved Regularization of Convolutional Neural Networks with Cutout*, arXiv:1708.04552 (2017) |
| Rakibe yama | **YOK** (R2). Model dosyadan içe aktarılır; eğitim döngüsü rakip dışında: `WS/varyantlar/b1/` + `YAMALAR.md` orada. |

```bash
source /e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f/env/env.sh
cd "$WS/rakip" && git -c safe.directory='*' clone https://github.com/uoguelph-mlrg/Cutout Cutout
cd Cutout && git -c safe.directory='*' checkout --detach 287f934ea5fa00d4345c2cccecf3552e2b1c33e3
git -c safe.directory='*' rev-parse HEAD        # → 287f934ea5fa00d4345c2cccecf3552e2b1c33e3
git -c safe.directory='*' status --porcelain    # → (boş)
```
Bağımlılık: yalnız `torch` (model). `train.py`'nin `tqdm`/`torchvision` dönüşümleri kullanılmaz → **yeni paket kurulmadı**, `env/requirements.lock` değişmedi.

## B1.2 Literatür çıpası ve airbench Tablo 5 ilişkisi
- arXiv:2404.00498v2 (Jordan 2024) **Ek B Tablo 5**'teki CIFAR-100 ResNet-18 değerleri **77.54% (flip+crop) / 78.04% (+cutout)**,
  DeVries & Taylor 2017 **Tablo 1**'den alıntıdır (hata 22.46 ± 0.31 / 21.96 ± 0.24, 5 koşum ortalaması; bu repo README'sinde aynı tablo)
  ve **bu kodun** sonucudur (200 epoch, batch 128, Nesterov SGD 0.9, wd 5e-4, lr 0.1, ×0.2 @ 60/120/160; test kümesi, 50k eğitim).
  airbench makalesi bunları "bulabildiğimiz en yüksek" ResNet-18 değerleri olarak verir; aynı bütçe DEĞİLDİR (airbench96 TTA kullanır, ResNet-18 kullanmaz).
- B1 uzun bütçe beklenti bandı (koşumdan önce, `kuyruk/k3-b1.beklenti.json`): **val_acc ∈ [0.750, 0.785]** (45k eğitim + 5k val gevşetmesi,
  K3-PLAN §3); **tavan 0.80** (ResNet-18'de görülmemiş → sızıntı soruşturması).

## B1.3 Port, kipler, köprü
- Model: `varyantlar/b1/b1_model.py` → rakip `model/resnet.py::ResNet18(num_classes=K)` (K=100: 11 220 132 parametre; 1.11 GFLOP/örnek ileri).
- Döngü: `varyantlar/b1/b1_egitim.py` (reçete birebir; AST testiyle `train.py` sabitlerine bağlı). Köprü: `scripts/b1_kos.py`
  (rakip_kos.py ile aynı metrics.json şeması, test kilidi rc=3, açık cihaz rc=4/5, CUDA-event süresi, `sure_gecerli` aynı mantık).
- **İki kip:** `--kip uzun` (200 epoch; süre `sure_rapor_disi=1`) · `--kip sabit --sure-butcesi-sn T_k [--cizelge lineer|multistep]`
  (ısınma → 50 adım kalibrasyon → N = ⌊(T_k − t_eval)/t̂⌋ → bütçe-farkında çizelge → 10 adımda bir CUDA-event bekçisi → final değerlendirme zamanlı).
- **B1'i güçlendiren değişiklikler** (ayrıntı + gerekçe `varyantlar/b1/YAMALAR.md` §2): B1-1 veri+augmentation GPU'da · B1-2 AMP fp16 +
  GradScaler · B1-3 channels_last · B1-4 eğitim-alt-kümesi normalizasyonu · B1-5 değerlendirme batch 500 · B1-6 bütçe-farkında çizelge
  (sabit kip) · B1-7 ısınma · B1-8 isteğe bağlı derleme (K3 kararı bütün kollara aynı).

## B1.4 Protokol farkları (R3) — rakip makale/README ↔ bizim B1
| # | Fark | Neden | Beklenen etki |
|---|---|---|---|
| B1-F1 | Eğitim 45k, değerlendirme 5k val (test kilitli; K5'te `--egitim-kumesi split`) | prompt §5.3 | −0.5…−1.5 pt (çıpa 50k+test) |
| B1-F2 | LR düşüşü epoch 60/120/160 başında (yazarın PyTorch ≥1.4 satırı); yazar dönemi (0.4, `step(epoch)`) 61/121/161 | torch 2.11 | ihmal edilebilir (test J5) |
| B1-F3 | torch 2.11 başlatma (BN ağırlığı 1; yazarın PyTorch 0.4.0'ında U(0,1)) | sürüm | küçük |
| B1-F4 | GPU veri/augmentation, AMP, channels_last, eğitim-alt-kümesi normu, değerlendirme batch 500 | adalet (airbench'te var) | doğruluk ≈ aynı; süre ↓ (B1 lehine) |
| B1-F5 | Cutout varsayılan kapalı (çıpa 77.54 cutout'suz); `--cutout 8` → çıpa 78.04 | birincil çıpa | yok |
| B1-F6 | Sabit-saniye kipinde 200-epoch çizelgesi yerine N adımlık bütçe-farkında çizelge | basamağı ortadan kesmek saman adam olurdu | B1 lehine |
| B1-F7 | Her seed ayrı süreç, tohumlanmış (yazar Cutout'ta numpy RNG tohumlamaz) | R5 | dağılım aynı |
Epoch/batch KISALTMASI YOK: `--epoch-sayisi`/`--batch` yalnız duman/CPU testinde, `metrics.kisaltilmis=1` yazar; beklenti aşama 3 bunu reddeder.

## B1.5 Kuyruk (YAZILDI, BAŞLATILMADI) — `kuyruk/k3-b1.jsonl` + `kuyruk/k3-b1.beklenti.json`
| Aşama | Varyant | Seed | Komut özeti | Zaman sınırı |
|---|---|---|---|---|
| 1 duman | `B1_uzun_duman` | 900 | `b1_kos.py --kip uzun --epoch-sayisi 3 --isinma` (kisaltilmis=1) | 20 dk |
| 1 duman | `B1_sabit_duman` | 900 | `b1_kos.py --kip sabit --sure-butcesi-sn 60` (t̂ ölçümü → uzun koşum süresi tahmini) | 15 dk |
| 3 tam | `B1_uzun` | 0, 1, 2 | `b1_kos.py --kip uzun --isinma` (200 ep) | 300 dk/koşum |
Aşama 2 ön-uçuş YOK (gerekçe: 200 epoch'un kısaltılmışı literatür bandını sınayamaz; 3 tam seed'in kendisi kapıdan geçer; şef isterse
`--epoch-sayisi 30` ile mekanik ön-uçuş eklenebilir). Aşama 3 kapısı kuyruk içinde koşmaz → şef: `python SK/beklenti_kontrol.py --kok WS --kuyruk k3-b1 --asama 3`.
Başlatma (YALNIZ ŞEF, K3 GPU kapısı açıkken): `python SK/kuyruk.py --kok WS kos k3-b1 --kademeli` (bg Bash) + `izle k3-b1` (Monitor).
Sabit-saniye satırları (B1@T_k, ≥25 seed final) T_k = B0 medyanları ölçüldükten sonra yazılır:
`b1_kos.py --kip sabit --sure-butcesi-sn <T_k> --t-kaynak "<B0_ab9k medyan, kuyruk/run>" --cizelge lineer --veri cifar100 --bolum val --seed <s> --cihaz cuda`.

## B1.6 Süre / donanım kaydı (R6)
| Kalem | Değer |
|---|---|
| Hafif mod hazırlık | 2026-10-13 21:00–; CPU birim testleri `scripts/testler/SONUC_B1.md` (BelowNormal, 2 iş parçacığı) |
| GPU tahmini | ResNet-18 200 ep × 45k ≈ 30 PFLOP; RTX 4050 Laptop'ta ≈ 1.5–2 sa/seed (K3-PLAN §3 tahmini; `B1_sabit_duman`'ın t̂'sı × 70 400 adım ile güncellenir) → 3 seed ≈ 4.5–6 sa |
| GPU koşum toplamı | K3'te doldurulacak |

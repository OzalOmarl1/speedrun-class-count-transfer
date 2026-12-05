# B1 — ResNet-18 standart CIFAR-K eğitimi: port ve değişiklik kataloğu

**Kaynak:** `rakip/Cutout@287f934ea5fa00d4345c2cccecf3552e2b1c33e3` (uoguelph-mlrg/Cutout, DeVries & Taylor 2017,
arXiv:1708.04552; lisans **ECL-2.0**). Rakip dizinine YAZILMADI (R2): model `model/resnet.py` dosyasından **doğrudan**
içe aktarılır (`b1_model.py`, kopya yok; `sys.dont_write_bytecode` → `__pycache__` yazılmaz; test J3/J7 ağacın temiz
kaldığını denetler). `train.py` çalıştırılmaz; reçetesi `b1_egitim.py`'de GPU-yerleşik olarak yeniden yazılmıştır ve
sabitleri `train.py`'den AST ile okunup karşılaştırılır (test `J7_Yapisal.test_kaynak_recete_train_py_ile_ayni`).

| Dosya | Rol |
|---|---|
| `b1_model.py` | rakip `ResNet18(num_classes=K)` yükleyici + FLOP sayımı (rakip_kos.py ile aynı yöntem) |
| `b1_egitim.py` | GPU-yerleşik veri/augmentation, LR çizelgeleri, sabit-saniye planı, bütçe bekçisi, eğitim döngüsü, değerlendirme |
| `WS/scripts/b1_kos.py` | köprü: test kilidi, açık cihaz, ısınma/kalibrasyon, CUDA-event süresi, termal/GPU geçerliliği, metrics.json |
| `WS/scripts/testler/test_b1.py` (+ `calistir_b1.py` → `SONUC_B1.md`) | CPU birim testleri (grup J) |

## 1. Kaynaktan BİREBİR alınanlar (değişmedi)
| Kalem | Kaynak (`train.py` / `model/resnet.py`) | Bizde |
|---|---|---|
| Model | `ResNet18(num_classes)` — 3×3 gövde, maxpool yok, BasicBlock [2,2,2,2], avg_pool 4, Linear(512, K) | aynı nesne (rakip dosyası); K=100 → **11 220 132** parametre (test J3) |
| Optimizatör | `SGD(lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)`, bütün parametreler (BN dahil) | aynı |
| Batch / epoch | 128 / 200 | aynı (uzun kip) |
| LR çizelgesi | `MultiStepLR([60,120,160], γ=0.2)` (SVHN dışı), epoch sonunda adım | `lr_uzun`: torch MultiStepLR + `scheduler.step()` ile bit-bit aynı (test J5) |
| Kayıp | `CrossEntropyLoss()` (ortalama) | `F.cross_entropy` (ortalama) |
| Augmentation | `RandomCrop(32, padding=4)` (sıfır dolgu, PİKSEL uzayında) → `RandomHorizontalFlip()` → `ToTensor` → `Normalize` → [`Cutout(1, L)`] | aynı dağılım, GPU'da (B1-1) |
| Cutout | `util/cutout.py`: merkez (y,x) ~ U{0..H−1}, kutu [c−L//2, c+L//2) ∩ görüntü, normalizasyondan SONRA 0 | aynı (GPU, torch RNG); `--cutout 8` = README CIFAR-100 ayarı |
| Veri sırası | `DataLoader(shuffle=True)`, **drop_last yok** | her epoch randperm, son kısmi batch korunur (45k → 351×128 + 72) |
| Değerlendirme | `cnn.eval()`, TTA yok, top-1 | aynı (`val_acc == val_acc_notta`) |
| cudnn | `cudnn.benchmark = True` | aynı (cuda yolu) |

## 2. B1'i GÜÇLENDİREN değişiklikler (adalet; airbench'in sahip olduğu hızlandırmalar B1'e de verildi — saman adam önlemi)
| Kod | Değişiklik | Kaynak | Gerekçe | Beklenen etki |
|---|---|---|---|---|
| **B1-1** | **Veri GPU'da önceden yüklü** (uint8 NCHW, 4 px sıfır dolgulu) + **augmentation GPU'da** (kırp/çevir/Cutout batch-vektörel; cihazda `torch.Generator`) | CPU `DataLoader(num_workers=2, pin_memory)` + PIL dönüşümleri | airbench veriyi GPU'da tutar; CPU yükleyici (i) P25 ile CPU çekişmesi, (ii) USB darboğazı yaratır, (iii) B1'i yükleyiciye bağlı yavaşlatırdı | Doğruluk: aynı dağılım (test J1). Süre: ↓ (sabit-saniye kolunda B1 lehine) |
| **B1-2** | **AMP fp16 autocast + GradScaler** | fp32 | airbench fp16 koşar; B1'e verilmezse saman adam | Doğruluk: standart AMP, etkisi ihmal edilebilir beklenir (GradScaler ilk adımlarda birkaç adımı atlayabilir — standart davranış). Süre: belirgin ↓ (Ada tensör çekirdekleri) |
| **B1-3** | **channels_last** bellek düzeni (model + girdi) | NCHW | airbench channels_last kullanır; cuDNN fp16 NHWC çekirdekleri | Doğruluk: yok (test J3 ileri geçiş eşdeğerliği). Süre: ↓ |
| **B1-4** | **Normalizasyon istatistiği eğitim alt kümesinden** (`--norm egitim`, varsayılan; ON-KAYIT §2.2) | CIFAR-10 sabitleri (125.3,123.0,113.9)/(63.0,62.1,66.7) CIFAR-100'de de | Veri kümesine uygun istatistik; val/test sızmaz (test J1). `--norm kaynak` ile yazarın sabitleri birebir | Çok küçük (ilk konv + BN ölçeği yeniden öğrenir) |
| **B1-5** | **Değerlendirme batch'i 500** | 128 | Yalnız hız (BN eval modunda istatistik batch'ten bağımsız) | Doğruluk: yok. Sabit-saniye kolunda zamanlanan final değerlendirme ↓ |
| **B1-6** | **Bütçe-farkında çizelge** (yalnız sabit-saniye kip): N planlı adım üzerinde lr 0.1 → 0 lineer (Li, Yumer, Ramanan 2020, ICLR); ikincil `--cizelge multistep` = [0.3,0.6,0.8]·N, γ=0.2 | 200 epoch'a sabitlenmiş MultiStep | Basamaklı çizelgeyi bütçede ortadan kesmek saman adam olurdu; bütçe-farkında çizelge kısa bütçede bilinen en iyi basit seçim | Kısa bütçede doğruluk ↑ (B1 lehine) |
| **B1-7** | **Isınma** (rastgele etiket, 20 adım + son kısmi batch şekli + bir değerlendirme geçişi; aynı model nesnesi, sonra başlangıç durumuna geri yüklenir) | yok | cudnn.benchmark algoritma seçimi/derleme ölçüm dışında kalır — airbench köprüsüyle aynı ilke | Süre ölçümü adil; doğruluk etkilenmez (ölçülen koşum aynı başlangıç durumu + RNG'den) |
| **B1-8** | `torch.compile` isteğe bağlı (`--derle`) | yok | K3 derleme kararı BÜTÜN kollara aynı uygulanır | Yalnız süre |

## 3. Protokol farkları (B1'i güçlendirmeyen; beyan edilir)
| # | Fark | Neden | Etki |
|---|---|---|---|
| F1 | Eğitim 45k (train − 5k val), seçim/raporlama val'de; test kilitli (K5'te `--egitim-kumesi split`, birincil) | prompt §5.3 | Literatür çıpası (77.54) 50k + test → %10 az veri, 0.5–1.5 pt düşüş beklenir (K3-PLAN §3) |
| F2 | LR düşüşü epoch 60/120/160 başında (yazarın PyTorch ≥1.4 satırı). Yazar dönemi kodu (PyTorch 0.4, `scheduler.step(epoch)`) 61/121/161'de düşürür | torch 2.11; yazarın kendi yorumu | Bir epoch kayma; ihmal edilebilir (test J5 farkın yalnız bu 3 epoch'ta olduğunu gösterir) |
| F3 | torch 2.11 varsayılan başlatma: BN ağırlığı 1 (yazarın README'deki PyTorch 0.4.0'ında, PyTorch <1.2 davranışı: BN ağırlığı U(0,1)); konv/linear aynı dağılım (kaiming_uniform a=√5 ≡ U(±1/√fan_in)) | sürüm | Küçük; yön belirsiz |
| F4 | Seed `torch.manual_seed` + cihaz üreteci (augmentation); Cutout yazarda numpy RNG (tohumlanmaz) | R5 seed bağlılığı | Dağılım aynı |
| F5 | Her seed ayrı süreç; epoch-içi değerlendirme yalnız `--bolum val` uzun kipte progress için (yazar her epoch test'i loglar) — test koşumunda ara değerlendirme YOK | test kilidi hijyeni | Yok |
| F6 | Cutout varsayılan KAPALI (`--cutout 0`); çıpa 77.54 cutout'suz. `--cutout 8` → çıpa 78.04 | birincil çıpa ile birebir | Yazarın varsayılanı da kapalı (`--cutout` bayrağı) |

**Kısaltma YOK:** uzun kip 200 epoch, batch 128. `--epoch-sayisi`/`--batch` yalnız duman/CPU testi içindir ve
`metrics.kisaltilmis=1` yazar; beklenti dosyası aşama 3'te `kisaltilmis ∈ [0,0]` ve `epoch_hyp = 200` ister.

## 4. Süre tanımı (rakip_kos.py ile aynı)
CUDA event; zamanlanan bölge = eğitim adımları (cihazda shuffle + GPU augmentation + ileri/geri/SGD) + final değerlendirme.
Epoch-içi değerlendirme (uzun kip progress) HARİÇ; ısınma/kalibrasyon ölçümden önce. Ölçüm öncesi `nvidia-smi
--query-compute-apps` (kendi PID hariç) ve sonrası `termal_denetim.denetle` → `sure_gecerli` (aynı mantık, aynı fonksiyonlar:
`rakip_kos.gpu_baska_surecler`, `scripts/termal_denetim.py`). CPU yolunda `sure_gecerli=0`. Uzun kipte süre ölçülür ama
`sure_rapor_disi=1` (yalnız doğruluk raporlanır).

## 5. Sabit-saniye (B1@T_k) prosedürü
1. Isınma (B1-7). 2. Kalibrasyon: aynı model nesnesiyle `--kalibrasyon-adim 50` adım, gerçek döngü kodu (denetim senkronları
dahil), CUDA event → t̂; bir değerlendirme geçişi → t_eval. 3. N = ⌊(T_k − t_eval)/t̂⌋ (`planla_adim`; N<1 → rc=6).
4. Model başlangıç durumuna, optimizatör/GradScaler/RNG sıfırlanır; çizelge N'e ölçeklenir (B1-6). 5. Her `--kontrol-her 10`
adımda CUDA-event birikimi okunur; ≥ T_k − t_eval ise kesilir (`butce_kesildi=1`). 6. Final değerlendirme zamanlanan
bölgede; `egitim_sure_sn`, `butce_kullanim = sure/T_k`, `t_eval_olculen_sn` yazılır. T_k = aynı makinede B0_ab9k'nın
geçerli sürelerinin medyanı (`--t-kaynak` ile meta'ya yazılır; K3-PLAN §3).

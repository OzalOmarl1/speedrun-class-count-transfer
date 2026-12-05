# airbench CIFAR-K portu — değişiklik gerekçeleri (B0 = naif port)

**Kaynak:** `rakip/cifar10-airbench@4c1b6d1e3889b037efadcfd5c0ea65b246592362` (MIT, © 2024 Keller Jordan). Rakip dizinine
yazılmadı (R2). Portlar **elle düzenlenmedi**: `_port_uret.py` rakip dosyalara tam-dize değiştirmeleri (beklenen eşleşme sayısı
denetlenerek) uygular ve hem portu hem `.diff`'i üretir. Yeniden üretim / denetim:
```bash
"$PY" varyantlar/ortak/_port_uret.py            # portları + .diff'leri yazar
"$PY" varyantlar/ortak/_port_uret.py --denetle  # mevcut portlar üreticiyle aynı mı (rc=1 → elle değişmiş)
```
Testler (`scripts/testler/`, SONUC.md): **A** aynı ağırlık+girdi → rakiple bit-bit aynı çıktı (5 betik, train/eval, TTA 0/1/2,
Muon adımı); **E** override yoksa hyp = rakip; **G** değişmemesi gereken her sınıf/fonksiyonun AST'si rakiple aynı ve portlar
üretici çıktısıyla bayt-bayt aynı.

## İlke
Model, optimizatör, lr/wd parametrizasyonu, çizelge, augmentation, whitening başlangıcı, lookahead, TTA ve zamanlanan bölgeler
**değişmez**. Değişen yalnız: (a) sınıf sayısı, (b) verinin nereden okunduğu ve hangi kümede değerlendirildiği, (c) cihazın açıkça
verilmesi/CPU testi, (d) köprünün sonuçları okuyabilmesi, (e) muon'un sabit yazılı hiperparametrelerinin override edilebilir sözlüğe
taşınması (değerler aynı). Eklenen satırlar ASCII'dir (muon'un modül düzeyindeki `open(sys.argv[0])` sistem kodlamasıyla okur).

## Değişiklik kataloğu

| Kod | Nerede | Rakip | Port | Gerekçe | Davranış etkisi (override yokken) |
|---|---|---|---|---|---|
| P0 | importlar | — | `import port_ortak as _po` | Paylaşılan çalışma zamanı (aşağıdaki çağrılar) | yok |
| P1 | `CifarLoader.__init__` / `InfiniteCifarLoader.__init__` | `torchvision.datasets.CIFAR10(download=True)` → `cifar10/{train,test}.pt` → `torch.load(map_location=cuda)` | `data = _po.veri_al(train)` | WS veri sözleşmesi (`data/hazir/<veri>/{train,test}.pt`, aynı uint8 NHWC biçim) + `data/splits/<veri>_val.json`; `train=False` → `AYAR['bolum']` ('val' = train'den ayrılan val, 'test' = resmî test). İndirme yok (V1: veri-hazirlayici indirir). | CIFAR-10'da içerik aynı; CIFAR-100'de eğitim = train_idx (artan sıra) → whitening'in "ilk 5000" görüntüsü val içermez (test C). |
| P2 | loader `self.normalize` | `T.Normalize(CIFAR_MEAN, CIFAR_STD)` (CIFAR-10 sabitleri) | `T.Normalize(*_po.norm_istat(CIFAR_MEAN, CIFAR_STD))` | `norm='kaynak'` → rakip sabitleri **aynen** (CIFAR-10 varsayılanı, bit-bit); `norm='egitim'` → kanal ort./std yalnız eğitim alt kümesinden (CIFAR-10 dışı varsayılan; V5). | CIFAR-10: yok. Diğer: protokol farkı #10 (KURULUM.md). |
| P3 | `make_net` / `CifarNet.__init__` çıkış katmanı; ısınma dalındaki `torch.randint(0, 10, …)` | `10` | `_po.num_classes()` | **B0'ın tanımı:** yalnız çıkış K sınıf. K veri dosyasından okunur ve `VERI_K` ile denetlenir. | K=10'da aynı (test A). |
| P4 | `.cuda()` / `map_location='cuda'` / maske tensörleri | `.cuda()` | `.to(_po.cihaz())` | Cihaz AÇIKÇA verilir; `cuda` istenip yoksa hata (sessiz CPU düşüşü YOK). CPU birim testleri için. | GPU'da aynı. |
| P5 | zamanlayıcı | `torch.cuda.Event(enable_timing=True)`, `torch.cuda.synchronize()` | `_po.Olay(...)`, `_po.senkron()` | GPU'da birebir aynı çağrılar; CPU'da perf_counter (süre geçersiz sayılır, `sure_gecerli=0`). Zamanlanan bölgeler değişmez. | GPU'da yok. |
| P6 | `main()` sonu | `return tta_val_acc` | `_po.kaydet(locals()); return tta_val_acc` | Köprü model/değerlendirme yükleyicisi/süre/adım sayısını okur (preds, alt-grup, FLOP). Dönüş değeri aynı. | yok |
| P7 | derleme | `@torch.compile`; `model.compile(max-autotune)`; `torch.compile(..., max-autotune)`; `model._orig_mod[0]` | `@_po.derle_gec`; `if _po.AYAR['derle']: …`; `_po.ham(model)[0]` | Windows'ta Triton yoksa derleme kırılır; derleme anlamı değiştirmez, yalnız süre. `ham()` derlenmemiş modelde modelin kendisini döndürür. Varsayılan KAPALI; `--derle` ile açılır (K3 kararı; bütün kollar aynı ayarla). | Derleme kapalıyken yalnız süre (doğruluk aynı). |
| P8 | **yalnız muon**: `hyp` sözlüğü; `main()` sabitleri; `CifarNet` genişlikleri; `ConvGroup` BN momentumu; `F.cross_entropy` LS; `evaluate` TTA; `CifarLoader(aug=…)` | sabit literaller (2000, 0.053, 0.67, 2e-6·B, 8, 3, 0.85, 0.24, 0.6, 0.2, flip/translate 2, 64/256/256, BN 0.6, tta 2) | `hyp['opt'/'aug'/'net'][…]` | Override (K4 varyantları, B2 HPO) tek sözlükten; legacy/faster'da `hyp` zaten var. Değerler rakip kaynağından AST ile doğrulanır (test E). `wd = hyp['opt']['weight_decay'] * batch_size` rakibin `2e-6 * batch_size` formülüdür (batch değişince wd rakipteki gibi ölçeklenir). | yok (test A + E) |

## Dosya başına özet (`<port>.py.diff`)

| Port | Rakip dosya | Satır (+/−) | Kullanılan değişiklikler |
|---|---|---|---|
| `airbench94.py` | `legacy/airbench94.py` | +17 / −17 | P0 P1 P2 P3(×2) P4 P5(event ×2, sync ×3) P6 |
| `airbench95.py` | `legacy/airbench95.py` | +17 / −17 | airbench94 ile aynı değişiklik kümesi (diff gövdesi özdeş) |
| `airbench96.py` | `legacy/airbench96.py` | +17 / −17 | airbench94 ile aynı değişiklik kümesi |
| `airbench94_muon.py` | `airbench94_muon.py` | +63 / −31 | P0 P7(NS dekoratörü, `model.compile`) P8(hyp bloğu +33 satır, main/CifarNet/ConvGroup) P1 P2 P3(×2) P4 P5(event ×2, sync ×1) P6 |
| `airbench96_faster.py` | `airbench96_faster.py` | +26 / −25 | P0 P1 P2 P4(subset_mask, mask ×2, net) P3(×1; rakipte ısınma dalı yok) P5(event ×2, sync ×4) P7(`_orig_mod` ×2, 3× compile) P6 |

(+/− sayıları başlık yorumunu ve boş satırları içerir; `_port_uret.py` çıktısı.)

## Değiştirilmeyenler (bilerek) — rakip davranışı korunur
- airbench96_faster'daki `whiten_bias_epochs` dondurmasının hiç tetiklenmemesi (`rakip/KURULUM.md` §6-K1).
- legacy betiklerin `__main__` bloğu (25 koşum, ısınma yorum satırı) — köprü kullanmaz; port doğrudan koşturulursa rakip gibi davranır.
- Epoch-içi her epoch sonunda değerlendirme kümesinde TTA'sız doğruluk hesaplanır (rakip; zaman dışı). `bolum='val'` iken bu val'dir;
  `bolum='test'` yalnız kilit açıkken (CIFAR-10 hariç) mümkündür.
- `infer()` 32×32 sabit kırpma ve 2000'lik değerlendirme parçaları (bütün hedef veriler 32×32).

## Çalışma zamanı (`port_ortak.AYAR`) — köprü doldurur
`veri, bolum, egitim_kumesi, veri_kok, split_yolu, cihaz, norm, derle, num_classes, isinma_rastgele_etiket`. Isınma koşusunda
eğitim etiketleri ayrı bir üreteçle rastgeleleştirilir (airbench'in "dummy data" ısınması; faster'da rakipte ısınma dalı olmadığı için
bütün betiklerde aynı mekanizma). Veri okuma/denetim: `veri_sozlesmesi.py` (B1 ResNet-18 de aynı okuyucuyu kullanacak).

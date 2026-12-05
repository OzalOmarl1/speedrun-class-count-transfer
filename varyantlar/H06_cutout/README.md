# H06_cutout — eğitim augmentation'ına kare cutout

**Ebeveynden farkı (tek cümle):** `varyantlar/ortak/airbench94.py` (B0_ab94) ile aynı; yalnız eğitim yükleyicisine rakip
`legacy/airbench96.py`'deki `make_random_square_masks` + `batch_cutout` (birebir, AST-aynı) ve `CifarLoader.__iter__` cutout dalı
eklenir; kenar `hyp['aug']['cutout']` (varsayılan 0 = yok = ebeveyn).

## Üretim (elle düzenlenmez)
```bash
"$PY" varyantlar/_varyant_uret.py            # airbench94_cutout.py + .diff (ebeveyn porta karşı) yazar
"$PY" varyantlar/_varyant_uret.py --denetle
```
Fonksiyon metni üretim anında pinli rakip dosyadan (`rakip/cifar10-airbench@4c1b6d1e:legacy/airbench96.py`) AST satır aralığıyla okunur.

| Kod | Nerede | Ebeveyn | Varyant | Override yokken |
|---|---|---|---|---|
| V06a | `hyp['aug']` | `flip, translate` | + `'cutout': 0` | yok (birleştirici bilinmeyen anahtarı reddeder) |
| V06b | modül düzeyi | — | `make_random_square_masks`, `batch_cutout` (airbench96 birebir) | çağrılmaz |
| V06c | `CifarLoader.__init__` assert | `['flip', 'translate']` | `+ 'cutout'` (airbench96 ile aynı) | yok |
| V06d | `CifarLoader.__iter__` | — | epoch çevirmesinden sonra `if aug.get('cutout', 0) > 0: images = batch_cutout(...)` (airbench96 ile aynı yer) | 0/anahtarsız → RNG tüketimi dahil aynı batch'ler (test I) |

Cutout yalnız eğitim yükleyicisinde: değerlendirme yükleyicisi `aug` almaz ve `infer()` `__iter__` kullanmaz; whitening başlangıcı
`normalize(images[:5000])` ile cutout'suz (airbench96 ile aynı). Kare tamamen görüntü içinde (köşe ∈ [0, 32−s]). `cutout: null`
desteklenmez (airbench96 kodu `None > 0` → TypeError; sessiz değil). AST denetimi: ebeveynden yalnız `hyp`, `CifarLoader` ve eklenen iki fonksiyon farklı.

## Koşma
```
"$PY" WS/scripts/rakip_kos.py --betik airbench94 --varyant varyantlar/H06_cutout/airbench94_cutout.py \
   --veri cifar100 --bolum val --seed <s> --cihaz cuda --isinma --isinma-epoch 1 --norm kaynak \
   --hyp-json '{"aug":{"flip":true,"translate":2,"cutout":<s_px>}}' --cikti {RUN_DIR}
```
Varyant adları: `H06_cut4`, `H06_cut8`, `H06_cut12`.

## Testler (`scripts/testler/test_port.py`, CPU)
`I_Varyantlar.test_varyant_h06_cutout0_ve_anahtarsiz_ebeveynle_ayni_batchler`, `test_varyant_h06_kare_maske_sxs`,
`test_varyant_h06_yalniz_egitim_batchleri`, `test_varyant_dosyalari_uretici_ciktisi_ve_yapisal`; köprü: `F_KopruMiniKosum.test_f10_varyant_kopru_esdegerlik_ve_cutout`.

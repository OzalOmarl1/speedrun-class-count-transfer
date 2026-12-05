# H05_headlr — son-katman (head) öğrenme oranı çarpanı

**Ebeveynden farkı (tek cümle):** `varyantlar/ortak/airbench94.py` (B0_ab94) ile aynı; yalnız head ağırlığı (`model[7].weight`,
`nn.Linear(256, K, bias=False)`) üçüncü bir SGD param grubuna alınır: `lr_head = m·lr`, `weight_decay_head = wd/(m·lr)`
(adım başına ayrık bozunum `lr·wd` ebeveynle aynı), `m = hyp['opt']['head_lr_mult']` (varsayılan 1.0 = ebeveyn).

## Üretim (elle düzenlenmez)
```bash
"$PY" varyantlar/_varyant_uret.py            # airbench94_headlr.py + .diff (ebeveyn porta karşı) yazar
"$PY" varyantlar/_varyant_uret.py --denetle  # dosyalar üreticiyle aynı mı (rc=1 → elle değişmiş)
```

| Kod | Nerede | Ebeveyn | Varyant | Override yokken |
|---|---|---|---|---|
| V05a | `hyp['opt']` | — | `'head_lr_mult': 1.0` | yok (köprünün `--hyp-json` birleştiricisi bilinmeyen anahtarı reddettiği için anahtar tabanda olmalı) |
| V05b | `main()` param grupları | 2 grup (norm bias / diğer) | 3 grup: norm bias / diğer − head / head (`lr·m`, `wd/(lr·m)`) | m=1.0 → aynı lr ve wd; CPU'da bit-bit aynı (test I) |

Değişmeyenler: model, LambdaLR çizelgesi (bütün gruplara aynı çarpan), lookahead, augmentation, TTA, zamanlanan bölgeler,
`net.scaling_factor` (kart: o düğme gövdeyi de ölçekler). AST denetimi: ebeveynden yalnız `hyp` ve `main` farklı.

## Koşma
```
"$PY" WS/scripts/rakip_kos.py --betik airbench94 --varyant varyantlar/H05_headlr/airbench94_headlr.py \
   --veri cifar100 --bolum val --seed <s> --cihaz cuda --isinma --isinma-epoch 1 --norm kaynak \
   --hyp-json '{"opt":{"head_lr_mult":<m>}}' --cikti {RUN_DIR}
```
Varyant adları: `H05_hl0p25`, `H05_hl0p5`, `H05_hl2`, `H05_hl4`, `H05_hl10`. Köprü `metrics.json`'a `varyant_dosya` + `varyant_sha256`,
`meta.json`'a `port` (= bu dosya), `ebeveyn_port` + sha256 yazar.

## Testler (`scripts/testler/test_port.py`, CPU)
`I_Varyantlar.test_varyant_h05_carpan1_ebeveynle_bit_bit_ayni`, `test_varyant_h05_head_grubu_lr_dogru`,
`test_varyant_dosyalari_uretici_ciktisi_ve_yapisal`; köprü: `F_KopruMiniKosum.test_f9_varyant_h05_kopru_sema_ve_iz`,
`test_f10_varyant_kopru_esdegerlik_ve_cutout`. Not: bit-bit eşdeğerlik CPU (tek-tensör SGD yolu) için sınanır; GPU'da SGD `foreach`
yolu grup başına çalışır (eleman-bazlı aynı işlemler) — GPU eşdeğerliği koşturulmadan iddia edilmez.

# B2_birlesik — H05 (head lr çarpanı) + H06 (kare cutout) TEK portta (B2 arama sürücüsünün varyantı)

**Ebeveynden farkı (tek cümle):** `varyantlar/ortak/airbench94.py` (B0_ab94) ile aynı; yalnız H05'in (`opt.head_lr_mult`,
head ağırlığı üçüncü SGD grubunda `lr·m`, `wd/(lr·m)`) ve H06'nın (`aug.cutout`, airbench96 kare cutout yalnız eğitim
yükleyicisinde) değişiklikleri AYNEN birlikte uygulanır; varsayılanlar `head_lr_mult=1.0`, `cutout=0` = ebeveyn.

Kullanan: `scripts/b2_tpe.py` (`VARSAYILAN_VARYANT = "varyantlar/B2_birlesik/airbench94_b2.py"`; `hyp_kur` bu dosyanın
`opt.head_lr_mult` ve `aug.cutout` anahtarlarını yazar). Bu dosya yokken gerçek kip rc=2 ile duruyordu (rakip/B2-KURULUM.md §6-1).
Kart (H) değil, kol (B2) altyapısıdır: yeni hipotez/ölçüm yok, kendi başına koşum kuyruğu yok.

## Üretim (elle düzenlenmez)
```bash
"$PY" varyantlar/_varyant_uret.py            # H05, H06 ve bu dosya (+ .diff, ebeveyn porta karşı) yazılır
"$PY" varyantlar/_varyant_uret.py --denetle  # üçü de AYNI olmalı (rc=1 → elle değişmiş)
```
Üretim = `H05` değişiklik listesi + `h06()` listesi, aynı ebeveyne sırayla (her eşleşme sayısı yeniden denetlenir; iki küme
ayrık bölgelere dokunur). Satır sonu ebeveynle aynı (CRLF); `.diff` LF.

| Kod | Kaynak | Nerede | Varsayılan |
|---|---|---|---|
| V05a/V05b | H05 | `hyp['opt']['head_lr_mult']`; `main()` 3 param grubu | 1.0 → ebeveynle aynı lr/wd |
| V06a–V06d | H06 | `hyp['aug']['cutout']`; `make_random_square_masks`, `batch_cutout` (airbench96 birebir); `CifarLoader` | 0 → RNG tüketimi dahil aynı batch'ler |

AST: ebeveynden yalnız `hyp`, `main` (= H05'inki), `CifarLoader` (= H06'nınki) ve iki eklenen fonksiyon farklı.

## Koşma (b2_tpe.py bunu kendisi kurar; elle örnek)
```
"$PY" WS/scripts/rakip_kos.py --betik airbench94 --varyant varyantlar/B2_birlesik/airbench94_b2.py \
   --veri cifar100 --bolum val --seed <s> --cihaz cuda --isinma --isinma-epoch 1 --norm kaynak \
   --hyp-json sonuclar/b2/<calisma>/hyp/<ozet>.json --cikti {RUN_DIR}
```

## Testler (`scripts/testler/test_b2_varyant.py`, CPU, köprü mini koşumları 14 adım)
`K1` üretici denetimi + AST/yapı; `K2` köprü: varsayılanlarda ebeveynle bit-bit aynı logit, `head_lr_mult=4` farklı,
`cutout=8` farklı; `K3` `b2_tpe.py` gerçek kip ön denetimi (komut satırı kurulumu, `calis` çalıştırılmadan) rc=2 değil,
`hyp_kur` anahtarları bu varyantta birleşir (ebeveynde KeyError). Sonuç: `scripts/testler/SONUC_B2V.md`.
Not (H05 README ile aynı): bit-bit eşdeğerlik CPU için sınanır; GPU eşdeğerliği koşturulmadan iddia edilmez.

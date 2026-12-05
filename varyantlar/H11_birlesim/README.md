# H11_birlesim — birleşim kartı H11'in aday hyp'leri (yeni kod/yama YOK)

**Ebeveynden farkı (tek cümle):** ebeveyn `H05_hl10` (aday C) ile aynı varyant dosyası
(`varyantlar/H05_headlr/airbench94_headlr.py`, sha `ceb3ce53…`); yalnız `--hyp-json` değişir: B = C + {`opt.lr` 23.0, `opt.batch_size` 512},
A = B + {`net.widths` 128/512/512}; her aday her G = {26.21, 52.42, 104.84} s'de `opt.train_epochs` Φ_T ortak doldurucudan.

- `hyp/H11_<aday>_<g05|g1|g2>.json` — kuyruktaki `--hyp-json` ile **birebir aynı** içerik. Kaynak: `scripts/r_hyp_uret.py::r_hyp("cifar100", aday, T=G)`
  (R'nin tek kaynağı; elle yazılmadı). Üretim/denetim: `"$PY" scripts/k4_kuyruk_uret.py tur4-hyp [--kuru]` (farklı dosya ezilmez).
- A@½T (`H11_A_g05`): 169 adım < min_adim 261 → Ş6 muafiyeti: satırın `--kural`'ında `min_adim` anahtarı YOK (R `min_adim.kural = None`).

## Nasıl koşulur (kuyruk satırının komutu; elle koşma — kuyruk şef tarafından başlatılır)
```
"$PY" WS/scripts/rakip_kos.py --betik airbench94 --varyant varyantlar/H05_headlr/airbench94_headlr.py \
   --veri cifar100 --bolum val --seed <s> --cihaz cuda --isinma --isinma-epoch 1 --isinma-birak --norm kaynak \
   --hyp-json "$(cat varyantlar/H11_birlesim/hyp/H11_B_g1.json)" --cikti {RUN_DIR}
```
Kuyruklar: `kuyruk/k4-tur4-duman.jsonl` (4), `kuyruk/k4-tur4.jsonl` (a2 6 + a3 135). Kart: `hipotezler/H11.md`; plan: `hipotezler/TUR4-PLAN.md`.

# `archive/` — zipped bulk records

Each ZIP keeps the original repository paths. Extract it **into the repository root**.

| File | Contents | Restores |
|---|---|---|
| `kosum_ozetleri.zip` | per-run `config.json`, `meta.json`, `metrics.json`, `.done` and thermal audit of every run | `kosum_ozetleri/` |
| `sonuclar_b2_trials.zip` | per-trial configurations of the four B2 searches | `sonuclar/b2/*/hyp/` |
| `sonuclar_mekanizma_raw.zip` | raw per-step, per-class and training-curve logs of the head-mechanism measurement | `sonuclar/mekanizma/olcum_{adim,sinif,egri}.csv` |

```bash
unzip archive/kosum_ozetleri.zip
unzip archive/sonuclar_b2_trials.zip
unzip archive/sonuclar_mekanizma_raw.zip
```

Windows PowerShell: `Expand-Archive archive\kosum_ozetleri.zip -DestinationPath .`

None of the zipped files is covered by a seal. SHA-256 checksums of the archives: `SHA256SUMS.txt`.

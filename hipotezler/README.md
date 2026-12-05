# `hipotezler/` — preregistration and hypothesis cards

The documents in this folder were written **before** the runs they describe. They are kept in their original language (Turkish) and unchanged, because the preregistration is covered by SHA-256 seals.

## Preregistration

| File | Contents |
|---|---|
| `ON-KAYIT-TASLAK.md` | main preregistration (hypotheses H<sub>P1</sub>–H<sub>P9</sub>, decision rule, seeds, B2 budget, analysis plan) **plus** the append-only §10-26 log of post-seal deviations. The sealed version without the log is `sonuclar/muhur/ON-KAYIT-MUHURLU.md`. |
| `EK-ONKAYIT-IN32-200.md` | supplementary preregistration of the ImageNet32 class-count sweep (H<sub>E1</sub>–H<sub>E6</sub>), sealed in `sonuclar/muhur/EK-MUHUR-IN32.txt` |
| `EK-IN32-200-HAZIRLIK.md` | preparation notes of the supplementary preregistration |

## Single-variable hypothesis cards (Phase 4, CIFAR-100 validation only)

Each card names the parent variant, the single changed factor, the mechanism, the expected effect, a "too good to be true" threshold, the budget and the kill rule. The *Sonuç* (result) section at the end was filled in after the runs without editing the card above it.

| Card | Component | Decision |
|---|---|---|
| H01 | normalization statistics (control card) | not run: canceled to free budget for H05b; normalization stays at the recipe value |
| H02 | label smoothing | rejected: transfers as is |
| H03, H03b | epochs (absolute / relative error scale) | supported on the absolute scale, rejected on the relative scale |
| H04 | network width | supported |
| H05, H05b | head learning-rate multiplier `m`; `m > 10` | `m = 10` supported; larger `m` brings no gain |
| H06 | cutout | rejected: transfers as is |
| H07, H07b | TTA allocation (H07 was closed before running and replaced by H07b) | rejected: transfers as is |
| H10 | interaction of label smoothing and budget (conditional card) | retired: its triggers did not occur (no file) |
| H08 | global learning rate | supported |
| H09 | batch size | supported |
| H11 | combination of the supported drivers → candidate rule | candidate B selected and sealed as R |

Results of all cards: [`docs/RESULTS.md`](../docs/RESULTS.md#2-component-cards-phase-4).

## Planning documents

`SIRALAMA.md` (card ranking), `ON-KAYIT-ONERILERI-K35.md`, `ON-KAYIT-ONERILERI-TUR2.md` (proposals), `TUR1-ONAY.md`, `TUR2-PLAN.md`, `TUR4-PLAN.md` (round approvals and plans).

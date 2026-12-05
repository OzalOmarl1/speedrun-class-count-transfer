# `scripts/` — experiment code

All experiment code. File names are in Turkish (see the glossary in the [main README](../README.md#glossary-turkish--english)); files marked 🔒 are covered by a SHA-256 seal and must not be edited.

## Data preparation

| File | Purpose |
|---|---|
| `veri_indir_imagenet32.sh` | downloads the official ImageNet32 archives |
| `veri_hazirla_cifar.py` | converts the md5-checked CIFAR-10/100 archives into the shared data format |
| `veri_hazirla_tinyimagenet.py` | Tiny-ImageNet-200 → 32×32 (Tiny-ImageNet32) |
| `veri_hazirla_imagenet32.py` | ImageNet32 → ImageNet-100 class subset (`imagenet32_100`) |
| `veri_ortak.py` | shared helpers; stratified, seeded validation splits (seed 20261012) |
| `veri_split_alt.py` | calibration split: stratified subset of the training indices, validation indices kept |
| `veri_denetim.py`, `veri_sizinti.py` | data audit and train–test leakage (near-duplicate) check |
| `veri_manifest_uret.py` | writes the data manifest from the script outputs |

## Rule, budget filler and baselines

| File | Purpose |
|---|---|
| `butce_doldurucu.py` 🔒 | budget layer `Φ_T`: computes the epoch count that fills the time budget; shared by all arms |
| `r_hyp_uret.py` 🔒 | generates the configuration of the rule `R = Ψ_K ∘ Φ_T` for a dataset |
| `n_dev_say.py` 🔒 | mechanical counter of the development budget `N_dev` (sets the B2 search budget) |
| `rakip_kos.py` 🔒 | B0 runner and metric bridge for the airbench CIFAR-K ports (test lock, timing, metrics) |
| `b1_kos.py` | B1 (ResNet-18) metric bridge |
| `b2_tpe.py` 🔒 | B2 search driver (Optuna multivariate TPE) |
| `b2_tpe_bellek_kopru.py`, `b2_dondur_kanonik.py` | out-of-seal bridges for memory eligibility and freezing (sealed files left unchanged) |
| `b2_aktarim.py` 🔒 | carries the frozen B2 configuration to another budget or target (B2-transfer) |

## Queues, analyses and statistics

| File | Purpose |
|---|---|
| `k3_kuyruk_uret.py`, `k4_kuyruk_uret.py`, `k5_kuyruk_uret.py` | generate the Phase 3/4/5 run queues and the expectation files written before the runs |
| `k3_kal_teshis_uret.py`, `kal_teshis_analiz.py` | Phase 3 calibration diagnosis |
| `hata_kirilim.py` | error analysis of the naive port (Phase 3.5) |
| `tahlil_tur1.py`, `tahlil_tur23.py`, `tahlil_tur4.py` | Phase 4 round analyses of the hypothesis cards (validation only) |
| `k5_tahlil.py` | final analysis of the primary family H<sub>P1</sub>–H<sub>P9</sub> (test, run once) |
| `istatistik.py` 🔒 | paired t-test, Wilcoxon, bootstrap CI, Holm correction (NumPy only) |
| `pareto.py` 🔒 | time–accuracy area `A(R, B2)` |
| `guc_hesabi.py` 🔒 | power analysis for n = 40 |
| `k6_*.py` | post-analysis tables for the paper (configurations, experiment log, FLOPs, card decisions, error breakdown) |

## Seals

| File | Purpose |
|---|---|
| `muhur.py` 🔒 | creates and verifies the main seal (`sonuclar/muhur/MUHUR.txt`) |
| `ek_muhur.py` | seal tool of the supplementary preregistration (`sonuclar/muhur/EK-MUHUR-IN32.txt`) |

## Class-count sweep (`ek_*`, supplementary preregistration)

`ek_veri_hazirla_imagenet32_ek.py`, `ek_veri_kayit.py`, `ek_veri_manifest_in32.py` (data); `ek_kalibrasyon.py` (timing calibration); `ek_r_hyp_uret.py`, `ek_rakip_kos.py` (entry points to the sealed rule and runner); `ek_k5_kuyruk_uret.py`, `ek_devam_kos.py` (final queues, resuming interrupted queues); `ek_suretekrar.py`, `ek_hiz_kapisi.py`, `ek_hiz_sonda.py`, `ek_sure_ozet.py` (timing reruns, GPU speed gate and probe, timing summary); `ek_tahlil_in32.py` (final analysis, written before the runs and sealed).

## Mechanism measurement and thermal check

| File | Purpose |
|---|---|
| `mek_head_olcum.py`, `mek_p2_denetim.py` | post hoc head-mechanism measurement and its prediction audit (training/validation data only) |
| `termal_denetim.py` | checks whether the thermal watchdog paused the machine during a run |

## Subfolders

* `sablonlar/` — templates used by the queue generators.
* `testler/` — unit tests. Run them on the CPU with `python scripts/testler/calistir.py`; the result is written to `testler/SONUC.md`.

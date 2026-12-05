<div align="center">

# A Preregistered Rule Scaled by the Number of Classes

**Adapting CIFAR-10 Speedrun Recipes to New Datasets under Short Budgets**

**Ozal OMARLI** [![ORCID](https://img.shields.io/badge/ORCID-0009--0009--4351--6481-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-4351-6481) &nbsp;·&nbsp; **Ilker YONCACI** [![ORCID](https://img.shields.io/badge/ORCID-0009--0005--4263--9632-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-4263-9632)

Ostim Technical University, Ankara, Türkiye

[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![NumPy 2.4](https://img.shields.io/badge/NumPy-2.4-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Optuna 4.9](https://img.shields.io/badge/Optuna-4.9-1F5DA8)](https://optuna.org/)
[![GPU](https://img.shields.io/badge/GPU-RTX%204050%20Laptop%206%20GB-76B900?logo=nvidia&logoColor=white)](#environment)
[![Preregistered](https://img.shields.io/badge/study-preregistered-blueviolet)](sonuclar/muhur/ON-KAYIT-MUHURLU.md)
[![Sealed](https://img.shields.io/badge/seal-SHA--256-6f42c1)](#preregistration-and-seals)
[![Runs](https://img.shields.io/badge/runs-2808%20%7C%2093.36%20GPU--h-lightgrey)](docs/RESULTS.md#experiment-log)
[![Tests](https://img.shields.io/badge/tests-unittest-0A9EDC?logo=python&logoColor=white)](scripts/testler/)
[![Data](https://img.shields.io/badge/data-CIFAR--100%20%7C%20Tiny--ImageNet32%20%7C%20ImageNet32-lightgrey)](#data)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

</div>

---

## Overview

Speedrun recipes such as [airbench94](https://github.com/KellerJordan/cifar10-airbench) train a CIFAR-10 classifier in seconds, but they are tuned for a single dataset. This repository contains the code, preregistration, sealed decision files and results of a study on how such a recipe should be adapted, under a similarly short budget, to a dataset with a different number of classes `K`.

The proposed rule `R(K, T)` has two layers:

* **Budget layer `Φ_T`** (no free coefficients): derives the epoch count of airbench94 from the time budget `T` with a calibrated linear timing model.
* **Data layer `Ψ_K`**: scales three settings with `K`: the head learning-rate multiplier (`m = K/10`, with a stability cap), the global learning rate, and the batch size.

All coefficients were set on the **CIFAR-100 validation split only**, and nine hypotheses were sealed with a SHA-256 digest **before the test sets were opened**. The rule is compared with:

| Arm | Description |
|---|---|
| **B0** | Naive port: airbench94 with only the output layer resized to `K` classes |
| **B1** | Compiled ResNet-18 (contextual baseline) |
| **B2** | Optuna TPE search with a tuning budget equal to the rule's development cost (497 evaluations), and **B2-transfer**, its CIFAR-100 solution carried over to the targets |
| **R** | The rule `R(K, T)`; it performs no search and no evaluation on the target |

## Results at a glance

All numbers: test accuracy, 40 paired seeds per arm (69 for the extreme-budget arms of H<sub>P5</sub>), single RTX 4050 Laptop GPU. The reference budget `T94` = 52.42 s is the median training time of the naive port (airbench94's 94% recipe, B0) on CIFAR-100 on this GPU. **pp** = percentage points.

### 1. CIFAR-100: the rule against the naive port and an equal-budget search

![CIFAR-100 time-accuracy curve](assets/figures/1_cifar100_time_accuracy.png)

At `T94`, the rule outperforms the naive port by **+2.63 pp** (72.87% vs. 70.24%). Averaged over the time–accuracy curve, it is **+0.38 pp** above the equal-budget TPE search. Most of this advantage arises at half the reference budget (**+1.32 pp**), where the search could not improve on its `T94` solution. At `T94` (+0.14 pp) and `2·T94` (−0.08 pp), the difference is below the preregistered practical margin of δ = 0.3 pp.

### 2. New datasets without any search on the target

![Test accuracy on the target datasets](assets/figures/2_target_datasets_accuracy.png)

Without any accuracy evaluation on the target, the rule outperforms the naive port by **+6.33 pp** on Tiny-ImageNet32 (`K = 200`) and by **+0.84 pp** on ImageNet32-100. It outperforms the search transferred from CIFAR-100 by **+0.44 pp** on Tiny-ImageNet32 and does not differ from it on ImageNet32-100 (−0.10 pp, not significant).

### 3. Preregistered hypothesis tests

![Preregistered primary family](assets/figures/3_preregistered_primary_tests.png)

Seven of the nine preregistered tests were confirmed (single Holm family; decision rule: `p_Holm < 0.05`, difference ≥ δ, and lower bound of the 95% bootstrap CI > 0).

| Id | Comparison | Diff. [pp] | 95% CI [pp] | p<sub>Holm</sub> | Decision |
|---|---|---:|---|---:|---|
| H<sub>P1</sub> | R − B2, CIFAR-100, `T94` | +0.14 | [0.05, 0.23] | 0.012 | Significant, below margin |
| H<sub>P2</sub> | R − B0, CIFAR-100, `T94` | **+2.63** | [2.53, 2.73] | 4.4e−37 | ✅ Confirmed |
| H<sub>P3</sub> | R − B1, CIFAR-100, `T94` | **+26.62** | [25.98, 27.27] | 7.0e−44 | ✅ Confirmed |
| H<sub>P4</sub> | Area A(R, B2), CIFAR-100 | **+0.38** | [0.32, 0.45] | 3.8e−13 | ✅ Confirmed |
| H<sub>P5</sub> | Λ<sub>rel</sub>(½T) − Λ<sub>rel</sub>(2T) | **+7.39**<sup>†</sup> | [7.06, 7.70] | 1.4e−51 | ✅ Confirmed |
| H<sub>P6</sub> | R − B0, Tiny-ImageNet32 | **+6.33** | [6.20, 6.45] | 1.0e−47 | ✅ Confirmed |
| H<sub>P7</sub> | R − B0, ImageNet32-100 | **+0.84** | [0.68, 1.00] | 7.2e−12 | ✅ Confirmed |
| H<sub>P8</sub> | R − B2-transfer, Tiny-ImageNet32 | **+0.44** | [0.34, 0.53] | 1.8e−10 | ✅ Confirmed |
| H<sub>P9</sub> | R − B2-transfer, ImageNet32-100 | −0.10 | [−0.22, 0.03] | 0.158 | ❌ Not supported |

<sup>†</sup> Relative-error scale [% points], δ<sub>rel</sub> = 0.98 % points.

### 4. Class-count sweep within ImageNet32

![ImageNet32 class-count sweep](assets/figures/4_class_count_sweep.png)

In a class-count sweep within ImageNet32 (`K ∈ {50, 100, 200}`, 500 training images per class), preregistered and sealed separately after the main test results were known, five of six tests were confirmed. The rule outperforms the transferred search by **+0.66 pp** at `K = 50` and **+0.52 pp** at `K = 200`, and does not differ from it at `K = 100`, the class count at which the search was tuned.

The share of the naive port's error that the search removes falls from **13.45%** at half to **6.06%** at twice the reference budget: **adaptation matters most when the budget is short.**

Full tables, the component analysis, the head-mechanism measurement and the experiment log: [`docs/RESULTS.md`](docs/RESULTS.md).

## Repository structure

```
assets/figures/      English result figures shown in this README and in docs/RESULTS.md
docs/                RESULTS.md (all tables and figures in English), topic card of the course project
scripts/             all experiment code: data preparation, budget filler Φ_T, rule, baselines,
                     queue generators, statistics, sealing; unit tests in scripts/testler/
varyantlar/          ported airbench94/95/96, rule variant, B2 search template, ResNet-18 baseline
araclar/             run wrapper and queue runner
hipotezler/          preregistered hypothesis cards (H01–H11) and the preregistration documents
sonuclar/            results: calibration, rule parameters, B2 studies, seals, final analyses
kuyruk/              the exact run queues (*.jsonl) and the expectation files written before the runs
makale_kanit/        evidence ledger (evidence.json), table and figure generators
rakip/               how the upstream baselines were installed and pinned
env/                 locked environment (requirements.lock) and setup notes
archive/             zipped bulk records: per-run summaries, B2 trial configs, raw mechanism logs
```

Every top-level folder has its own `README.md` in English. Folder, file and variable names are in Turkish because the experiments were run with these exact paths, and **the sealed files must stay byte-identical** for the SHA-256 seals to verify (see [Preregistration and seals](#preregistration-and-seals)). A glossary is given [below](#glossary-turkish--english).

## Archived records (`archive/`)

Bulky records are stored as ZIP files so that the repository stays small. Each ZIP keeps the original paths; extract it **into the repository root** to restore the original layout:

| File | Contents | Restores |
|---|---|---|
| `kosum_ozetleri.zip` | `config.json`, `meta.json`, `metrics.json`, `.done` and thermal audit of every run (11,222 files) | `kosum_ozetleri/` |
| `sonuclar_b2_trials.zip` | per-trial configurations of the four B2 searches (243 files) | `sonuclar/b2/*/hyp/` |
| `sonuclar_mekanizma_raw.zip` | raw per-step, per-class and curve logs of the head-mechanism measurement | `sonuclar/mekanizma/olcum_{adim,sinif,egri}.csv` |

```bash
cd <repo-root>
unzip archive/kosum_ozetleri.zip
unzip archive/sonuclar_b2_trials.zip
unzip archive/sonuclar_mekanizma_raw.zip
```

On Windows PowerShell: `Expand-Archive archive\kosum_ozetleri.zip -DestinationPath .` (repeat for the other two).

Prediction tensors, model weights and datasets are not included.

## Upstream code (not vendored)

| Baseline | Repository | Commit | License |
|---|---|---|---|
| airbench | [KellerJordan/cifar10-airbench](https://github.com/KellerJordan/cifar10-airbench) | `4c1b6d1e3889b037efadcfd5c0ea65b246592362` | MIT |
| Cutout / ResNet-18 | [uoguelph-mlrg/Cutout](https://github.com/uoguelph-mlrg/Cutout) | `287f934ea5fa00d4345c2cccecf3552e2b1c33e3` | ECL-2.0 |

```bash
git clone https://github.com/KellerJordan/cifar10-airbench rakip/cifar10-airbench
git -C rakip/cifar10-airbench checkout --detach 4c1b6d1e3889b037efadcfd5c0ea65b246592362
git clone https://github.com/uoguelph-mlrg/Cutout rakip/Cutout
git -C rakip/Cutout checkout --detach 287f934ea5fa00d4345c2cccecf3552e2b1c33e3
```

The ported files in `varyantlar/ortak/` keep the original MIT notice of airbench.

## Environment

| | |
|---|---|
| **Hardware** | single NVIDIA RTX 4050 Laptop GPU (6 GB), driver 617.42, Windows 11, "Balanced" power plan, CPU turbo off |
| **Software** | Python 3.11.17, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.4.6, Optuna 4.9.0, cuDNN 91900 |

```bash
uv venv env/.venv -p 3.11
uv pip install -r env/requirements.lock --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
python scripts/testler/calistir.py          # unit tests (CPU), writes scripts/testler/SONUC.md
```

Absolute timings are specific to this hardware. To reproduce on another machine, re-run the timing calibration first: the Phase 3 calibration queues (`kuyruk/k3-kal*.jsonl`) for the main program and `scripts/ek_kalibrasyon.py` for the sweep. The resulting tables go to `sonuclar/kalibrasyon/`.

## Reproduction

* **Tables and statistics only (no GPU needed):** extract `archive/kosum_ozetleri.zip`, then point the analysis scripts at `kosum_ozetleri/` (they read per-run `metrics.json` and `meta.json` files from a `runs/` directory). The paper's numbers come from `sonuclar/k5/aile.json` (main family), `sonuclar/ek_in32/aile.json` (sweep family) and `makale_kanit/evidence/evidence.json`. `makale_kanit/evidence/scripts/build_tables.py` and `makale_kanit/figures/scripts/*.py` regenerate the tables and the figure data.
* **Full pipeline:** prepare the data (see [Data](#data)), clone the upstream baselines, calibrate the timing model, and run the queues in `kuyruk/` with `araclar/kuyruk.py`. Each queue line is the exact command of one run.

**Path notes.** The experiments ran from `E:\yzmakaleuretimskill\...`; queue files, run configs and a few scripts therefore contain absolute `E:/` paths. They are historical records and are left unchanged on purpose. `scripts/b2_tpe.py` looks for the run wrapper at `<workspace>/../../.claude/skills/konudan-makale/scripts`; other scripts read the `SK` environment variable. Either recreate that path or set `SK=<repo>/araclar`. `scripts/termal_denetim.py` reads a thermal log written by a separate watchdog process; without that log, the thermal gate reports "no record".

## Preregistration and seals

The main preregistration was sealed on **2026-10-25 08:07**, before the test sets were opened. The seal records the SHA-256 of every sealed script, rule file and calibration file in `sonuclar/muhur/MUHUR.txt` (`MUHUR.json` carries the same information).

```bash
cd <repo-root>
sha256sum -c sonuclar/muhur/MUHUR.txt
tr -d '\r' < sonuclar/muhur/EK-MUHUR-IN32.txt | sha256sum -c -     # sweep seal (CRLF line endings)
```

| What | File | Expected result |
|---|---|---|
| Sealed main preregistration | `sonuclar/muhur/ON-KAYIT-MUHURLU.md` (SHA-256 `137b949c…af7c`) | matches the seal byte for byte |
| Working copy with the deviation log | `hipotezler/ON-KAYIT-TASLAK.md` | **fails** the hash check by design: it is the sealed document plus an append-only §10-26 "post-seal deviations" log recording the four deviations declared in the paper |
| Sweep preregistration | `hipotezler/EK-ONKAYIT-IN32-200.md`, sealed in `sonuclar/muhur/EK-MUHUR-IN32.txt` (2026-10-27 20:44) | all distributed files match; entries under `data/` refer to prepared datasets, which are not distributed |

In this repository, all 64 sealed files that are distributed match their recorded hashes. **Do not edit sealed files**: any edit breaks the hashes.

## Data

All datasets are public. Images are **not** redistributed; ImageNet32 is subject to the ImageNet terms of access, which allow non-commercial research only.

| Dataset | `K` | Role | Source |
|---|---:|---|---|
| CIFAR-100 | 100 | development (validation split of 5,000 images) and test | Krizhevsky (2009) |
| Tiny-ImageNet32 | 200 | target (no decision made on it) | Tiny-ImageNet downsampled to 32×32 with the ImageNet32 box filter |
| ImageNet32-100 | 100 | target (no decision made on it) | ImageNet32 (Chrabaszcz et al., 2017) with the ImageNet-100 class list |
| ImageNet32 subsets | 50 / 100 / 200 | class-count sweep, 500 training images per class | ImageNet32 |

* **Download:** `scripts/veri_indir_imagenet32.sh`
* **Preparation:** `scripts/veri_hazirla_{cifar,tinyimagenet,imagenet32}.py` and `scripts/ek_veri_hazirla_imagenet32_ek.py`
* **Splits:** stratified and seeded (`scripts/veri_ortak.py`, seed 20261012)

## Glossary (Turkish → English)

| Turkish | English |
|---|---|
| `kural`, R | the rule |
| `naif port`, B0 | naive port |
| `eşit bütçeli arama`, B2 | equal-budget search |
| `B2-aktarım` | B2 transferred to the target |
| `ön-kayıt`, `mühür` (`muhur`) | preregistration, seal |
| `kart`, `hipotezler` | single-variable hypothesis card, hypotheses |
| `bütçe doldurucu` | budget filler `Φ_T` |
| `son-katman lr çarpanı` `m` | head learning-rate multiplier |
| `koşum`, `kuyruk` | run, queue |
| `koşum özetleri` | run summaries |
| `sonuçlar`, `tahlil` | results, analysis |
| `beklenti` | expectation file (written before a queue runs) |
| `doğrulama` / `test` | validation / test |
| `sapma` | deviation |
| `araçlar`, `varyantlar`, `rakip` | tools, variants, competitor (upstream baseline) |
| `makale kanıt` | paper evidence |
| `mekanizma`, `kalibrasyon`, `güç` | mechanism, calibration, power |
| `ek` | supplementary (the class-count sweep) |
| K3 / K4 / K5 / K6 | Phase 3 (baselines, calibration) / Phase 4 (hypothesis cards) / Phase 5 (final test) / post-analysis |

## Citation

The paper is under review. Until it is published, please cite this repository:

```bibtex
@misc{omarli_yoncaci_speedrun_transfer,
  title  = {A Preregistered Rule Scaled by the Number of Classes: Adapting {CIFAR-10} Speedrun Recipes to New Datasets under Short Budgets},
  author = {Omarli, Ozal and Yoncaci, Ilker},
  year   = {2026},
  url    = {https://github.com/OzalOmarl1/speedrun-class-count-transfer},
  note   = {Code, preregistration and results. Manuscript under review}
}
```

GitHub also offers a ready citation through **"Cite this repository"** (from `CITATION.cff`).

## License

The code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). The upstream baselines keep their own licenses: airbench is MIT and Cutout is ECL-2.0. The datasets are not included and are subject to the terms of their original sources.

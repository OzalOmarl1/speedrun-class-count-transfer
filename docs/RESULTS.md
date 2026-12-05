# Detailed results

All tables below are taken from the paper; every number is generated from `makale_kanit/evidence/evidence.json` (no result is entered by hand). Arms: **B0** = naive port, **B1** = ResNet-18, **B2** = equal-budget TPE search, **B2-transfer** = B2's CIFAR-100 solution carried over to a target, **B2-target** = reduced-budget search on the target (secondary), **R** = the rule. **pp** = percentage points. Bold = significantly better than B0 (paired bootstrap 95% CI excludes zero); italic = worse.

[← back to the README](../README.md)

## Contents

1. [Baseline replication](#1-baseline-replication)
2. [Component cards (Phase 4)](#2-component-cards-phase-4)
3. [Test accuracy per arm and budget](#3-test-accuracy-per-arm-and-budget)
4. [Preregistered primary family](#4-preregistered-primary-family)
5. [Class-count sweep](#5-class-count-sweep-within-imagenet32)
6. [Configurations: B0, R and B2](#6-configurations-b0-r-and-b2)
7. [Budget dependence of the transfer gap](#7-budget-dependence-of-the-transfer-gap)
8. [Head mechanism](#8-head-mechanism)
9. [FLOP companion panel](#9-flop-companion-panel)
10. [Experiment log](#experiment-log)

---

## 1. Baseline replication

CIFAR-10 test accuracy, literature vs. our measurement (with TTA). Within tolerance = replicated.

| Recipe | Literature [%] | Ours [%] | n | Tolerance [pp] | Verdict |
|---|---:|---:|---:|---:|---|
| airbench94 | 94.01 | 93.99 ± 0.14 | 27 | ±0.26 | ✅ Replicated |
| airbench94_muon<sup>*</sup> | 94.01 | 94.01 ± 0.12 | 12 | ±0.26 | ✅ Replicated |

Tolerance = 2 × literature std. Literature values: airbench94 (Jordan, 2024, Table 4, n = 10,000) and airbench94_muon (official repository, n = 200); they were not produced on the same hardware. <sup>*</sup>Compiled with `torch.compile`; airbench94 is not compiled.

## 2. Component cards (Phase 4)

![Component transfer analysis](../assets/figures/5_component_cards.png)

*(a) Preregistered decision rows of the Phase 4 cards: CIFAR-100 validation difference from B0 with 95% t-CI. (b) Test accuracy lost when a single driver is reverted in R.*

| Card: component | Level | n | Δ [pp] | 95% CI [pp] | Δ / err<sub>B0</sub> | Decision |
|---|---|---:|---:|---|---:|---|
| H05: head lr multiplier `m` | m = 10 | 15 | **+2.41** | [2.21, 2.62] | +0.079 | Supported |
| H05b: m > 10 (vs. m = 10) | m = 20 | 5 | *−0.41* | [−0.77, −0.05] | −0.013 | Rejected |
| | m = 40 | 5 | *−3.36* | [−4.82, −1.89] | −0.110 | Rejected |
| H09: batch 1024 → 512 | 512 | 20 | **+0.67** | [0.48, 0.87] | +0.022 | Supported |
| | 512, 9.9 ep | 15 | **+0.40** | [0.16, 0.63] | +0.013 | Supported |
| H08: global lr | ×2 (23.0) | 15 | **+0.54** | [0.40, 0.69] | +0.018 | Supported |
| H04: width `w` (e) | w = 0.75 | 15 | *−0.72* | [−0.97, −0.47] | −0.024 | Supported |
| | w = 1.5 | 15 | **+0.48** | [0.25, 0.71] | +0.016 | Supported |
| | w = 2 | 15 | **+1.74** | [1.56, 1.92] | +0.057 | Supported |
| H03: epochs (absolute) | 2× | 15 | **+3.00** | [2.81, 3.19] | +0.098 | Supported (abs.) |
| H03b: epochs (relative r̄) | 2× | 15 | – | – | 0.098<sup>‡</sup> | Rejected |
| H07b: TTA gain ē<sub>TTA</sub> | TTA 2 vs. 0 | 15 | +2.09 | [1.84, 2.33] | +0.068 | Rejected |
| H02: label smoothing | ε = 0.10 | 15 | −0.22 | [−0.48, 0.04] | −0.007 | Rejected |
| H06: cutout size `s` | s = 4 | 5 | −0.72 | [−1.67, 0.22] | −0.024 | Rejected |
| | s = 8 | 5 | *−2.12* | [−2.77, −1.46] | −0.069 | Rejected |

Supported = the component must be adapted for CIFAR-100; Rejected = the hypothesis is not supported and the component transfers as is (for H05b: m > 10 brings no gain). err<sub>B0</sub> = 0.305 (B0, seeds 200–214). For H04, the difference is the excess over the boundary given by the H03 time–accuracy curve. <sup>‡</sup>Relative share of the error removed; H03b and H07b are analysis cards with nonzero thresholds. The cards themselves are in [`hipotezler/`](../hipotezler/).

**Summary:** at a short budget, the head lr (+2.41 pp), the batch size (+0.67 pp) and the global lr (+0.54 pp) require adaptation, whereas label smoothing, cutout and TTA transfer as they are.

## 3. Test accuracy per arm and budget

![CIFAR-100 time-accuracy curve](../assets/figures/1_cifar100_time_accuracy.png)

![Test accuracy on the target datasets](../assets/figures/2_target_datasets_accuracy.png)

Test accuracy [%], mean ± std.

| Arm | CIFAR-100 ½T94 | CIFAR-100 T94 | CIFAR-100 2T94 | Tiny-ImageNet32 T94<sup>target</sup> | ImageNet32-100 T94<sup>target</sup> |
|---|---:|---:|---:|---:|---:|
| B0 | 61.61 ± 0.36 | 70.24 ± 0.25 | 73.14 ± 0.25 | 44.37 ± 0.34 | 60.74 ± 0.38 |
| B1 | – | *46.25 ± 2.12* | – | – | – |
| B2 / B2-transfer | **66.78 ± 0.24** | **72.73 ± 0.24** | **74.77 ± 0.21** | **50.26 ± 0.23** | **61.67 ± 0.38** |
| B2-target | – | – | – | **50.50 ± 0.24** | – |
| R | **68.12 ± 0.29** | **72.87 ± 0.23** | **74.71 ± 0.24** | **50.70 ± 0.27** | **61.57 ± 0.31** |

Budgets: ½T94 = 26.21 s, T94 = 52.42 s, 2T94 = 104.84 s; T94<sup>target</sup> = 107.06 s (Tiny-ImageNet32) and 144.17 s (ImageNet32-100). n = 40 seeds; for B0 and B2 at ½T94 and 2T94, n = 69, and the R − B2 comparison at these two budgets uses the first 40 seeds (1000–1039). On the targets, the B2 row is the transfer of the B2 configuration frozen on CIFAR-100.

## 4. Preregistered primary family

![Preregistered primary family](../assets/figures/3_preregistered_primary_tests.png)

CIFAR-100, Tiny-ImageNet32 and ImageNet32-100 test; a single Holm family of nine tests.

| Id | Comparison | Diff. [pp] | 95% CI [pp] | p<sub>Holm</sub> | d<sub>z</sub> | Decision |
|---|---|---:|---|---:|---:|---|
| H<sub>P1</sub> | R − B2, CIFAR-100, T94 | +0.14 | [0.05, 0.23] | 0.012 | 0.46 | Significant, below margin |
| H<sub>P2</sub> | R − B0, CIFAR-100, T94 | **+2.63** | [2.53, 2.73] | 4.4 × 10<sup>−37</sup> | 8.33 | ✅ Confirmed |
| H<sub>P3</sub> | R − B1, CIFAR-100, T94 | **+26.62** | [25.98, 27.27] | 7.0 × 10<sup>−44</sup> | 12.55 | ✅ Confirmed |
| H<sub>P4</sub> | A(R, B2), CIFAR-100, G | **+0.38** | [0.32, 0.45] | 3.8 × 10<sup>−13</sup> | 1.78 | ✅ Confirmed |
| H<sub>P5</sub> | Λ<sub>rel</sub>(½T94) − Λ<sub>rel</sub>(2T94) | **+7.39**<sup>†</sup> | [7.06, 7.70] | 1.4 × 10<sup>−51</sup> | 5.46 | ✅ Confirmed |
| H<sub>P6</sub> | R − B0, Tiny-ImageNet32 | **+6.33** | [6.20, 6.45] | 1.0 × 10<sup>−47</sup> | 15.80 | ✅ Confirmed |
| H<sub>P7</sub> | R − B0, ImageNet32-100 | **+0.84** | [0.68, 1.00] | 7.2 × 10<sup>−12</sup> | 1.60 | ✅ Confirmed |
| H<sub>P8</sub> | R − B2-transfer, Tiny-ImageNet32 | **+0.44** | [0.34, 0.53] | 1.8 × 10<sup>−10</sup> | 1.41 | ✅ Confirmed |
| H<sub>P9</sub> | R − B2-transfer, ImageNet32-100 | −0.10 | [−0.22, 0.03] | 0.158 | −0.23 | ❌ Not supported |

Decision rule: p<sub>Holm</sub> < 0.05 ∧ difference ≥ δ = 0.3 pp ∧ lower CI bound > 0. CI: percentile bootstrap (N<sub>boot</sub> = 10,000); p<sub>Holm</sub>: two-sided paired t-test, Holm-adjusted (9 tests). n = 40 seeds (H<sub>P5</sub>: n = 69). <sup>†</sup>Relative-error scale [% points], δ<sub>rel</sub> = 0.98 % points. Source: [`sonuclar/k5/aile.json`](../sonuclar/k5/aile.json).

## 5. Class-count sweep within ImageNet32

![ImageNet32 class-count sweep](../assets/figures/4_class_count_sweep.png)

Supplementary preregistration, sealed separately after the main test results were known; 500 training images per class; separate Holm family of six tests.

| Id | Comparison | K | Diff. [pp] | 95% CI [pp] | p<sub>Holm</sub> | d<sub>z</sub> | Decision |
|---|---|---:|---:|---|---:|---:|---|
| H<sub>E3</sub> | R − B0 | 50 | **+2.26** | [2.07, 2.46] | 4.5 × 10<sup>−23</sup> | 3.50 | ✅ Confirmed |
| H<sub>E4</sub> | R − B2-transfer | 50 | **+0.66** | [0.43, 0.89] | 3.9 × 10<sup>−6</sup> | 0.88 | ✅ Confirmed |
| H<sub>E5</sub> | R − B0 | 100 | **+2.62** | [2.44, 2.79] | 4.6 × 10<sup>−27</sup> | 4.52 | ✅ Confirmed |
| H<sub>E6</sub> | R − B2-transfer | 100 | −0.04 | [−0.20, 0.11]<sup>‡</sup> | 0.623 | −0.08 | ❌ Not supported |
| H<sub>E1</sub> | R − B0 | 200 | **+6.00** | [5.89, 6.10] | 4.9 × 10<sup>−49</sup> | 16.96 | ✅ Confirmed |
| H<sub>E2</sub> | R − B2-transfer | 200 | **+0.52** | [0.39, 0.65] | 1.2 × 10<sup>−8</sup> | 1.19 | ✅ Confirmed |

n = 40 seeds (2000–2039). The K = 100 classes are the same as in the main ImageNet32-100. <sup>‡</sup>CI ⊂ ±δ (descriptive equivalence reading, not a decision). Source: [`sonuclar/ek_in32/aile.json`](../sonuclar/ek_in32/aile.json).

## 6. Configurations: B0, R and B2

Configurations used in the CIFAR-100 final runs (Phase 5).

| Parameter | B0 | R | B2 (TPE) | B2 / R |
|---|---:|---:|---:|---:|
| Global lr (per 1024 samples) | 11.5 | 23 | 3.227 | 0.140 |
| Head lr multiplier `m` | 1 | 10 | 10.28<sup>*</sup> | 1.028 |
| Batch size | 1024 | 512 | 512<sup>*</sup> | 1.000 |
| Momentum | 0.85 | 0.85 | 0.814 | 0.958 |
| Weight decay | 0.0153 | 0.0153 | 0.01559 | 1.019 |
| Label smoothing ε | 0.2 | 0.2 | 0.1645 | 0.823 |
| Bias scaler | 64 | 64 | 29.12 | 0.455 |
| Whitening bias epochs | 3 | 3 | 4 | 1.333 |
| Translation [px] | 2 | 2 | 1 | 0.500 |
| Cutout [px] | 0 | 0 | 4 | – |
| Width `w` | 1 | 1 | 1 | 1.000 |
| Logit scale | 0.1111 | 0.1111 | 0.1698 | 1.528 |
| Batch normalization momentum | 0.6 | 0.6 | 0.4385 | 0.731 |
| TTA level | 2 | 2 | 2 | 1.000 |
| Normalization statistics | source | source | training | – |
| SGD backbone lr (derived) | 1.46 × 10<sup>−3</sup> | 2.93 × 10<sup>−3</sup> | 4.94 × 10<sup>−4</sup> | 0.169 |
| Head lr η·m (per 1024 samples) | 11.5 | 230 | 33.18 | 0.144 |
| Steps @ ½T94 | 201 | 437 | 437 | 1.000 |
| Steps @ T94 | 426 | 908 | 908 | 1.000 |
| Steps @ 2T94 | 847 | 1848 | 1848 | 1.000 |

<sup>*</sup>Value at which B2 converged to within 5% of one of R's drivers (≠ B0). Apart from the number of epochs, B2's frozen parameters are identical across the three budgets. Rule parameters per dataset: [`sonuclar/r_hyp/`](../sonuclar/r_hyp/); frozen B2 configurations: [`sonuclar/muhur/`](../sonuclar/muhur/) (`B2_DONMUS_*.json`).

## 7. Budget dependence of the transfer gap

![Budget dependence of the transfer gap](../assets/figures/6_budget_dependence.png)

*CIFAR-100 test. (a) Relative share of B0's error removed by B2, Λ<sub>rel</sub>; (b) absolute gap Λ. Thin lines connect seed-paired ½T94 → 2T94 values (n = 69); the T94 point is descriptive (n = 40).*

The relative share of the naive port's error removed by the search falls from 13.45% at ½T94 to 6.06% at 2T94: the transfer loss concentrates at short budgets.

## 8. Head mechanism

![Head mechanism](../assets/figures/7_head_mechanism.png)

*Training/validation data, n = 3 seeds, descriptive. (a) Per-step relative update of the head; color encodes K, dashed lines are RC. (b) Correct-class probability on a training subset; (c) ratio of the validation margin to the label-smoothing optimum. RC: the head arm of R without the stability cap, m = K/10 at the source lr.*

The naive port underfits the training data with a gap that grows with K: the probability of the correct class on a training subset is 0.78 / 0.49 / 0.21 at K = 10 / 100 / 200. Scaling the head lr alone raises it by 8.5 pp on CIFAR-100 and by 11.8 pp on Tiny-ImageNet32. The effect appears to arise less from equalizing the per-step update than from enlarging the head norm (2.3 and 3.4 times that of B0) and thereby the logit scale. Raw measurements: [`sonuclar/mekanizma/`](../sonuclar/mekanizma/) (the large raw logs are in `archive/sonuclar_mekanizma_raw.zip`).

## 9. FLOP companion panel

![FLOP companion panel](../assets/figures/8_flop_companion.png)

*Preregistered secondary analysis: CIFAR-100 arm means, test accuracy against training + TTA FLOPs (log scale). B1 is compiled and the airbench arms are not; the T95/T96 points are descriptive.*

## Experiment log

Number of runs, failed runs (nonzero exit code) and GPU-hours per phase.

| Phase | Split | Runs | rc ≠ 0 | GPU-h |
|---|---|---:|---:|---:|
| Phase 3: replication, B0/B1, calibration | val | 262 | 1 | 12.44 |
| Phase 4 round 1: cards | val | 194 | 0 | 5.51 |
| Phase 4 round 2: cards | val | 109 | 2 | 2.60 |
| Phase 4 round 3: cards | val | 62 | 0 | 2.21 |
| Phase 4 round 4: H11 combination | val | 145 | 0 | 3.97 |
| B2 TPE search (CIFAR-100 + Tiny B2-target) | val | 688 | 0 | 21.54 |
| Phase 5 final (test, once) | test | 836 | 0 | 28.38 |
| **Subtotal (Phases 3–5)** | | **2296** | **3** | **76.66** |
| Mechanism measurement (head; post hoc) | val | 21 | 0 | 0.62 |
| Mechanism smoke test (outside the queue) | val | 1 | 0 | 0.04 |
| Suppl.: calibration (accuracy hidden) | val | 24 | 0 | 0.36 |
| Suppl.: B0 for T94<sup>target</sup> (seeds 2000–2004) | test | 15 | 0 | 0.43 |
| Suppl.: final (R, B2-transfer, B0; K = 50/100/200) | test | 347 | 1 | 10.50 |
| Suppl.: timing reruns<sup>a</sup> | test | 76 | 0 | 3.27 |
| Suppl.: speed probe | val | 28 | 2 | 1.48 |
| **Suppl. subtotal** | | **490** | **3** | **16.04** |
| **Project total** | | **2808** | **6** | **93.36** |

GPU-h = sum of per-run wall-clock times (including warm-up and evaluation). Suppl. = the separately sealed supplementary preregistration (ImageNet32 class-count sweep). <sup>a</sup>Timing reruns, with the same seed, of runs that fell outside the timing band; accuracy is always taken from the original run. Per-run records: `archive/kosum_ozetleri.zip`; exact commands: [`kuyruk/`](../kuyruk/).

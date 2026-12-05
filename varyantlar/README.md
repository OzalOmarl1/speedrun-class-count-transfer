# `varyantlar/` — model variants

Ported and modified training scripts. The upstream code itself is not vendored: every port is produced reproducibly from the pinned upstream file by exact string replacements, and each port ships with a `.diff` against upstream.

| Folder / file | Contents |
|---|---|
| `ortak/` | CIFAR-K ports of airbench94, airbench94_muon, airbench95, airbench96 and airbench96_faster (`*.py` + `*.py.diff`), the port generator `_port_uret.py`, the shared runtime `port_ortak.py`, the data-format reader `veri_sozlesmesi.py`, and the patch notes `YAMALAR.md`. The original airbench MIT notice is kept. `airbench94.py` 🔒 is B0. |
| `H05_headlr/` | head learning-rate multiplier variant used by the rule (`airbench94_headlr.py` 🔒) |
| `H06_cutout/` | cutout variant (card H06) |
| `H11_birlesim/` | combination card H11: candidate rule configurations (`hyp/*.json`) |
| `B2_birlesik/` | search template of B2: all searched hyperparameters exposed (`airbench94_b2.py` 🔒) |
| `b1/` | ResNet-18 baseline B1: model loaded from the pinned Cutout repository and a GPU-resident training loop; patch notes in `YAMALAR.md` |
| `_varyant_uret.py` | generates the Phase 4 variant ports from the parent ports |

🔒 = covered by the SHA-256 seal; do not edit.

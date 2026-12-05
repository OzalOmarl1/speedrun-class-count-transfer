# `makale_kanit/` — paper evidence

Every number in the paper is traceable to an entry of the evidence ledger.

| Path | Contents |
|---|---|
| `evidence/evidence.json` | the evidence ledger: every reported number with its id, value and source file |
| `evidence/scripts/build_evidence.py` | builds the ledger from the results (`sonuclar/`) and the run summaries |
| `evidence/scripts/build_tables.py` | generates the LaTeX tables **only** from the ledger (`evidence/tables/`); the cell → evidence-id trace is in `tables/_kanit_izleri.json` |
| `evidence/scripts/build_derivations.py`, `ek_deney_kaydi.py` | derived quantities and the experiment log (`evidence/turetilmis/`) |
| `evidence/software_manifest.md`, `evidence/figures.md` | software inventory and figure/table inventory |
| `figures/*.tex` | pgfplots sources of the figures; data in `figures/data/*.dat`, produced by `figures/scripts/*.py` |

The LaTeX captions in this folder are in Turkish (the generator output of the first manuscript). English renderings of the same tables and figures are in [`docs/RESULTS.md`](../docs/RESULTS.md) and [`assets/figures/`](../assets/figures/).

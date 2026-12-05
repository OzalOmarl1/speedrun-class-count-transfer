# `sonuclar/` — results

Machine-written results. 🔒 = covered by a SHA-256 seal.

| Path | Contents |
|---|---|
| `k5/aile.json` | **main result:** the preregistered primary family H<sub>P1</sub>–H<sub>P9</sub> (single Holm family); `aile.csv`, `ikincil.json` (secondary analyses) |
| `ek_in32/aile.json` | **sweep result:** the separate Holm family H<sub>E1</sub>–H<sub>E6</sub>; `tahlil-ek-in32.md` |
| `muhur/` 🔒 | seals: `MUHUR.txt` / `.json` (main), `EK-MUHUR-IN32.txt` / `.json` (sweep), the sealed preregistration `ON-KAYIT-MUHURLU.md`, frozen B2 configurations `B2_DONMUS_*.json`, B2 search spaces, `N_dev`, development times |
| `r_hyp/` | rule configurations per dataset (`R_cifar100_params.json` 🔒, `R_tiny_params.json` 🔒, `R_in32_params.json`, `ek/` for the sweep) |
| `kalibrasyon/` | timing calibration of the budget filler and memory-eligible width–batch cells |
| `b2/` | the four B2 searches (`*.db` Optuna storage) and their frozen results; per-trial configurations are in `archive/sonuclar_b2_trials.zip` |
| `k6/` | post-analysis tables used in the paper (configurations, experiment log, FLOPs, card decisions, error breakdown, near-duplicates) |
| `mekanizma/` | head-mechanism measurement: predictions written in advance (`ONCEDEN.md`), audit, summaries; the large raw logs are in `archive/sonuclar_mekanizma_raw.zip` |
| `guc/` | power analysis |
| `hata-analizi/`, `hata-analizi.md` | error analysis of the naive port |
| `tahlil-tur1*`, `tahlil-tur2-3*`, `tahlil-tur4*`, `tahlil-k5.md` | round analyses (Phase 4) and the final analysis report (Phase 5) |
| `beklenti-*.md` | stage-gate reports: each stage of a queue checked against its expectation file |
| `beklenti-ihlali.md`, `k3-kal-teshis.md` | expectation violation and calibration diagnosis |
| `replikasyon*.md` | baseline replication on CIFAR-10 |
| `ablasyon.csv`, `leaderboard*.csv`, `karar.md` | ablations, leaderboards, final decision note |
| `TEST_KILIDI_ACIK` | marker written when the test lock was opened (2026-10-25) |

# `kuyruk/` — run queues

Every run of the study was executed from a queue file in this folder by `araclar/kuyruk.py`.

* `<queue>.jsonl` — one line per run: the exact command, seed, dataset, budget and arm.
* `<queue>.beklenti.json` — the expectation file of the queue, written **before** the queue ran; `araclar/beklenti_kontrol.py` checks each stage against it (reports in `sonuclar/beklenti-*.md`).
* `*_uretim_ozeti*` — generation summaries of the queue generators.

| Prefix | Phase |
|---|---|
| `k3-*` | Phase 3: baseline replication (`rep94`, `rep94muon`), B0, B1, timing calibration (`kal*`) |
| `k4-*` | Phase 4: hypothesis-card rounds 1–4 (CIFAR-100 validation only) |
| `k5-*` | Phase 5: final test runs, executed once after the test lock was opened |
| `mek-head` | post hoc head-mechanism measurement |
| `ek-*` | supplementary preregistration: ImageNet32 class-count sweep (`ek-in32-{50,100n500,200}`), calibration, timing reruns (`suretekrar`), speed probes (`hiz-sonda`) |

Commands contain the absolute `E:/` paths of the original machine; they are historical records and are left unchanged.

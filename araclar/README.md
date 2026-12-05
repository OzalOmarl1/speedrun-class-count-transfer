# `araclar/` — run tools

| File | Purpose |
|---|---|
| `kosum.py` | wraps a single run: creates the run folder, executes the command, logs stdout/stderr, writes a heartbeat while running, and stamps `meta.json` / `metrics.json` / `.done` |
| `kuyruk.py` | queue runner: executes the lines of a queue file (`kuyruk/<name>.jsonl`) one after another through `kosum.py` |
| `beklenti_kontrol.py` | stage gate: checks the stamped runs of a stage (smoke = 1, preflight = 2, full = 3) against the expectation file written **before** the runs (`kuyruk/<name>.beklenti.json`) |

Scripts that call the run wrapper read its location from the `SK` environment variable; set `SK=<repo>/araclar`.

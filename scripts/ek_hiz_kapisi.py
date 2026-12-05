# -*- coding: utf-8 -*-
"""ek_hiz_kapisi.py — MÜHÜR DIŞI. Süre tekrarlarını boşa harcamamak için GPU hız durumu kapısı (2026-10-28).
Bir süre-tekrarı kuyruğunun (ör. ek-in32-50-suretekrar) rc=0 koşumlarının medyan egitim_sure_sn / T oranını basar.
oran ≤ --esik → rc 0 (nominal; sonraki tekrar kuyruğu başlayabilir), değilse rc 1. Doğruluk okunmaz/yazdırılmaz.
  "$PY" scripts/ek_hiz_kapisi.py --kuyruk ek-in32-50-suretekrar --T 29.5094 --esik 1.02"""
import argparse, json, statistics, sys
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--kok", default=str(Path(__file__).resolve().parents[1]))
p.add_argument("--kuyruk", required=True); p.add_argument("--T", type=float, required=True); p.add_argument("--esik", type=float, default=1.02)
a = p.parse_args()
s = []
for d in (Path(a.kok) / "runs").glob("*_suretekrar_s*"):
    try:
        c = json.loads((d / "config.json").read_text(encoding="utf-8")); jd = json.loads((d / ".done").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        continue
    if c.get("kuyruk") == a.kuyruk and jd.get("rc") == 0:
        s.append(float((jd.get("metrics") or {}).get("egitim_sure_sn")))
if not s:
    print(f"[hız] {a.kuyruk}: koşum yok"); sys.exit(2)
o = statistics.median(s) / a.T
print(f"[hız] {a.kuyruk}: n={len(s)} medyan {statistics.median(s):.2f} s / T {a.T} = {o:.4f} (eşik {a.esik}) → {'NOMINAL' if o <= a.esik else 'YAVAŞ'}")
sys.exit(0 if o <= a.esik else 1)

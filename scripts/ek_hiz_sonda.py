# -*- coding: utf-8 -*-
"""ek_hiz_sonda.py — MÜHÜR DIŞI GPU hız sondası (2026-10-28). Süre tekrarlarının (EK §8, BİR KEZ) yavaş makinede boşa gitmemesi için,
test satırı TÜKETMEDEN hız ölçer: ek-in32-200-kal'ın iki VAL kalibrasyon satırını (doğruluk gizli; w0.75_b512 = R/B2-akt hücresi,
w1_b1024 = B0 hücresi) `_sonda` ekiyle yeni bir kuyrukta koşar ve egitim_sure_sn'yi 10-27 kalibrasyon ölçümleriyle (aynı satır)
karşılaştırır. max(oran) ≤ --esik → rc 0 NOMİNAL, değilse rc 1 YAVAŞ, mekanik hata rc 2. Doğruluk okunmaz/yazdırılmaz.
  "$PY" scripts/ek_hiz_sonda.py --etiket 0130 [--esik 1.02]"""
import argparse, json, os, statistics, subprocess, sys
from pathlib import Path
WS = Path(__file__).resolve().parents[1]
SK = Path(os.environ.get("SK", r"E:/yzmakaleuretimskill/.claude/skills/konudan-makale/scripts"))
HUCRE = ["EKKAL_in32_200_w0.75_b512_t2_e3", "EKKAL_in32_200_w1_b1024_t2_e3"]


def sureler(kuyruk):
    out = {}
    for d in (WS / "runs").glob("*EKKAL_in32_200_*"):
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8")); jd = json.loads((d / ".done").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        m = jd.get("metrics") or {}
        if c.get("kuyruk") == kuyruk and jd.get("rc") == 0 and m.get("sure_gecerli") == 1:
            out.setdefault(c["varyant"].removesuffix("_sonda"), []).append(float(m["egitim_sure_sn"]))
    return out


p = argparse.ArgumentParser(); p.add_argument("--etiket", required=True); p.add_argument("--esik", type=float, default=1.02)
a = p.parse_args()
ad = f"ek-hiz-sonda-{a.etiket}"
satir = {}
for l in (WS / "kuyruk" / "ek-in32-200-kal.jsonl").read_text(encoding="utf-8").splitlines():
    j = json.loads(l)
    if j["varyant"] in HUCRE and j["varyant"] not in satir:
        j = dict(j); j["varyant"] += "_sonda"; j["asama"] = 3; j["etiket"] = "HIZ SONDASI (val, doğruluk gizli): " + j.get("etiket", "")
        satir[j["varyant"]] = j
(WS / "kuyruk" / f"{ad}.jsonl").write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in satir.values()), encoding="utf-8")
r = subprocess.run([sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "kos", ad], cwd=str(WS), capture_output=True, text=True)
if r.returncode != 0:
    print(f"[sonda] {ad}: kuyruk rc={r.returncode} (mekanik)"); sys.exit(2)
ref, yeni = sureler("ek-in32-200-kal"), sureler(ad)
oran = {h: statistics.median(yeni[h]) / statistics.median(ref[h]) for h in HUCRE if h in yeni and h in ref}
if len(oran) != len(HUCRE):
    print(f"[sonda] {ad}: ölçüm eksik {sorted(oran)}"); sys.exit(2)
o = max(oran.values())
print(f"[sonda] {ad}: " + ", ".join(f"{h.split('in32_200_')[1]} {v:.4f}" for h, v in oran.items())
      + f" → maks {o:.4f} (eşik {a.esik}) {'NOMİNAL' if o <= a.esik else 'YAVAŞ'}")
sys.exit(0 if o <= a.esik else 1)

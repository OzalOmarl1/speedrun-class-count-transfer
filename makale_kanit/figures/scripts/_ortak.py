# -*- coding: utf-8 -*-
"""Figür üreticileri için ortak yardımcılar. Deney WS SALT-OKUNUR; veri yalnız gerçek çıktı dosyalarından okunur."""
import csv
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

WS = Path(r"E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f")
MWS = Path(__file__).resolve().parents[2]
DATA = MWS / "figures" / "data"
DATA.mkdir(parents=True, exist_ok=True)


def csv_oku(rel):
    with open(WS / rel, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def json_oku(rel):
    with open(WS / rel, encoding="utf-8") as f:
        return json.load(f)


_UZUN = None


def uzun():
    global _UZUN
    if _UZUN is None:
        _UZUN = csv_oku("sonuclar/k6/k5_uzun.csv")
    return _UZUN


def seed_degerleri(varyant, alan="test_acc"):
    return {int(r["seed"]): float(r[alan]) for r in uzun() if r["varyant"] == varyant}


def t_ga(x):
    """Ortalama ve %95 t-GA yarı genişliği (betimsel çizim için)."""
    sys.path.insert(0, str(WS / "scripts"))
    import istatistik as ist  # salt-oku; t_ppf
    x = np.asarray(x, dtype=float)
    n = x.size
    se = x.std(ddof=1) / math.sqrt(n)
    return float(x.mean()), float(ist.t_ppf(0.975, n - 1) * se)


def jitter(n, genislik, seed=20261027):
    """Yalnız çizim konumu için deterministik yatay kaydırma (veriyi değiştirmez)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-genislik, genislik, size=n)


def dat_yaz(ad, basliklar, satirlar, kaynak):
    yol = DATA / ad
    with open(yol, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# kaynak: {kaynak}\n# üretici: figures/scripts (deney WS salt-okunur)\n")
        f.write(" ".join(basliklar) + "\n")
        for s in satirlar:
            f.write(" ".join(_fmt(v) for v in s) + "\n")
    return yol


def _fmt(v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "nan"
    return f"{v:.6g}"

# -*- coding: utf-8 -*-
"""
pareto.py — süre–doğruluk Pareto araçları (ON-KAYIT-TASLAK §4, §5 H_P4). Çıktı CSV/JSON (pgfplots; raster YOK).

  • pareto_cephesi: (x, y) noktalarından baskın olunmayan küme; x küçültülür (süre/epoch/örnek-geçiş/FLOP), y büyütülür (doğruluk).
    p'yi q baskılar ⇔ q.x ≤ p.x ve q.y ≥ p.y ve en az birinde kesin. Özdeş noktalar birbirini baskılamaz (ikisi de cephede).
  • sabit_butce_kesiti: her bütçe B için x ≤ B olan noktalar arasında en yüksek y (kolu başına); yoksa boş.
  • log_yamuk_alan: H_P4 ölçütü A = Σ ½(Δ_i+Δ_{i+1})·log(T_{i+1}/T_i) / log(T_max/T_min) (G ızgarası; seed başına çağrılır).
  • Eksenler: egitim_sure_sn (yalnız aynı makinede oran) ve donanımdan bağımsız epoch, ornek_gecis, flop_tahmini — aynı işlev.
  • grupla: koşumları (kol, varyant) başına toplar: x = MEDYAN, y = ORTALAMA (+std, n).

Komutlar (GPU'suz):
  python scripts/pareto.py --kok WS --kol 'B0=^B0_ab9' --kol 'R=^R_' --metrik val_acc \
      --eksen egitim_sure_sn --eksen epoch --eksen ornek_gecis --eksen flop_tahmini \
      --butce 30 60 120 --kesit epoch=5,10,20 --cikti-dir sonuclar/pareto/<ad>
  python scripts/pareto.py --girdi noktalar.csv ...   (sütunlar: kol,varyant,seed,<eksenler>,<metrik>)
Süre ekseninde yalnız sure_gecerli=1 koşumlar kullanılır (ön kayıt §8). test_* metrikleri REDDEDİLİR (rc=3).
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

EKSENLER = ("egitim_sure_sn", "epoch", "ornek_gecis", "flop_tahmini")


def pareto_cephesi(noktalar):
    """noktalar: [(x, y), ...] → cephedeki indisler (x artan sırada)."""
    idx = sorted(range(len(noktalar)), key=lambda i: (noktalar[i][0], -noktalar[i][1], i))
    cephe = []
    for i in idx:
        x, y = noktalar[i]
        baskin = False
        for j in cephe:
            xj, yj = noktalar[j]
            if xj <= x and yj >= y and (xj < x or yj > y):
                baskin = True
                break
        if not baskin:
            cephe.append(i)
    return cephe


def sabit_butce_kesiti(noktalar, butceler):
    """Her bütçe için x ≤ bütçe olan en yüksek y; (bütçe, y, indis) listesi; nokta yoksa (bütçe, None, None)."""
    out = []
    for b in butceler:
        aday = [(y, -x, i) for i, (x, y) in enumerate(noktalar) if x <= b]
        if aday:
            y, _, i = max(aday)
            out.append((b, y, i))
        else:
            out.append((b, None, None))
    return out


def log_yamuk_alan(T, delta):
    """H_P4: log-T yamuk ortalaması. T artan, len ≥ 2."""
    if len(T) != len(delta) or len(T) < 2:
        raise ValueError("T ve Δ aynı uzunlukta, ≥2 olmalı")
    if any(T[i + 1] <= T[i] for i in range(len(T) - 1)) or T[0] <= 0:
        raise ValueError("T kesin artan ve pozitif olmalı")
    pay = sum(0.5 * (delta[i] + delta[i + 1]) * math.log(T[i + 1] / T[i]) for i in range(len(T) - 1))
    return pay / math.log(T[-1] / T[0])


def grupla(kayitlar, eksen, metrik):
    gr = {}
    for k in kayitlar:
        x, y = k.get(eksen), k.get(metrik)
        if x is None or y is None or not (math.isfinite(float(x)) and math.isfinite(float(y))):
            continue
        gr.setdefault((k["kol"], k["varyant"]), []).append((float(x), float(y)))
    out = []
    for (kol, var), xs in sorted(gr.items()):
        xx = sorted(v[0] for v in xs)
        yy = [v[1] for v in xs]
        n = len(xs)
        med = xx[n // 2] if n % 2 else 0.5 * (xx[n // 2 - 1] + xx[n // 2])
        ort = sum(yy) / n
        sd = math.sqrt(sum((v - ort) ** 2 for v in yy) / (n - 1)) if n > 1 else 0.0
        out.append({"kol": kol, "varyant": var, "x": med, "y": ort, "y_std": sd, "n": n})
    return out


def analiz(kayitlar, eksenler, metrik, kesitler=None):
    """Her eksen için: grup noktaları + kol-başı ve genel cephe bayrakları + kesitler[eksen] bütçelerinde sabit-bütçe kesiti
    (egitim_sure_sn için sabit-saniye; epoch/ornek_gecis/flop_tahmini için aynı işlev, kendi biriminde)."""
    sonuc = {}
    for e in eksenler:
        kay = [k for k in kayitlar if e != "egitim_sure_sn" or int(k.get("sure_gecerli", 1)) == 1]
        noktalar = grupla(kay, e, metrik)
        xy = [(p["x"], p["y"]) for p in noktalar]
        genel = set(pareto_cephesi(xy))
        kollar = sorted({p["kol"] for p in noktalar})
        kol_cephe = set()
        for kol in kollar:
            ii = [i for i, p in enumerate(noktalar) if p["kol"] == kol]
            kol_cephe |= {ii[j] for j in pareto_cephesi([xy[i] for i in ii])}
        for i, p in enumerate(noktalar):
            p["cephe_genel"] = int(i in genel)
            p["cephe_kol"] = int(i in kol_cephe)
        kesit = []
        butceler = (kesitler or {}).get(e)
        if butceler:
            for kol in kollar:
                ii = [i for i, p in enumerate(noktalar) if p["kol"] == kol]
                for b, y, j in sabit_butce_kesiti([xy[i] for i in ii], butceler):
                    kesit.append({"kol": kol, "butce": b, "y": y, "varyant": noktalar[ii[j]]["varyant"] if j is not None else None})
        sonuc[e] = {"noktalar": noktalar, "kesit": kesit}
    return sonuc


def kosumlari_oku(kok, kollar, metrik):
    if metrik.startswith("test_"):
        raise PermissionError("test_* metrikleri koşum taramasında okunmaz (test kilidi; K5'e kadar).")
    rx = [(ad, re.compile(d)) for ad, d in kollar]
    out = []
    for d in sorted((Path(kok) / "runs").iterdir()):
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            done = json.loads((d / ".done").read_text(encoding="utf-8"))
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, NotADirectoryError):
            continue
        if done.get("rc") != 0:
            continue
        var = str(cfg.get("varyant", ""))
        kol = next((ad for ad, r in rx if r.search(var)), None)
        if kol is None:
            continue
        k = {"kol": kol, "varyant": var, "seed": cfg.get("seed"), metrik: m.get(metrik),
             "sure_gecerli": m.get("sure_gecerli", 0)}
        for e in EKSENLER:
            k[e] = m.get(e)
        out.append(k)
    return out


def yaz(sonuc, od, metrik):
    od = Path(od)
    od.mkdir(parents=True, exist_ok=True)
    for e, s in sonuc.items():
        with open(od / f"pareto_{e}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["kol", "varyant", "x", "y", "y_std", "n", "cephe_kol", "cephe_genel"])
            w.writeheader()
            for p in s["noktalar"]:
                w.writerow(p)
        if s["kesit"]:
            with open(od / f"kesit_{e}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["kol", "butce", "y", "varyant"])
                w.writeheader()
                for p in s["kesit"]:
                    w.writerow({**p, "y": "nan" if p["y"] is None else p["y"]})
    (od / "pareto.json").write_text(json.dumps({"metrik": metrik, "eksenler": sonuc}, ensure_ascii=False, indent=2),
                                    encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=None)
    p.add_argument("--girdi", default=None, help="CSV: kol,varyant,seed,<eksenler>,<metrik>[,sure_gecerli]")
    p.add_argument("--kol", action="append", default=[], help="AD=REGEX (varyant adına göre kol eşlemesi)")
    p.add_argument("--metrik", default="val_acc")
    p.add_argument("--eksen", action="append", choices=EKSENLER, default=None)
    p.add_argument("--butce", type=float, nargs="*", default=None, help="sabit-saniye kesitleri (egitim_sure_sn)")
    p.add_argument("--kesit", action="append", default=[], help="EKSEN=v1,v2,... (donanımdan bağımsız eksen kesitleri)")
    p.add_argument("--cikti-dir", required=True)
    a = p.parse_args(argv)
    eksenler = a.eksen or list(EKSENLER)
    if a.metrik.startswith("test_"):
        print("REDDEDİLDİ: test_* metrikleri bu araçta okunmaz (test kilidi; K5'e kadar).", file=sys.stderr)
        return 3
    if a.girdi:
        with open(a.girdi, newline="", encoding="utf-8") as f:
            kay = []
            for r in csv.DictReader(f):
                k = {"kol": r["kol"], "varyant": r.get("varyant", r["kol"]), "seed": r.get("seed"),
                     "sure_gecerli": int(r.get("sure_gecerli", 1) or 1)}
                for e in list(EKSENLER) + [a.metrik]:
                    if r.get(e) not in (None, ""):
                        k[e] = float(r[e])
                kay.append(k)
    else:
        kollar = [tuple(x.split("=", 1)) for x in a.kol]
        if not kollar or not a.kok:
            p.error("--kok ve en az bir --kol AD=REGEX gerekli (ya da --girdi)")
        kay = kosumlari_oku(a.kok, kollar, a.metrik)
    kesitler = {e: [float(v) for v in vs.split(",") if v] for e, vs in (x.split("=", 1) for x in a.kesit)}
    if a.butce:
        kesitler["egitim_sure_sn"] = a.butce
    sonuc = analiz(kay, eksenler, a.metrik, kesitler)
    yaz(sonuc, a.cikti_dir, a.metrik)
    print(f"{len(kay)} koşum → {a.cikti_dir} ({', '.join(eksenler)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""
k6_flop_ozet.py — G4 (makale için sonradan eklendi — deney-gelistirici, 2026-10-27). ON-KAYIT §4/§6 eşit-FLOP / FLOP eş-paneli verisi.

Girdi: sonuclar/k6/k5_uzun.csv (G3; önce k6_uzun_format.py koşmalı). Varyant başına: FLOP (flop_tahmini = flop_egitim + flop_tta;
yalnız matmul/conv sayılır — rakip_kos.py flop_say), doğruluk, süre, derleme durumu; aynı (veri, G) hücresindeki R'ye oranlar.
FLOP-başına doğruluk eğrisi için PFLOP birimi de yazılır. Betimsel; yeni koşum yok.

Çıktı: sonuclar/k6/flop_ozet.csv
Kullanım:  source env/env.sh && CUDA_VISIBLE_DEVICES= "$PY" scripts/k6_flop_ozet.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k6_ortak as O  # noqa: E402

SUTUN = ["varyant", "kol", "veri", "G_etiket", "T_sn", "derle", "n", "test_acc_ort", "test_acc_std", "flop_tahmini_ort", "flop_tahmini_std",
         "flop_tahmini_PFLOP", "flop_egitim_ort", "flop_tta_ort", "flop_ileri_ornek", "param_sayisi", "epoch_ort", "adim_ort",
         "egitim_sure_medyan_sn", "flop_per_sn_ort", "R_ayni_hucre", "flop_orani_R", "acc_fark_R_pp", "pareto_notu", "kaynak"]


def main():
    yol = O.CIKTI / "k5_uzun.csv"
    if not yol.exists():
        raise SystemExit("[G4] DUR: önce k6_uzun_format.py (G3)")
    rows = list(csv.DictReader(open(yol, encoding="utf-8")))
    g = {}
    for r in rows:
        g.setdefault(r["varyant"], []).append(r)
    ozet = {}
    for v, x in g.items():
        f = lambda k: np.array([float(r[k]) for r in x])  # noqa: E731
        fl = f("flop_tahmini")
        ozet[v] = {"varyant": v, "kol": x[0]["kol"], "veri": x[0]["veri"], "G_etiket": x[0]["G_etiket"], "T_sn": float(x[0]["T_sn"]),
                   "derle": x[0]["derle"], "n": len(x), "test_acc_ort": f("test_acc").mean(), "test_acc_std": f("test_acc").std(ddof=1),
                   "flop_tahmini_ort": fl.mean(), "flop_tahmini_std": fl.std(ddof=1), "flop_tahmini_PFLOP": fl.mean() / 1e15,
                   "flop_egitim_ort": f("flop_egitim").mean(), "flop_tta_ort": f("flop_tta").mean(),
                   "flop_ileri_ornek": f("flop_ileri_ornek").mean(), "param_sayisi": int(f("param_sayisi").mean()),
                   "epoch_ort": f("epoch").mean(), "adim_ort": f("adim").mean(), "egitim_sure_medyan_sn": float(np.median(f("egitim_sure_sn"))),
                   "flop_per_sn_ort": float((fl / f("egitim_sure_sn")).mean()),
                   "pareto_notu": ("derlemeli (torch.compile) — süre ekseninde yalnız derlemeli kollarla Pareto; ON-KAYIT §4"
                                   if x[0]["derle"] == "True" else "derlemesiz"),
                   "kaynak": "sonuclar/k6/k5_uzun.csv (← runs/*/metrics.json:flop_*)"}
    # aynı (veri, G) hücresindeki R kolu
    R = {(o["veri"], o["G_etiket"]): o for o in ozet.values() if o["kol"] == "R"}
    for o in ozet.values():
        r = R.get((o["veri"], o["G_etiket"]))
        if r is not None:
            o["R_ayni_hucre"] = r["varyant"]
            o["flop_orani_R"] = o["flop_tahmini_ort"] / r["flop_tahmini_ort"]
            o["acc_fark_R_pp"] = 100.0 * (o["test_acc_ort"] - r["test_acc_ort"])
    s = sorted(ozet.values(), key=lambda o: (o["veri"], o["T_sn"], o["kol"]))
    yaz = O.yaz_csv("flop_ozet.csv", s, SUTUN)
    O.meta_kaydet("G4", __file__, [yaz], {"k5_uzun.csv_sha256": O.sha256(yol)},
                  {"etiket": "ön-kayıtlı ikincil (ON-KAYIT §4 FLOP eş-paneli, §6 eşit-FLOP) — betimsel",
                   "flop_tanimi": "flop_tahmini = flop_egitim + flop_tta; torch.utils.flop_counter, yalnız matmul/conv (rakip_kos.py flop_say)"})
    for o in s:
        print(f"{o['varyant']:<46} {o['flop_tahmini_PFLOP']:.4f} PFLOP  acc {100 * o['test_acc_ort']:.2f}  "
              f"orani_R {o.get('flop_orani_R', float('nan')):.3f}  derle {o['derle']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

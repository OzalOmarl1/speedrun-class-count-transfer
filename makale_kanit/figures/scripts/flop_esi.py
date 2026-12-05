# -*- coding: utf-8 -*-
"""F8 — FLOP eş-paneli (ON-KAYIT §4): CIFAR-100 kol ortalamaları, x = eğitim+TTA FLOP [PFLOP], y = test doğruluğu [%].
Girdi: sonuclar/k6/flop_ozet.csv (flop_tahmini_PFLOP, test_acc_ort, derle). Çıktı: figures/data/flop_{R,B2,B0,B1,betimsel}.dat
"""
from _ortak import csv_oku, dat_yaz

f = [r for r in csv_oku("sonuclar/k6/flop_ozet.csv") if r["veri"] == "cifar100"]
SIRA = {"½T_94": 0, "T_94": 1, "2T_94": 2, "T_95": 3, "T_96": 4}
GRUP = {"R": ["R"], "B2": ["B2"], "B0": ["B0"], "B1": ["B1"], "betimsel": ["B0_ab95", "B0_ab96"]}
for ad, kollar in GRUP.items():
    sat = sorted([r for r in f if r["kol"] in kollar], key=lambda r: SIRA[r["G_etiket"]])
    dat_yaz(f"flop_{ad}.dat", ["x", "y", "derle", "G"],
            [(float(r["flop_tahmini_PFLOP"]), float(r["test_acc_ort"]) * 100, r["derle"], r["G_etiket"].replace("½", "half")) for r in sat],
            "sonuclar/k6/flop_ozet.csv (flop_tahmini_PFLOP, test_acc_ort×100, derle)")
print("F8 tamam")

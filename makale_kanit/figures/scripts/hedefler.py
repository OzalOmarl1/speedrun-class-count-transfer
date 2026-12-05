# -*- coding: utf-8 -*-
"""F5 — hedef veri setleri (Tiny-ImageNet32, ImageNet32-100) @T_94^hedef: kol başına seed noktaları + ortalama ± %95 t-GA.
Girdi: sonuclar/k6/k5_uzun.csv (test_acc; seed 2000–2039). B2-hedef koşumunun varyant adı 'B2_akt_tinyimagenet32_T107.063_5d90b5153ea6'
'B2_akt' önekli olsa da B2-HEDEF koludur (k5_uzun.csv kol = B2_hedef).
Çıktı: figures/data/hedef_{tiny,in32}_seed_<kol>.dat, hedef_{tiny,in32}_ort.dat
"""
from _ortak import dat_yaz, jitter, seed_degerleri, t_ga, uzun

KOLLAR = {"tiny": [("B0", "B0_FINAL_tiny_T94h"), ("B2akt", "B2_akt_FINAL_tiny_T94h"),
                   ("B2hedef", "B2_akt_tinyimagenet32_T107.063_5d90b5153ea6"), ("R", "R_FINAL_tiny_T94h")],
          "in32": [("B0", "B0_FINAL_in32_T94h"), ("B2akt", "B2_akt_FINAL_in32_T94h"), ("R", "R_FINAL_in32_T94h")]}
kol_eti = {r["varyant"]: r["kol"] for r in uzun()}
assert kol_eti["B2_akt_tinyimagenet32_T107.063_5d90b5153ea6"] == "B2_hedef"
for veri, kollar in KOLLAR.items():
    ort = []
    for i, (ad, v) in enumerate(kollar):
        d = seed_degerleri(v)
        vals = [d[s] * 100 for s in sorted(d)]
        j = jitter(len(vals), 0.18, seed=4000 + i)
        dat_yaz(f"hedef_{veri}_seed_{ad}.dat", ["x", "y"], [(i + 1 + jj, y) for jj, y in zip(j, vals)],
                f"sonuclar/k6/k5_uzun.csv varyant {v} (test_acc)")
        m, h = t_ga(vals)
        ort.append((i + 1, m, h, len(vals), ad))
    dat_yaz(f"hedef_{veri}_ort.dat", ["x", "y", "ci", "n", "kol"], ort, "sonuclar/k6/k5_uzun.csv; ortalama ± %95 t-GA")
print("F5 tamam")

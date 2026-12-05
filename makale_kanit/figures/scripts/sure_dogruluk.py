# -*- coding: utf-8 -*-
"""F1 — CIFAR-100 süre–doğruluk: R / B2 / B0 seed dağılımı + ortalama ± %95 t-GA (a); eşli R − B2 farkı (b).
Girdi: sonuclar/k6/k5_uzun.csv (seed-düzeyi test_acc), sonuclar/k5/aile.json (H_P1), sonuclar/k5/ikincil.json (R−B2 @½T, @2T).
Çıktı: figures/data/f1_seed_{R,B2,B0}.dat, f1_ort_{R,B2,B0}.dat, f1_fark_seed.dat, f1_fark_ort.dat, f1_delta.dat
"""
from _ortak import dat_yaz, json_oku, jitter, seed_degerleri, t_ga

G = [("g05", 26.21), ("g1", 52.42), ("g2", 104.84)]
KAYDIR = {"B0": 0.92, "B2": 1.0, "R": 1.087}   # yalnız okunurluk için yatay (log) kaydırma
KAYNAK = "sonuclar/k6/k5_uzun.csv (test_acc, TTA dahil)"

for kol, onek in [("R", "R_FINAL_cifar100_"), ("B2", "B2_FINAL_cifar100_"), ("B0", "B0_FINAL_cifar100_")]:
    seed_s, ort_s = [], []
    for gi, (g, T) in enumerate(G):
        v = seed_degerleri(onek + g)
        vals = [v[s] * 100 for s in sorted(v)]
        j = jitter(len(vals), 0.025, seed=1000 + gi + 10 * len(kol))
        x0 = T * KAYDIR[kol]
        seed_s += [(x0 * (1 + jj), y) for jj, y in zip(j, vals)]
        m, h = t_ga(vals)
        ort_s.append((x0, m, h, len(vals)))
    dat_yaz(f"f1_seed_{kol}.dat", ["x", "y"], seed_s, KAYNAK)
    dat_yaz(f"f1_ort_{kol}.dat", ["x", "y", "ci", "n"], ort_s, KAYNAK + "; ortalama ± %95 t-GA")

# (b) eşli R − B2, seed 1000–1039
fs = []
for gi, (g, T) in enumerate(G):
    r, b = seed_degerleri("R_FINAL_cifar100_" + g), seed_degerleri("B2_FINAL_cifar100_" + g)
    ortak = [s for s in sorted(r) if s in b and 1000 <= s <= 1039]
    j = jitter(len(ortak), 0.04, seed=2000 + gi)
    fs += [(T * (1 + jj), (r[s] - b[s]) * 100) for jj, s in zip(j, ortak)]
dat_yaz("f1_fark_seed.dat", ["x", "y"], fs, KAYNAK + "; R − B2 eşli, seed 1000–1039")

aile = {s["id"]: s for s in json_oku("sonuclar/k5/aile.json")["satirlar"]}
kesif = {s["id"]: s for s in json_oku("sonuclar/k5/ikincil.json")["kesif"]}
kay = [(26.21, kesif["R−B2@½T_94"]), (52.42, aile["H_P1"]), (104.84, kesif["R−B2@2T_94"])]
dat_yaz("f1_fark_ort.dat", ["x", "y", "ep", "em", "n"],
        [(T, s["ortalama_fark"] * 100, (s["ga_ust"] - s["ortalama_fark"]) * 100, (s["ortalama_fark"] - s["ga_alt"]) * 100, s["n"])
         for T, s in kay],
        "sonuclar/k5/ikincil.json kesif[R−B2@½T_94, R−B2@2T_94] + sonuclar/k5/aile.json satirlar[H_P1]; bootstrap %95 GA")
d = json_oku("sonuclar/k5/aile.json")["delta"] * 100
dat_yaz("f1_delta.dat", ["x", "lo", "hi"], [(18.0, -d, d), (150.0, -d, d)], "sonuclar/k5/aile.json:delta (±δ bandı)")
print("F1 tamam")

# -*- coding: utf-8 -*-
"""F4 — H_P5 bütçe bağımlılığı: naif port açığı Λ_rel = (err_B0 − err_B2)/err_B0 [%] ve Λ = acc_B2 − acc_B0 [pp].
Girdi: sonuclar/k5/aile_girdi.json (H_P5 a = r_s(½T), b = r_s(2T); 69 seed), sonuclar/k6/k5_uzun.csv (B0/B2 test_acc seed başına;
T_94 noktası seed 1000–1039 — H_P5 testinin parçası DEĞİL, betimsel).
Çıktı: figures/data/hp5_{rel,pp}_{seedcizgi,seedT,ort}.dat
"""
import math

from _ortak import dat_yaz, json_oku, jitter, seed_degerleri, t_ga

G = {"g05": 26.21, "g1": 52.42, "g2": 104.84}
h5 = [h for h in json_oku("sonuclar/k5/aile_girdi.json")["hipotezler"] if h["id"] == "H_P5"][0]
b0 = {g: seed_degerleri("B0_FINAL_cifar100_" + g) for g in G}
b2 = {g: seed_degerleri("B2_FINAL_cifar100_" + g) for g in G}


def rel(g, s):
    return ((1 - b0[g][s]) - (1 - b2[g][s])) / (1 - b0[g][s]) * 100


def pp(g, s):
    return (b2[g][s] - b0[g][s]) * 100


# denetim: aile_girdi r_s ile k5_uzun'dan yeniden hesap aynı mı
for s, v in h5["a"].items():
    assert abs(rel("g05", int(s)) - v * 100) < 1e-6
for s, v in h5["b"].items():
    assert abs(rel("g2", int(s)) - v * 100) < 1e-6
seedler = sorted(int(s) for s in h5["a"])
seedT = sorted(set(b0["g1"]) & set(b2["g1"]))
KA = "sonuclar/k5/aile_girdi.json H_P5 (r_s) + sonuclar/k6/k5_uzun.csv (B0/B2 test_acc)"
for ad, f in [("rel", rel), ("pp", pp)]:
    cizgi = []
    j = jitter(len(seedler), 0.03, seed=3000)
    for jj, s in zip(j, seedler):
        cizgi += [(G["g05"] * (1 + jj), f("g05", s)), (G["g2"] * (1 + jj), f("g2", s)), (math.nan, math.nan)]
    dat_yaz(f"hp5_{ad}_seedcizgi.dat", ["x", "y"], cizgi, KA + f"; {len(seedler)} seed, ½T→2T eşli")
    jt = jitter(len(seedT), 0.03, seed=3001)
    dat_yaz(f"hp5_{ad}_seedT.dat", ["x", "y"], [(G["g1"] * (1 + jj), f("g1", s)) for jj, s in zip(jt, seedT)],
            KA + f"; T_94 betimsel, seed {seedT[0]}–{seedT[-1]}")
    ort = []
    for g, ss in [("g05", seedler), ("g1", seedT), ("g2", seedler)]:
        m, h = t_ga([f(g, s) for s in ss])
        ort.append((G[g], m, h, len(ss)))
    dat_yaz(f"hp5_{ad}_ort.dat", ["x", "y", "ci", "n"], ort, KA + "; ortalama ± %95 t-GA")
print("F4 tamam")

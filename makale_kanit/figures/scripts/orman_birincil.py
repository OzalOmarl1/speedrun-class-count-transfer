# -*- coding: utf-8 -*-
"""F2 — Birincil aile orman grafiği. Girdi: sonuclar/k5/aile.json (ortalama fark, bootstrap %95 GA, karar).
Çıktı: figures/data/orman_kucuk.dat (H_P1, H_P4, H_P7, H_P8, H_P9; pp), orman_buyuk.dat (H_P2, H_P6, H_P3; pp),
orman_goreli.dat (H_P5; % puan), orman_delta.dat (δ, δ_rel). Sınıf: D = Doğrulandı, M = anlamlı-marj-altı, N = desteklenmedi.
"""
from _ortak import dat_yaz, json_oku

A = json_oku("sonuclar/k5/aile.json")
S = {s["id"]: s for s in A["satirlar"]}
ETIKET = {"H_P1": "H$_{P1}$: R$-$B2, C100, $T_{94}$", "H_P2": "H$_{P2}$: R$-$B0, C100, $T_{94}$",
          "H_P3": "H$_{P3}$: R$-$B1, C100, $T_{94}$", "H_P4": "H$_{P4}$: area $A$(R,\\,B2), C100",
          "H_P5": "H$_{P5}$: $\\Lambda_{rel}(\\frac12T)-\\Lambda_{rel}(2T)$", "H_P6": "H$_{P6}$: R$-$B0, Tiny",
          "H_P7": "H$_{P7}$: R$-$B0, IN32", "H_P8": "H$_{P8}$: R$-$B2-transfer, Tiny", "H_P9": "H$_{P9}$: R$-$B2-transfer, IN32"}
SINIF = {"DOGRULANDI": "D", "ANLAMLI_MARJ_ALTI": "M", "DESTEKLENMEDI": "N"}


def yaz(ad, ids):
    sat = []
    for i, h in enumerate(reversed(ids)):   # üstte ilk id
        s = S[h]
        m = s["ortalama_fark"] * 100
        sat.append((i + 1, m, (s["ga_ust"] - s["ortalama_fark"]) * 100, (s["ortalama_fark"] - s["ga_alt"]) * 100,
                    SINIF[s["karar"]], "{" + ETIKET[h] + "}"))
    dat_yaz(ad, ["y", "x", "ep", "em", "cls", "lab"], sat, "sonuclar/k5/aile.json satirlar[*] (ortalama_fark, ga_alt, ga_ust, karar)")


yaz("orman_kucuk.dat", ["H_P1", "H_P4", "H_P8", "H_P7", "H_P9"])
yaz("orman_buyuk.dat", ["H_P2", "H_P6", "H_P3"])
yaz("orman_goreli.dat", ["H_P5"])
d, dr = A["delta"] * 100, S["H_P5"]["delta"] * 100
K = "sonuclar/k5/aile.json delta, satirlar[H_P5].delta"
dat_yaz("orman_delta.dat", ["delta", "delta_rel"], [(d, dr)], K)
dat_yaz("orman_band_kucuk.dat", ["x", "y"], [(-d, 0.4), (d, 0.4), (d, 5.6), (-d, 5.6)], K + " (±δ eşdeğerlik bandı köşeleri)")
dat_yaz("orman_dline_kucuk.dat", ["x", "y"], [(d, 0.4), (d, 5.6)], K)
dat_yaz("orman_dline_buyuk.dat", ["x", "y"], [(d, 0.4), (d, 3.6)], K)
dat_yaz("orman_dline_goreli.dat", ["x", "y"], [(dr, 0.4), (dr, 1.6)], K + " (δ_rel)")
print("F2 tamam")

# -*- coding: utf-8 -*-
"""F3 — bileşen kartları (K4, CIFAR-100 val) ve K5 test ablasyonu.
Girdi: sonuclar/k6/kart_kararlari.csv (ön-kayıtlı karar satırları, mutlak ölçek, karşıt B0_ab94; t-%95 GA),
       sonuclar/ablasyon.csv (R − R∖bileşen, n = 10, bootstrap %95 GA).
Çıktı: figures/data/kart_val.dat, ablasyon_test.dat, kart_delta.dat. Sınıf: K = TUT, O = ÖLDÜR, A = mutlak TUT / göreli ÖLDÜR (H03).
"""
from _ortak import csv_oku, dat_yaz, json_oku

kart = csv_oku("sonuclar/k6/kart_kararlari.csv")
SECIM = [  # (kart, seviye, ingilizce etiket) — yalnız mutlak ölçekte B0'a karşı ön-kayıtlı karar satırları
    ("H05", "m=10", "H05: head lr $m{=}10$"), ("H09", "b512_T94", "H09: batch 512"), ("H08", "lr×2 (23.0)", "H08: global lr $\\times 2$"),
    ("H03", "2x", "H03: epochs $\\times 2$ (absolute)"), ("H02", "ε=0.10", "H02: label smoothing 0.10"),
    ("H06", "s=4", "H06: cutout 4 px"), ("H06", "s=8", "H06: cutout 8 px")]
sat = []
for i, (kt, sev, lab) in enumerate(reversed(SECIM)):
    r = [x for x in kart if x["kart"] == kt and x["seviye"] == sev and x["karar_olcusu"] == "True"]
    assert len(r) == 1, (kt, sev)
    r = r[0]
    assert r["olcek"] == "mutlak_pp"
    karar = r["kart_karari"]
    cls = "A" if kt == "H03" else ("K" if karar.startswith("TUT") else "O")
    d, lo, hi = float(r["d_ort"]), float(r["ga_alt"]), float(r["ga_ust"])
    sat.append((i + 1, d, hi - d, d - lo, int(r["n"]), cls, "{" + lab + "}"))
dat_yaz("kart_val.dat", ["y", "x", "ep", "em", "n", "cls", "lab"], sat,
        "sonuclar/k6/kart_kararlari.csv (karar_olcusu=True, olcek=mutlak_pp; d_ort, ga_alt, ga_ust, kart_karari)")

abl = {r["geri_alinan_bilesen"]: r for r in csv_oku("sonuclar/ablasyon.csv")}
SIRA = [("headlr", "head lr ($m{=}1$)"), ("batch", "batch (1024)"), ("lr", "global lr (11.5)")]
sat = []
for i, (b, lab) in enumerate(reversed(SIRA)):
    r = abl[b]
    d, lo, hi = (float(r[c]) * 100 for c in ("ortalama_fark_R_eksi_ablasyon", "ga_alt", "ga_ust"))
    sat.append((i + 1, d, hi - d, d - lo, int(r["n"]), "K" if lo > 0 else "N", "{drop " + lab + "}"))
dat_yaz("ablasyon_test.dat", ["y", "x", "ep", "em", "n", "cls", "lab"], sat,
        "sonuclar/ablasyon.csv (ortalama_fark_R_eksi_ablasyon, ga_alt, ga_ust; ×100 → pp)")
d = json_oku("sonuclar/k5/aile.json")["delta"] * 100
dat_yaz("kart_band_val.dat", ["x", "y"], [(-d, 0.4), (d, 0.4), (d, 7.6), (-d, 7.6)], "sonuclar/k5/aile.json delta (±δ)")
dat_yaz("kart_band_abl.dat", ["x", "y"], [(-d, 0.4), (d, 0.4), (d, 3.6), (-d, 3.6)], "sonuclar/k5/aile.json delta (±δ)")
print("F3 tamam")

# -*- coding: utf-8 -*-
"""F7 — mekanizma (post-hoc, train/val; n = 3 seed, betimsel; öngörüler sonuclar/mekanizma/ONCEDEN.md).
(a) head adım-başı göreli güncellemesi rel_dw = ||Δw||/||w|| vs t/T (reçete rejimi, 9.9 epoch), K renkleri; B0 (m = 1) düz, RC (m = K/10) kesik.
(b) son model eğitim-alt p(doğru) ve (c) val marj / LS-optimum marj, B0 vs RC × K (seed noktaları + ortalama).
Girdi: sonuclar/mekanizma/olcum_egri.csv (varlik = head, olcut = rel_dw, rejim = recete_9.9ep; t_kutu_orta, ort — seed ortalaması),
       sonuclar/mekanizma/olcum_son.csv (kume ∈ {egitim_alt_notta, val_notta}, varlik = model, olcut ∈ {p_dogru_ort, marj_ls_orani}).
Not: RC, K = 10'da B0 ile özdeş (m = 1) olduğu için koşulmadı (ONCEDEN.md, plasebo kol).
Çıktı: figures/data/mekanizma_K<K>_<kol>.dat (t, deger), mek_uyum_{seed,ort}_<kol>.dat (K, p_egitim, marj_val).
Çıkış kodları: 0 üretildi · 3 BEKLEYEN (girdi yok) · 4 şema uyuşmazlığı.
"""
import csv
import sys
from collections import defaultdict

from _ortak import WS, dat_yaz

EGRI = WS / "sonuclar" / "mekanizma" / "olcum_egri.csv"
SON = WS / "sonuclar" / "mekanizma" / "olcum_son.csv"
if not EGRI.exists() or not SON.exists():
    print(f"BEKLEYEN: {EGRI} / {SON} yok — F7 üretilmedi (sahte veri yazılmaz).")
    sys.exit(3)
with open(EGRI, encoding="utf-8", newline="") as f:
    R = list(csv.DictReader(f))
sut = set(R[0]) if R else set()
t_s = next((c for c in ("t_kutu_orta", "t_kutu", "t_oran", "t") if c in sut), None)
v_s = next((c for c in ("ort", "deger") if c in sut), None)
if not ({"K", "kol", "varlik", "olcut", "rejim"} <= sut and t_s and v_s):
    print(f"şema uyuşmazlığı: {sorted(sut)}")
    sys.exit(4)
grup = defaultdict(list)
for r in R:
    if r["varlik"] == "head" and r["olcut"] == "rel_dw" and r["rejim"].startswith("recete"):
        grup[(int(float(r["K"])), r["kol"])].append((float(r[t_s]), float(r[v_s])))
beklenen = {(10, "B0"), (100, "B0"), (100, "RC"), (200, "B0"), (200, "RC")}
if set(grup) != beklenen:
    print(f"şema: beklenen kol/K {sorted(beklenen)}, bulunan {sorted(grup)}")
    sys.exit(4)
for (K, kol), sat in grup.items():
    dat_yaz(f"mekanizma_K{K}_{kol}.dat", ["t", "deger"], sorted(sat),
            f"sonuclar/mekanizma/olcum_egri.csv (varlik=head, olcut=rel_dw, rejim=recete_9.9ep; {t_s}, {v_s}; seed ortalaması)")

with open(SON, encoding="utf-8", newline="") as f:
    S = list(csv.DictReader(f))
sd = defaultdict(dict)   # (kol, K, seed) -> {olcut: deger}
for r in S:
    if r["rejim"].startswith("recete") and r["varlik"] == "model" and r["olcut"] in ("p_dogru_ort", "marj_ls_orani") \
            and r["kume"] in ("egitim_alt_notta", "val_notta"):
        anahtar = "p_egitim" if (r["kume"], r["olcut"]) == ("egitim_alt_notta", "p_dogru_ort") else (
            "marj_val" if (r["kume"], r["olcut"]) == ("val_notta", "marj_ls_orani") else None)
        if anahtar:
            sd[(r["kol"], int(float(r["K"])), int(r["seed"]))][anahtar] = float(r["deger"])
for kol, kayd in [("B0", -0.06), ("RC", 0.06)]:   # okunurluk için log2(K) ekseninde küçük yatay kaydırma
    seed_sat, ort_sat = [], []
    for K in (10, 100, 200):
        ss = sorted(s for (k_, K_, s) in sd if k_ == kol and K_ == K)
        if not ss:
            continue
        pe = [sd[(kol, K, s)]["p_egitim"] for s in ss]
        mv = [sd[(kol, K, s)]["marj_val"] for s in ss]
        x = K * 2 ** kayd
        seed_sat += [(x, a, b) for a, b in zip(pe, mv)]
        ort_sat.append((x, sum(pe) / len(pe), sum(mv) / len(mv), len(ss)))
    dat_yaz(f"mek_uyum_seed_{kol}.dat", ["K", "p_egitim", "marj_val"], seed_sat,
            "sonuclar/mekanizma/olcum_son.csv (egitim_alt_notta p_dogru_ort; val_notta marj_ls_orani; rejim recete)")
    dat_yaz(f"mek_uyum_ort_{kol}.dat", ["K", "p_egitim", "marj_val", "n"], ort_sat, "aynı; 3 seed ortalaması")
print(f"F7 üretildi: {sorted(grup)}")

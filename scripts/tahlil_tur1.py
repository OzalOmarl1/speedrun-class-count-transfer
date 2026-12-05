# -*- coding: utf-8 -*-
"""
tahlil_tur1.py — K4c tur 1 tahlili (deney-tahlilci, mod 2). GPU'suz, salt-okunur. YALNIZ CIFAR-100 VAL koşumları.

Girdi: runs/*/config.json `kuyruk` ∈ {k4-tur1-v2, k4-tur1-dogrulama, k4-h05-kontrol, k4-tur1}; ilk `k4-tur1` (aşama 3'te durdu) analize
GİRMEZ (yalnız bütçe sayacında). Ön-uçuş (900/901) ve duman koşumları analize girmez. Seed seçimi yok: kartın tanımladığı bloğun TAMAMI.
Hedef veri (tiny|in32|imagenet) ve test dosyaları açılmaz (ad süzgeci + metrics'te test_* görülürse durur).

Çıktı: sonuclar/tahlil-tur1/*.csv + ozet.json. Kullanım: "$PY" scripts/tahlil_tur1.py
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
from istatistik import eslestirilmis_t, t_cdf, t_ppf, holm, betainc, seed_sayisi, bootstrap_ga, wilcoxon  # noqa: E402
from hata_kirilim import kalibrasyon, stdout_egri  # noqa: E402

CIK = WS / "sonuclar" / "tahlil-tur1"
CIK.mkdir(parents=True, exist_ok=True)
YASAK = re.compile(r"tiny|in32|imagenet", re.I)
KUYRUKLAR = ("k4-tur1-v2", "k4-tur1-dogrulama", "k4-h05-kontrol", "k4-tur1")

S_TARAMA = list(range(100, 105))
S_DOGR = list(range(200, 215))
S_HEPSI = S_TARAMA + S_DOGR
T94 = 52.42
DT_TTA = 0.953 - 0.434        # H07b kartı (butce_kalibrasyon.json)
R_C10 = 0.1068                # H03b kartı
H03_SEV = {"H03_ep0p5x": 0.5, "H03_ep0p75x": 0.75, "H03_ep1p5x": 1.5, "H03_ep2x": 2.0, "H03_ep3x": 3.0}
H05_SEV = {"H05_hl0p25": 0.25, "H05_hl0p5": 0.5, "H05_hl2": 2.0, "H05_hl4": 4.0, "H05_hl10": 10.0}
BEKLENEN_SURE = {"B0_ab94": T94, "H03_ep0p5x": 26.88, "H03_ep0p75x": 39.90, "H03_ep1p5x": 78.73, "H03_ep2x": 104.65,
                 "H03_ep3x": 156.50, "H09_b512_T94": 52.458, "H09_b512_ep9p9": 49.00,
                 **{k: T94 for k in H05_SEV}}


# ───────────── koşum toplama ─────────────
def topla():
    rows = []
    for d in sorted((WS / "runs").iterdir()):
        if not d.is_dir() or YASAK.search(d.name) or not d.name.startswith("20261019-"):
            continue
        cf = d / "config.json"
        if not cf.exists():
            continue
        c = json.loads(cf.read_text(encoding="utf-8"))
        if c.get("kuyruk") not in KUYRUKLAR:
            continue
        dn = json.loads((d / ".done").read_text(encoding="utf-8")) if (d / ".done").exists() else {}
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8")) if (d / "metrics.json").exists() else {}
        if any(k.startswith("test_") for k in m):
            raise SystemExit(f"TEST METRİĞİ GÖRÜLDÜ: {d.name} — kilit ihlali, dur")
        rows.append({"dir": d, "run": d.name, "kuyruk": c["kuyruk"], "asama": c.get("asama"), "var": c["varyant"],
                     "seed": int(c["seed"]), "rc": dn.get("rc"), "duvar": dn.get("sure_sn"), "bas": c.get("baslangic"),
                     "bit": dn.get("bitis"), **{k: m.get(k) for k in ("val_acc", "val_acc_notta", "val_nll", "val_ece",
                                                                         "egitim_sure_sn", "sure_gecerli", "adim", "epoch",
                                                                         "flop_tahmini", "varyant_sha256")}})
    return rows


def kol(rows, var, seedler, kuyruklar=("k4-tur1-v2", "k4-tur1-dogrulama")):
    out = {}
    for r in rows:
        if r["var"] == var and r["seed"] in seedler and r["kuyruk"] in kuyruklar and r["rc"] == 0:
            if r["seed"] in out:
                raise SystemExit(f"çift koşum {var} s{r['seed']}")
            out[r["seed"]] = r
    eksik = sorted(set(seedler) - set(out))
    if eksik:
        raise SystemExit(f"eksik seed {var}: {eksik}")
    return out


def ozet(x):
    x = np.asarray(x, float)
    n = x.size
    sd = float(x.std(ddof=1))
    h = t_ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"n": n, "ort": float(x.mean()), "std": sd, "ga_alt": float(x.mean() - h), "ga_ust": float(x.mean() + h)}


def es(a, b, alan="val_acc", f=None):
    """Seed-eşli fark a−b; t (iki yönlü p), GA."""
    ortak = sorted(set(a) & set(b))
    if f is None:
        d = np.array([a[s][alan] - b[s][alan] for s in ortak])
    else:
        d = np.array([f(a[s], b[s]) for s in ortak])
    r = eslestirilmis_t(d)
    h = t_ppf(0.975, r["df"]) * r["se"]
    r.update({"seedler": ortak, "ga_alt": r["ortalama"] - h, "ga_ust": r["ortalama"] + h, "d": d})
    return r


def tek_yon(d, mu0, yon):
    """Tek örneklem tek yönlü t. yon='buyuk': H1 ort > mu0; 'kucuk': H1 ort < mu0."""
    d = np.asarray(d, float)
    n = d.size
    se = d.std(ddof=1) / math.sqrt(n)
    t = (d.mean() - mu0) / se
    p = 1.0 - t_cdf(t, n - 1) if yon == "buyuk" else t_cdf(t, n - 1)
    return float(t), float(p)


def yaz_csv(ad, satirlar, alanlar=None):
    if not satirlar:
        return
    if alanlar is None:
        alanlar = []
        for s in satirlar:                      # bütün satırların anahtar birleşimi (sıra korunur)
            alanlar += [k for k in s if k not in alanlar]
    with open(CIK / ad, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader()
        for s in satirlar:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()})


def f_dagilimi_sf(F, d1, d2):
    """P(F_{d1,d2} > F) = I_{d2/(d2+d1F)}(d2/2, d1/2)."""
    return betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * F))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = topla()
    O = {}

    B0 = kol(rows, "B0_ab94", S_HEPSI)
    B0d = {s: B0[s] for s in S_DOGR}
    B0t = {s: B0[s] for s in S_TARAMA}
    err_B0 = 1.0 - np.mean([B0d[s]["val_acc"] for s in S_DOGR])          # ON-KAYIT §6: 200–214 ortalama hata
    O["err_B0_200_214"] = err_B0
    O["err_B0_20"] = 1.0 - np.mean([B0[s]["val_acc"] for s in S_HEPSI])

    KOLLAR = [("B0_ab94", S_HEPSI, "ebeveyn (tarama+doğrulama)")]
    KOLLAR += [(v, S_DOGR, "H03 eğri") for v in H03_SEV]
    KOLLAR += [(v, S_TARAMA, "H05 tarama") for v in H05_SEV]
    KOLLAR += [("H05_hl10", S_DOGR, "H05 doğrulama"), ("H09_b512_T94", S_HEPSI, "H09 karar (n=20)"),
               ("H09_b512_T94", S_DOGR, "H09 alt küme 200–214"), ("H09_b512_ep9p9", S_DOGR, "H09 ablasyon")]
    lb, ham = [], []
    veriler = {}
    for v, ss, rol in KOLLAR:
        k = kol(rows, v, ss)
        veriler[(v, tuple(ss))] = k
        acc = [k[s]["val_acc"] for s in ss]
        oz = ozet(acc)
        sure = [k[s]["egitim_sure_sn"] for s in ss]
        sg = all(k[s]["sure_gecerli"] == 1 for s in ss)
        med = float(np.median(sure))
        bek = BEKLENEN_SURE[v]
        sat = {"kol": v, "rol": rol, "seedler": f"{ss[0]}–{ss[-1]}" if ss in (S_TARAMA, S_DOGR) else "100–104∪200–214",
               "n": oz["n"], "val_acc_ort": oz["ort"], "val_acc_std": oz["std"],
               "notta_ort": float(np.mean([k[s]["val_acc_notta"] for s in ss])),
               "nll_ort": float(np.mean([k[s]["val_nll"] for s in ss])),
               "ece_ort": float(np.mean([k[s]["val_ece"] for s in ss])),
               "sure_medyan": med, "sure_beklenen": bek, "sure_oran": med / bek,
               "sure_gecerli_5": abs(med / bek - 1) <= 0.05 and sg, "sure_gecerli_hepsi1": sg,
               "adim": k[ss[0]]["adim"], "maks_val_acc": max(acc)}
        if v != "B0_ab94":
            r = es(k, B0)
            sat.update({"d_ort_pp": 100 * r["ortalama"], "d_std_pp": 100 * r["std"], "ga_alt_pp": 100 * r["ga_alt"],
                        "ga_ust_pp": 100 * r["ga_ust"], "t": r["t"], "p_iki": r["p"],
                        "p_tek_buyuk": 1.0 - t_cdf(r["t"], r["df"]),
                        "r_goreli": r["ortalama"] / err_B0,
                        "d_nll": float(np.mean([k[s]["val_nll"] - B0[s]["val_nll"] for s in ss])),
                        "d_ece": float(np.mean([k[s]["val_ece"] - B0[s]["val_ece"] for s in ss])),
                        "d_notta_pp": 100 * float(np.mean([k[s]["val_acc_notta"] - B0[s]["val_acc_notta"] for s in ss])),
                        "kolar_kor": float(np.corrcoef([k[s]["val_acc"] for s in ss], [B0[s]["val_acc"] for s in ss])[0, 1]),
                        "bit_ayni_seed": sum(1 for s in ss if k[s]["val_acc"] == B0[s]["val_acc"]
                                             and k[s]["val_nll"] == B0[s]["val_nll"])})
        lb.append(sat)
        for s in ss:
            ham.append({"kol": v, "rol": rol, "seed": s, "run": k[s]["run"], "val_acc": k[s]["val_acc"],
                        "val_acc_notta": k[s]["val_acc_notta"], "val_nll": k[s]["val_nll"], "val_ece": k[s]["val_ece"],
                        "egitim_sure_sn": k[s]["egitim_sure_sn"], "adim": k[s]["adim"],
                        "B0_val_acc": B0[s]["val_acc"], "fark_pp": 100 * (k[s]["val_acc"] - B0[s]["val_acc"]),
                        "B0_run": B0[s]["run"]})
    yaz_csv("leaderboard_tur1.csv", lb)
    yaz_csv("eslesik_kosumlar.csv", ham)
    O["leaderboard"] = lb

    # ───────────── H03 / H03b ─────────────
    H2 = veriler[("H03_ep2x", tuple(S_DOGR))]
    d2 = np.array([H2[s]["val_acc"] - B0d[s]["val_acc"] for s in S_DOGR])
    t_h03, p_h03 = tek_yon(d2, 0.0064, "buyuk")
    O["H03"] = {"n": 15, "d_ort_pp": 100 * d2.mean(), "d_std_pp": 100 * d2.std(ddof=1), "t_vs_0p64": t_h03, "p_tek": p_h03,
                "esik_pp": 0.94, "karar": "TUT" if (100 * d2.mean() > 0.94 and p_h03 < 0.05) else "ÖLDÜR"}
    r_s = np.array([((1 - B0d[s]["val_acc"]) - (1 - H2[s]["val_acc"])) / (1 - B0d[s]["val_acc"]) for s in S_DOGR])
    d_rel = 0.003 / err_B0
    t_b1, p_b1 = tek_yon(r_s, R_C10, "buyuk")
    t_b2, p_b2 = tek_yon(r_s, R_C10, "kucuk")
    lo = lambda a: math.log(a / (1 - a))  # noqa: E731
    dl = np.array([lo(H2[s]["val_acc"]) - lo(B0d[s]["val_acc"]) for s in S_DOGR])
    if r_s.mean() > R_C10 + d_rel and p_b1 < 0.05:
        kb = "TUT"
    elif r_s.mean() < R_C10 - d_rel and p_b2 < 0.05:
        kb = "ÖLDÜR (ters bozulma bulgusu)"
    else:
        kb = "ÖLDÜR"
    hr = r_s.std(ddof=1) / math.sqrt(15) * t_ppf(0.975, 14)
    O["H03b"] = {"n": 15, "r_ort": float(r_s.mean()), "r_std": float(r_s.std(ddof=1)), "r_ga": [float(r_s.mean() - hr), float(r_s.mean() + hr)],
                 "delta_rel": d_rel, "esik_ust": R_C10 + d_rel, "esik_alt": R_C10 - d_rel, "t_H0_r_le": t_b1, "p_H0_r_le": p_b1,
                 "t_H0_r_ge": t_b2, "p_H0_r_ge": p_b2, "dlogodds_ort": float(dl.mean()), "dlogodds_std": float(dl.std(ddof=1)),
                 "dlogodds_C10": 0.1198, "pp_karsiligi": float((r_s.mean() - R_C10) * err_B0 * 100), "karar": kb,
                 "gorulmemis": bool(r_s.mean() >= 0.358)}
    yaz_csv("h03b_r_seed.csv", [{"seed": s, "err_B0": 1 - B0d[s]["val_acc"], "err_2x": 1 - H2[s]["val_acc"], "r": float(r_s[i]),
                                 "dlogodds": float(dl[i])} for i, s in enumerate(S_DOGR)])
    # eğri (bütün seviyeler, 200–214)
    egri = []
    sev_sirasi = [("H03_ep0p5x", 0.5), ("H03_ep0p75x", 0.75), ("B0_ab94", 1.0), ("H03_ep1p5x", 1.5), ("H03_ep2x", 2.0), ("H03_ep3x", 3.0)]
    for v, x in sev_sirasi:
        k = B0d if v == "B0_ab94" else veriler[(v, tuple(S_DOGR))]
        acc = np.array([k[s]["val_acc"] for s in S_DOGR])
        nt = np.array([k[s]["val_acc_notta"] for s in S_DOGR])
        err = 1 - acc
        rr = np.array([((1 - B0d[s]["val_acc"]) - (1 - k[s]["val_acc"])) / (1 - B0d[s]["val_acc"]) for s in S_DOGR])
        egri.append({"seviye": x, "kol": v, "epoch_hyp": 9.9 * x, "sure_medyan": float(np.median([k[s]["egitim_sure_sn"] for s in S_DOGR])),
                     "flop_ort": float(np.mean([k[s]["flop_tahmini"] for s in S_DOGR])),
                     "val_acc_ort": float(acc.mean()), "val_acc_std": float(acc.std(ddof=1)), "err_ort": float(err.mean()),
                     "notta_ort": float(nt.mean()), "g_tta_pp": 100 * float((acc - nt).mean()), "g_tta_std_pp": 100 * float((acc - nt).std(ddof=1)),
                     "d_pp": 100 * float(acc.mean() - np.mean([B0d[s]["val_acc"] for s in S_DOGR])), "r_goreli_ort": float(rr.mean()),
                     "nll_ort": float(np.mean([k[s]["val_nll"] for s in S_DOGR])), "ece_ort": float(np.mean([k[s]["val_ece"] for s in S_DOGR]))})
    yaz_csv("h03_egri.csv", egri)
    O["H03_egri"] = egri

    # ───────────── H07b ─────────────
    g20 = np.array([B0[s]["val_acc"] - B0[s]["val_acc_notta"] for s in S_HEPSI])
    e_tta = []
    for s in S_DOGR:
        noktalar = []
        for v, x in sev_sirasi:
            k = B0d if v == "B0_ab94" else veriler[(v, tuple(S_DOGR))]
            assert k[s]["sure_gecerli"] == 1
            noktalar.append((math.log(k[s]["egitim_sure_sn"] - DT_TTA), k[s]["val_acc_notta"]))
        noktalar.sort()
        xs, ys = zip(*noktalar)
        f0 = float(np.interp(math.log(B0d[s]["egitim_sure_sn"]), xs, ys))
        e_tta.append({"seed": s, "val_acc_B0": B0d[s]["val_acc"], "f0": f0, "e_tta": B0d[s]["val_acc"] - f0,
                      "g": B0d[s]["val_acc"] - B0d[s]["val_acc_notta"]})
    e = np.array([x["e_tta"] for x in e_tta])
    te, pe_tut = tek_yon(e, -0.003, "kucuk")         # TUT yönü: ē < −0.3 pp
    tt0 = eslestirilmis_t(e)
    O["H07b"] = {"g_n": 20, "g_ort_pp": 100 * g20.mean(), "g_std_pp": 100 * g20.std(ddof=1),
                 "g_ga_pp": [100 * ozet(g20)["ga_alt"], 100 * ozet(g20)["ga_ust"]],
                 "e_n": 15, "e_ort_pp": 100 * e.mean(), "e_std_pp": 100 * e.std(ddof=1),
                 "e_ga_pp": [100 * ozet(e)["ga_alt"], 100 * ozet(e)["ga_ust"]],
                 "p_tut_yonu_tek": pe_tut, "p_iki_vs0": tt0["p"], "dt_tta": DT_TTA,
                 "karar": "TUT" if (e.mean() < -0.003 and pe_tut < 0.05) else "ÖLDÜR",
                 "gorulmemis": bool(100 * g20.mean() >= 3.56 or 100 * e.mean() >= 3.56 or g20.mean() <= 0)}
    yaz_csv("h07b_etta_seed.csv", e_tta)

    # ───────────── H05 ─────────────
    tar = []
    for v, m in H05_SEV.items():
        k = veriler[(v, tuple(S_TARAMA))]
        r = es(k, B0t)
        tar.append({"m": m, "kol": v, "n": 5, "d_ort_pp": 100 * r["ortalama"], "d_std_pp": 100 * r["std"],
                    "ga_alt_pp": 100 * r["ga_alt"], "ga_ust_pp": 100 * r["ga_ust"], "p_iki": r["p"],
                    "d_nll": float(np.mean([k[s]["val_nll"] - B0t[s]["val_nll"] for s in S_TARAMA])),
                    "d_ece": float(np.mean([k[s]["val_ece"] - B0t[s]["val_ece"] for s in S_TARAMA])),
                    "farklar_pp": " ".join(f"{100 * x:+.2f}" for x in r["d"])})
    tar.sort(key=lambda x: x["m"])
    yaz_csv("h05_tarama.csv", tar)
    best = max(tar, key=lambda x: x["d_ort_pp"])
    H5 = veriler[("H05_hl10", tuple(S_DOGR))]
    r5 = es(H5, B0d)
    O["H05"] = {"tarama": tar, "argmax_m": best["m"], "tarama_max_pp": best["d_ort_pp"],
                "tarama_karar": "ÖLDÜR" if best["d_ort_pp"] <= 0 else f"sürer → m={best['m']}",
                "dogr_n": 15, "dogr_d_pp": 100 * r5["ortalama"], "dogr_std_pp": 100 * r5["std"],
                "dogr_ga_pp": [100 * r5["ga_alt"], 100 * r5["ga_ust"]], "dogr_p_iki": r5["p"], "dogr_t": r5["t"],
                "karar_kural": "TUT" if (100 * r5["ortalama"] >= 0.3 and r5["p"] < 0.05) else "ÖLDÜR",
                "gorulmemis_d": bool(100 * r5["ortalama"] >= 2.0), "maks_acc": max(H5[s]["val_acc"] for s in S_DOGR),
                "n_seed_gt_2pp": int(sum(100 * x >= 2.0 for x in r5["d"])),
                "varyant_sha": sorted({H5[s]["varyant_sha256"] for s in S_DOGR} | {veriler[(v, tuple(S_TARAMA))][s]["varyant_sha256"] for v in H05_SEV for s in S_TARAMA})}
    # m=1 GPU kontrolü
    kon = [r for r in rows if r["kuyruk"] == "k4-h05-kontrol"]
    eb900 = [r for r in rows if r["kuyruk"] == "k4-tur1" and r["var"] == "B0_ab94" and r["seed"] == 900]
    if kon and eb900:
        O["H05_kontrol"] = {"kontrol_run": kon[0]["run"], "ebeveyn_run": eb900[0]["run"],
                            **{f"{a}_{b}": (kon[0][a] if b == "kon" else eb900[0][a]) for a in ("val_acc", "val_acc_notta", "val_nll", "val_ece")
                               for b in ("kon", "eb")}}
    # ───────────── H09 ─────────────
    H9 = veriler[("H09_b512_T94", tuple(S_HEPSI))]
    r9 = es(H9, B0)
    HA = veriler[("H09_b512_ep9p9", tuple(S_DOGR))]
    rA = es(HA, B0d)
    H9d = {s: H9[s] for s in S_DOGR}
    rTA = es(H9d, HA)                  # T94 − ep9.9 (aynı batch; yalnız +0.71 epoch / +62 adım / +3.5 s)
    r9d = es(H9d, B0d)
    O["H09"] = {"n": 20, "d_pp": 100 * r9["ortalama"], "std_pp": 100 * r9["std"], "ga_pp": [100 * r9["ga_alt"], 100 * r9["ga_ust"]],
                "p_iki": r9["p"], "t": r9["t"], "karar": "TUT" if (100 * r9["ortalama"] >= 0.3 and r9["p"] < 0.05) else "ÖLDÜR",
                "sure_medyan": float(np.median([H9[s]["egitim_sure_sn"] for s in S_HEPSI])),
                "sure_bandi": [49.80, 55.04],
                "tarama_d_pp": 100 * es({s: H9[s] for s in S_TARAMA}, B0t)["ortalama"], "dogr_d_pp": 100 * r9d["ortalama"],
                "ablasyon": {"n": 15, "d_pp": 100 * rA["ortalama"], "std_pp": 100 * rA["std"], "ga_pp": [100 * rA["ga_alt"], 100 * rA["ga_ust"]],
                             "p_iki": rA["p"], "sure_medyan": float(np.median([HA[s]["egitim_sure_sn"] for s in S_DOGR])),
                             "adim": HA[S_DOGR[0]]["adim"],
                             "karar": "adım bileşeni VAR (Ψ adayı)" if (100 * rA["ortalama"] >= 0.3 and rA["p"] < 0.05) else "adım bileşeni YOK (Φ_T)"},
                "T94_eksi_ep9p9": {"d_pp": 100 * rTA["ortalama"], "std_pp": 100 * rTA["std"], "ga_pp": [100 * rTA["ga_alt"], 100 * rTA["ga_ust"]], "p_iki": rTA["p"]}}
    # H03 sınırına göre sınır fazlası (betimsel; 200–214)
    def sinir(s, t):
        pts = []
        for v, x in sev_sirasi:
            k = B0d if v == "B0_ab94" else veriler[(v, tuple(S_DOGR))]
            pts.append((math.log(k[s]["egitim_sure_sn"]), k[s]["val_acc"]))
        pts.sort()
        xs, ys = zip(*pts)
        return float(np.interp(math.log(t), xs, ys))
    for ad, K in (("H09_T94", H9d), ("H09_ep9p9", HA), ("H05_hl10", H5)):
        ex = np.array([K[s]["val_acc"] - sinir(s, K[s]["egitim_sure_sn"]) for s in S_DOGR])
        tt = eslestirilmis_t(ex)
        O.setdefault("sinir_fazlasi", {})[ad] = {"ort_pp": 100 * ex.mean(), "std_pp": 100 * ex.std(ddof=1), "p_iki": tt["p"]}
    # epoch eşdeğeri: H03 eğrisinde log-epoch eğimi (1× → 1.5×) ile +%7.2 epoch'un öngördüğü kazanç
    d15 = np.array([veriler[("H03_ep1p5x", tuple(S_DOGR))][s]["val_acc"] - B0d[s]["val_acc"] for s in S_DOGR])
    O["H09"]["epoch_payi_ongoru_pp"] = 100 * float(d15.mean()) * math.log(10.6128 / 9.9) / math.log(1.5)

    # ───────────── Holm (betimsel duyarlılık; ON-KAYIT §5 Holm'u K4'te tanımlamaz) ─────────────
    ph = {"H03 (mutlak, H0 Δ≤0.64)": O["H03"]["p_tek"], "H03b (göreli, H0 r≤0.1068)": O["H03b"]["p_H0_r_le"],
          "H07b (TUT yönü, H0 ē≥−0.3)": O["H07b"]["p_tut_yonu_tek"], "H09 (n=20, iki yönlü)": O["H09"]["p_iki"],
          "H05 doğrulama (n=15, iki yönlü)": O["H05"]["dogr_p_iki"]}
    hl5 = holm(ph)
    ph6 = dict(ph)
    ph6["H09 ablasyon (n=15, iki yönlü)"] = O["H09"]["ablasyon"]["p_iki"]
    hl6 = holm(ph6)
    hs = [{"test": k, "p": v, "p_holm_5": hl5[k]["p_holm"] if k in hl5 else None, "red_5": hl5[k]["red"] if k in hl5 else None,
           "p_holm_6": hl6[k]["p_holm"], "red_6": hl6[k]["red"]} for k, v in ph6.items()]
    yaz_csv("holm_tur1.csv", hs)
    O["holm"] = hs

    # ───────────── σ_d yeniden ölçüm ─────────────
    sig = []
    cift = [("H05_hl10", S_DOGR), ("H09_b512_T94", S_HEPSI), ("H09_b512_ep9p9", S_DOGR)] + [(v, S_DOGR) for v in H03_SEV]
    for v, ss in cift:
        k = veriler[(v, tuple(ss))]
        r = es(k, B0)
        sig.append({"cift": f"{v} − B0_ab94", "n": r["n"], "df": r["df"], "sd_d_pp": 100 * r["std"],
                    "sd_kol_pp": 100 * float(np.std([k[s]["val_acc"] for s in ss], ddof=1)),
                    "sd_B0_pp": 100 * float(np.std([B0[s]["val_acc"] for s in ss], ddof=1)),
                    "kor": float(np.corrcoef([k[s]["val_acc"] for s in ss], [B0[s]["val_acc"] for s in ss])[0, 1])})
    num = sum(s["df"] * (s["sd_d_pp"] ** 2) for s in sig)
    den = sum(s["df"] for s in sig)
    havuz_d = math.sqrt(num / den)
    sig_ana = [s for s in sig if s["cift"].split(" ")[0] in ("H05_hl10", "H09_b512_T94", "H03_ep2x")]
    havuz_d3 = math.sqrt(sum(s["df"] * s["sd_d_pp"] ** 2 for s in sig_ana) / sum(s["df"] for s in sig_ana))
    yaz_csv("sigma_d.csv", sig)
    # ON-KAYIT §5 mekanik kural: hücre run-std (df ≥ 14): B0@T94 (20), ½T94 ≈ H03 0.5× (15), 2T94 ≈ H03 2× (15)
    hucre = [("B0_ab94 @T_94 (100–104∪200–214)", [B0[s]["val_acc"] for s in S_HEPSI]),
             ("H03_ep0p5x @½T_94 (200–214)", [veriler[("H03_ep0p5x", tuple(S_DOGR))][s]["val_acc"] for s in S_DOGR]),
             ("H03_ep2x @2T_94 (200–214)", [veriler[("H03_ep2x", tuple(S_DOGR))][s]["val_acc"] for s in S_DOGR])]
    hc = []
    for ad, x in hucre:
        x = np.asarray(x)
        hc.append({"hucre": ad, "n": x.size, "df": x.size - 1, "sd_pp": 100 * float(x.std(ddof=1))})
    for i, h in enumerate(hc):
        diger = [hc[j] for j in range(len(hc)) if j != i]
        dfr = sum(d["df"] for d in diger)
        vr = sum(d["df"] * d["sd_pp"] ** 2 for d in diger) / dfr
        F = h["sd_pp"] ** 2 / vr
        h.update({"F_vs_diger": F, "p_F_tek": f_dagilimi_sf(F, h["df"], dfr), "esik": 0.05 / len(hc)})
    s_star = math.sqrt(sum(h["df"] * h["sd_pp"] ** 2 for h in hc) / sum(h["df"] for h in hc))
    buyuk = [h for h in hc if h["p_F_tek"] < h["esik"]]
    if buyuk:
        s_star = max(h["sd_pp"] for h in buyuk)
    sig_d_hat = math.sqrt(2) * s_star
    n_hat = seed_sayisi(sig_d_hat / 100)["n"]
    O["sigma"] = {"ciftler": sig, "havuz_sd_d_pp_hepsi": havuz_d, "havuz_sd_d_pp_3ana": havuz_d3, "hucreler": hc,
                  "s_star_pp": s_star, "sigma_d_hat_pp": sig_d_hat, "n_hat": n_hat,
                  "n_hat_ampirik_sd_d": seed_sayisi(havuz_d / 100)["n"],
                  "n_K5": 40 if n_hat <= 40 else f"n̂={n_hat} > 40 → kullanıcıya bildir"}
    yaz_csv("sigma_hucre.csv", hc)

    # ───────────── H_P5 güç (ölçülmüş err ve hücre std'leriyle) ─────────────
    import guc_hesabi as G
    rng = np.random.default_rng(20261019)
    e_y = 1 - np.mean(hucre[1][1]); e_i = 1 - np.mean(hucre[2][1])
    s_y = np.std(hucre[1][1], ddof=1); s_i = np.std(hucre[2][1], ddof=1)
    sim = 200000
    e0a = rng.normal(e_y, s_y, sim); e2a = rng.normal(e_y, s_y, sim)
    e0b = rng.normal(e_i, s_i, sim); e2b = rng.normal(e_i, s_i, sim)
    sd5 = float((((e0a - e2a) / e0a) - ((e0b - e2b) / e0b)).std(ddof=1))
    sd5_havuz = None
    G.ERR_YARIM, G.ERR_IKI = float(e_y), float(e_i)
    G.SIGMA_RUN = s_star / 100
    sd5_havuz = G.hp5_sd(rng)[0]
    hp5 = {"err_yarimT_olculen": float(e_y), "err_ikiT_olculen": float(e_i), "sd_yarimT_pp": 100 * float(s_y), "sd_ikiT_pp": 100 * float(s_i),
           "delta_rel": G.DELTA_REL, "sd_d_rel_hucre": sd5, "sd_d_rel_s_star": sd5_havuz}
    for ad, sdv in (("hucre", sd5), ("s_star", sd5_havuz)):
        tg, bg, _ = G.guc_mc(40, sdv, G.DELTA_REL, G.DELTA_REL, rng, 20000, ga_ornek=0)
        hp5[f"guc_t_n40_{ad}"] = tg
        hp5[f"guc_birlesik_n40_{ad}"] = bg
        hp5[f"mde_birlesik_rel_n40_{ad}"] = G.mde_birlesik(40, sdv, G.DELTA_REL, rng, 20000)
        hp5[f"formul_n_{ad}"] = seed_sayisi(sdv, delta=G.DELTA_REL)["n"]
        for n_ in (74,):
            tg2, bg2, _ = G.guc_mc(n_, sdv, G.DELTA_REL, G.DELTA_REL, rng, 20000, ga_ornek=0)
            hp5[f"guc_birlesik_n{n_}_{ad}"] = bg2
    # ilgili ölçülmüş B0 Λ eğrisi: H03 eğrisinden B0'ın göreli bütçe kazancı (betimsel)
    O["H_P5_guc"] = hp5
    # K5 n=40 çift-karşılaştırma gücü ölçülmüş σ̂_d ile
    tg, bg, _ = G.guc_mc(40, sig_d_hat / 100, 0.003, 0.003, rng, 20000, ga_ornek=0)
    O["cift_guc_n40_sigma_hat"] = {"guc_t": tg, "guc_birlesik": bg, "mde_birlesik_pp": 100 * G.mde_birlesik(40, sig_d_hat / 100, 0.003, rng, 20000)}

    # ───────────── bütçe ─────────────
    from datetime import datetime
    bt = []
    for q in KUYRUKLAR:
        rr = [r for r in rows if r["kuyruk"] == q]
        if not rr:
            continue
        bas = min(datetime.fromisoformat(r["bas"]) for r in rr)
        bit = max(datetime.fromisoformat(r["bit"]) for r in rr if r["bit"])
        bt.append({"kuyruk": q, "kosum": len(rr), "rc0": sum(r["rc"] == 0 for r in rr), "duvar_toplam_sa": sum(r["duvar"] or 0 for r in rr) / 3600,
                   "kuyruk_acikligi_sa": (bit - bas).total_seconds() / 3600, "ilk": bas.isoformat(), "son": bit.isoformat(),
                   "egitim_sure_toplam_sa": sum(r["egitim_sure_sn"] or 0 for r in rr) / 3600,
                   "analiz_disi_duvar_sa": sum((r["duvar"] or 0) for r in rr if r["seed"] >= 900 or "duman" in r["var"] or q in ("k4-tur1", "k4-h05-kontrol")) / 3600})
    yaz_csv("butce_tur1.csv", bt)
    O["butce"] = bt

    # ───────────── mekanizma (preds.pt; 200–214) ─────────────
    cc = torch.load(WS / "data" / "hazir" / "cifar100" / "coarse.pt", map_location="cpu", weights_only=False)
    f2c = np.asarray(cc["fine_to_coarse"])
    cnames = list(cc["coarse_classes"])
    del cc
    def pr(r):
        p = torch.load(r["dir"] / "preds.pt", map_location="cpu", weights_only=False)
        z = p["logits_tta"].float().numpy()
        y = p["labels"].numpy()
        idx = p["idx"].numpy()
        return z, y, idx, p["classes"]
    mek_kollar = {"B0_ab94": B0d, "H05_hl10": H5, "H09_b512_T94": H9d, "H09_b512_ep9p9": HA, "H03_ep2x": H2}
    kal, sinif, sup, fixbr = [], {}, {}, []
    bazidx = None
    for ad, K in mek_kollar.items():
        for s in S_DOGR:
            z, y, idx, classes = pr(K[s])
            if bazidx is None:
                bazidx = idx
            assert np.array_equal(idx, bazidx), "val indisleri seed/kol arasında farklı"
            k = kalibrasyon(z, y)
            pred = z.argmax(1)
            dog = pred == y
            assert abs(dog.mean() - K[s]["val_acc"]) < 1e-3, (ad, s, dog.mean(), K[s]["val_acc"])
            zn = np.linalg.norm(z, axis=1)
            zc = z - z.mean(1, keepdims=True)
            yanlis = ~dog
            ic = (f2c[pred] == f2c[y]) & yanlis
            pc = np.bincount(pred, minlength=100)
            pq = pc / pc.sum()
            kal.append({"kol": ad, "seed": s, "acc": k["acc"], "nll": k["nll"], "ece15": k["ece15"], "ort_guven": k["ort_guven"],
                        "guven_eksi_acc": k["guven_eksi_acc"], "T_opt": k["T_opt"], "nll_T_opt": k["nll_T_opt"],
                        "logit_bosluk_dogru_medyan": k["logit_bosluk_dogru_medyan"], "logit_norm_ort": float(zn.mean()),
                        "logit_std_ort": float(zc.std(1).mean()), "p_dogru_ort": k["p_dogru_sinif_ort"],
                        "hata_ic_pay": float(ic.sum() / max(yanlis.sum(), 1)), "hata_ic_oran": float(ic.mean()),
                        "hata_aras_oran": float((yanlis & ~ic).mean()),
                        "tahmin_sayi_std": float(pc.std()), "tahmin_sayi_min": int(pc.min()), "tahmin_az25_sinif": int((pc < 25).sum()),
                        "tahmin_entropi_norm": float(-(pq[pq > 0] * np.log(pq[pq > 0])).sum() / math.log(100))})
            sinif.setdefault(ad, []).append(np.array([dog[y == c].mean() for c in range(100)]))
            sup.setdefault(ad, []).append(np.array([dog[f2c[y] == c].mean() for c in range(20)]))
            if ad == "B0_ab94":
                continue
            # düzelen/bozulan (aynı seed B0'a göre)
            zb, yb, _, _ = pr(B0d[s])
            db = zb.argmax(1) == yb
            fixbr.append({"kol": ad, "seed": s, "duzelen": int((~db & dog).sum()), "bozulan": int((db & ~dog).sum()),
                          "net": int((~db & dog).sum() - (db & ~dog).sum())})
    yaz_csv("mekanizma_kalibrasyon_seed.csv", kal)
    yaz_csv("mekanizma_duzelen_bozulan.csv", fixbr)
    mk = []
    for ad in mek_kollar:
        xs = [x for x in kal if x["kol"] == ad]
        sat = {"kol": ad, "n": len(xs)}
        for a in ("acc", "nll", "ece15", "ort_guven", "guven_eksi_acc", "T_opt", "nll_T_opt", "logit_bosluk_dogru_medyan",
                  "logit_norm_ort", "logit_std_ort", "p_dogru_ort", "hata_ic_pay", "hata_ic_oran", "hata_aras_oran",
                  "tahmin_sayi_std", "tahmin_sayi_min", "tahmin_az25_sinif", "tahmin_entropi_norm"):
            v = np.array([x[a] for x in xs])
            sat[a] = float(v.mean())
            if ad != "B0_ab94":
                b = np.array([x[a] for x in kal if x["kol"] == "B0_ab94"])
                dd = v - b
                sat[f"d_{a}"] = float(dd.mean())
                sat[f"p_{a}"] = eslestirilmis_t(dd)["p"] if dd.std() > 0 else float("nan")
        fb = [x for x in fixbr if x["kol"] == ad]
        if fb:
            sat["duzelen_ort"] = float(np.mean([x["duzelen"] for x in fb]))
            sat["bozulan_ort"] = float(np.mean([x["bozulan"] for x in fb]))
        mk.append(sat)
    yaz_csv("mekanizma_kalibrasyon.csv", mk)
    O["mekanizma"] = mk
    # sınıf / süper-sınıf
    B0c = np.mean(sinif["B0_ab94"], 0)
    B0sc = np.mean(sup["B0_ab94"], 0)
    sk, sc = [], []
    O["sinif"] = {}
    for ad in mek_kollar:
        if ad == "B0_ab94":
            continue
        dc = np.mean(sinif[ad], 0) - B0c
        dsc = np.mean(sup[ad], 0) - B0sc
        ra = np.argsort(np.argsort(B0c)); rb = np.argsort(np.argsort(dc))
        sp = float(np.corrcoef(ra, rb)[0, 1])
        pr_ = float(np.corrcoef(B0c, dc)[0, 1])
        sira = np.argsort(B0c)
        zor = sira[:25]; kolay = sira[-25:]
        poz = dc[dc > 0].sum()
        O["sinif"][ad] = {"spearman_B0acc_vs_d": sp, "pearson_B0acc_vs_d": pr_, "d_zor25_pp": 100 * float(dc[zor].mean()),
                          "d_kolay25_pp": 100 * float(dc[kolay].mean()), "d_orta50_pp": 100 * float(dc[sira[25:75]].mean()),
                          "sinif_arti_sayisi": int((dc > 0).sum()), "sinif_eksi_sayisi": int((dc < 0).sum()),
                          "en_cok_artan": [(classes[i], round(100 * float(dc[i]), 2)) for i in np.argsort(-dc)[:5]],
                          "en_cok_azalan": [(classes[i], round(100 * float(dc[i]), 2)) for i in np.argsort(dc)[:5]],
                          "superclass": sorted([(cnames[c], round(100 * float(dsc[c]), 2), round(100 * float(B0sc[c]), 1)) for c in range(20)],
                                               key=lambda x: -x[1])}
        for i in range(100):
            sk.append({"kol": ad, "sinif": classes[i], "superclass": cnames[f2c[i]], "B0_acc": float(B0c[i]), "d_pp": 100 * float(dc[i])})
        for c in range(20):
            sc.append({"kol": ad, "superclass": cnames[c], "B0_acc": float(B0sc[c]), "d_pp": 100 * float(dsc[c])})
    yaz_csv("mekanizma_sinif.csv", sk)
    yaz_csv("mekanizma_superclass.csv", sc)

    # H05 tarama kalibrasyonu (metrics; m eğrisi)
    O["H05_tarama_kal"] = [{"m": t["m"], "d_nll": t["d_nll"], "d_ece": t["d_ece"]} for t in tar]
    # son-batch train doğruluğu (stdout) — eksik uyum göstergesi
    tr = {}
    for ad, K in mek_kollar.items():
        v, L = [], []
        for s in S_DOGR:
            eg, _ = stdout_egri(K[s]["dir"])
            if eg:
                v.append(eg[-1][2])  # (epoch, kayıp, train_acc[son batch]) — bu kuyruklarda TTA sütunu boş → sayi[-4]=kayıp
                L.append(eg[-1][1])
        tr[ad] = {"n": len(v), "son_batch_train_acc_ort": float(np.mean(v)) if v else None,
                  "son_batch_train_kayip_ort": float(np.mean(L)) if L else None}
    O["train_son_batch"] = tr

    (CIK / "ozet.json").write_text(json.dumps(O, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                  encoding="utf-8")
    print(json.dumps({k: O[k] for k in ("err_B0_200_214", "H03", "H03b", "H07b", "H09", "sinir_fazlasi")}, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: O[k] for k in ("H05", "holm", "sigma", "H_P5_guc", "cift_guc_n40_sigma_hat", "butce", "train_son_batch")},
                     ensure_ascii=False, indent=1, default=str))
    print(json.dumps({"mekanizma": O["mekanizma"], "sinif": O["sinif"], "H05_kontrol": O.get("H05_kontrol")}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()

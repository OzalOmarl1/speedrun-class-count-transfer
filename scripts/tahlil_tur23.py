# -*- coding: utf-8 -*-
"""
tahlil_tur23.py — K4c tur 2 + tur 3 RESMÎ tahlili (deney-tahlilci, mod 2). GPU'suz, salt-okunur. YALNIZ CIFAR-100 VAL koşumları.

Kartlar: H05b, H08, H02 (tur 2: k4-tur2-v2 + k4-tur2-dogrulama; k4-tur2 aşama 2'de durdu → yalnız ön-uçuş/sürüklenme kaydı),
H06, H04 (tur 3: k4-tur3). Ebeveyn / karşı kollar tur 1 koşumlarıdır (k4-tur1-v2, k4-tur1-dogrulama; yeniden koşulmadı).
Seed seçimi yok: kartın tanımladığı bloğun TAMAMI (eksik/çift seed → durur). Ön-uçuş (900/901), duman ve sürüklenme koşumları
karar analizine girmez (ayrı tabloda raporlanır). Hedef veri (tiny|in32|imagenet) dizinleri ad süzgeciyle açılmaz; metrics.json'da
test_* görülürse durur.

Her kartın karar kuralı kart dosyasındaki ön-kayıtlı metnin mekanik uygulamasıdır (bkz. sonuclar/tahlil-tur2-3.md §2).
Çıktı: sonuclar/tahlil-tur2-3/*.csv + ozet.json.   Kullanım: "$PY" scripts/tahlil_tur23.py
"""
import csv
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
from istatistik import eslestirilmis_t, t_cdf, t_ppf, holm, betainc, seed_sayisi, bootstrap_ga, wilcoxon  # noqa: E402
from hata_kirilim import kalibrasyon, stdout_egri  # noqa: E402
import guc_hesabi as G  # noqa: E402

CIK = WS / "sonuclar" / "tahlil-tur2-3"
CIK.mkdir(parents=True, exist_ok=True)
YASAK = re.compile(r"tiny|in32|imagenet", re.I)
K_TUR1 = ("k4-tur1-v2", "k4-tur1-dogrulama")
K_TUR2 = ("k4-tur2-duman", "k4-tur2", "k4-tur2-v2", "k4-tur2-dogrulama")
K_TUR3 = ("k4-tur3-duman", "k4-tur3")
KUYRUKLAR = K_TUR1 + K_TUR2 + K_TUR3

S_T = list(range(100, 105))
S_D = list(range(200, 215))
S_H = S_T + S_D
T94 = 52.42
BANT = (49.80, 55.04)                     # T_94 ±%5 (kuyruk kapısı)

H05B = {"H05b_hl20": 20.0, "H05b_hl40": 40.0}
H08 = {"H08_lr0p5x": 5.75, "H08_lr0p71x": 8.13, "H08_lr1p41x": 16.26, "H08_lr2x": 23.0}
H02 = {"H02_ls0p00": 0.0, "H02_ls0p05": 0.05, "H02_ls0p10": 0.10, "H02_ls0p30": 0.30, "H02_ls0p50": 0.50, "H02_ls0p714": 0.714}
H06 = {"H06_cut4": 4, "H06_cut8": 8}
H04 = {"H04_w0p75x": 0.75, "H04_w1p5x": 1.5, "H04_w2x": 2.0}
H04_SURE = {"H04_w0p75x": 39.35, "H04_w1p5x": 101.60, "H04_w2x": 139.64}   # kart / butce_kalibrasyon
H03_SEV = [("H03_ep0p5x", 0.5), ("H03_ep0p75x", 0.75), ("B0_ab94", 1.0), ("H03_ep1p5x", 1.5), ("H03_ep2x", 2.0), ("H03_ep3x", 3.0)]


# ───────────── koşum toplama ─────────────
def topla():
    rows = []
    for d in sorted((WS / "runs").iterdir()):
        if not d.is_dir() or YASAK.search(d.name) or not d.name.startswith(("20261019-", "20261020-")):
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
        mt = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        if mt:
            v = mt.get("veri", {})
            if isinstance(v, dict) and (v.get("veri") != "cifar100" or v.get("bolum") != "val"):
                raise SystemExit(f"CIFAR-100 val olmayan koşum: {d.name}")
        ter = mt.get("termal") or {}
        rows.append({"dir": d, "run": d.name, "kuyruk": c["kuyruk"], "asama": c.get("asama"), "var": c["varyant"],
                     "seed": int(c["seed"]), "rc": dn.get("rc"), "duvar": dn.get("sure_sn"), "bas": c.get("baslangic"),
                     "bit": dn.get("bitis"), "termal": ter.get("termal_durum"), "baska_surec": mt.get("gpu_baska_surec"),
                     "sure_neden": mt.get("sure_gecersiz_neden"),
                     **{k: m.get(k) for k in ("val_acc", "val_acc_notta", "val_nll", "val_ece", "egitim_sure_sn", "sure_gecerli",
                                              "adim", "epoch", "flop_tahmini", "param_sayisi", "gpu_bellek_tepe_mb",
                                              "gpu_bellek_ayrilan_tepe_mb", "varyant_sha256")}})
    return rows


def kol(rows, var, seedler, kuyruklar):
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


def es_d(d):
    d = np.asarray(d, float)
    r = eslestirilmis_t(d)
    h = t_ppf(0.975, r["df"]) * r["se"]
    r.update({"ga_alt": r["ortalama"] - h, "ga_ust": r["ortalama"] + h, "d": d})
    return r


def es(a, b, alan="val_acc"):
    ortak = sorted(set(a) & set(b))
    r = es_d([a[s][alan] - b[s][alan] for s in ortak])
    r["seedler"] = ortak
    return r


def yaz_csv(ad, satirlar):
    if not satirlar:
        return
    alanlar = []
    for s in satirlar:
        alanlar += [k for k in s if k not in alanlar]
    with open(CIK / ad, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader()
        for s in satirlar:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()})


def f_sf(F, d1, d2):
    return betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * F))


def satir(v, rol, k, ref, ref_ad, ss, bek):
    """Leaderboard satırı: kol k (seed→koşum) vs ref, seedler ss."""
    acc = [k[s]["val_acc"] for s in ss]
    oz = ozet(acc)
    sure = [k[s]["egitim_sure_sn"] for s in ss]
    med = float(np.median(sure))
    out = {"kol": v, "rol": rol, "karsi_kol": ref_ad, "seedler": f"{ss[0]}–{ss[-1]}", "n": oz["n"], "val_acc_ort": oz["ort"],
           "val_acc_std": oz["std"], "notta_ort": float(np.mean([k[s]["val_acc_notta"] for s in ss])),
           "nll_ort": float(np.mean([k[s]["val_nll"] for s in ss])), "ece_ort": float(np.mean([k[s]["val_ece"] for s in ss])),
           "sure_medyan": med, "sure_beklenen": bek, "sure_oran": med / bek,
           "sure_kosum_bant_disi": int(sum(abs(x / bek - 1) > 0.05 for x in sure)),
           "sure_gecerli_hepsi1": all(k[s]["sure_gecerli"] == 1 for s in ss),
           "termal_gecerli": sum(k[s]["termal"] == "GECERLI" for s in ss),
           "baska_surec_var": sum(bool(k[s]["baska_surec"]) for s in ss),
           "adim": k[ss[0]]["adim"], "maks_val_acc": max(acc), "min_val_acc": min(acc)}
    if ref is not None:
        r = es(k, ref)
        out.update({"d_ort_pp": 100 * r["ortalama"], "d_std_pp": 100 * r["std"], "ga_alt_pp": 100 * r["ga_alt"],
                    "ga_ust_pp": 100 * r["ga_ust"], "t": r["t"], "p_iki": r["p"],
                    "d_nll": float(np.mean([k[s]["val_nll"] - ref[s]["val_nll"] for s in ss])),
                    "d_ece": float(np.mean([k[s]["val_ece"] - ref[s]["val_ece"] for s in ss])),
                    "d_notta_pp": 100 * float(np.mean([k[s]["val_acc_notta"] - ref[s]["val_acc_notta"] for s in ss])),
                    "d_tta_kazanci_pp": 100 * float(np.mean([(k[s]["val_acc"] - k[s]["val_acc_notta"])
                                                             - (ref[s]["val_acc"] - ref[s]["val_acc_notta"]) for s in ss])),
                    "bit_ayni_seed": sum(1 for s in ss if k[s]["val_acc"] == ref[s]["val_acc"] and k[s]["val_nll"] == ref[s]["val_nll"]),
                    "farklar_pp": " ".join(f"{100 * x:+.2f}" for x in r["d"])})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = topla()
    O = {"zaman": datetime.now().isoformat(timespec="seconds")}

    # ───────────── ebeveyn / karşı kollar (tur 1) ─────────────
    B0 = kol(rows, "B0_ab94", S_H, K_TUR1)
    B0t = {s: B0[s] for s in S_T}
    B0d = {s: B0[s] for s in S_D}
    H5t = kol(rows, "H05_hl10", S_T, K_TUR1)
    H5d = kol(rows, "H05_hl10", S_D, K_TUR1)
    err_B0 = 1.0 - np.mean([B0d[s]["val_acc"] for s in S_D])
    O["err_B0_200_214"] = err_B0
    O["B0_100_104_ort"] = float(np.mean([B0t[s]["val_acc"] for s in S_T]))
    H03 = {v: (B0d if v == "B0_ab94" else kol(rows, v, S_D, K_TUR1)) for v, _ in H03_SEV}

    lb, ham = [], []

    def ekle(v, rol, k, ref, ref_ad, ss, bek):
        s_ = satir(v, rol, k, ref, ref_ad, ss, bek)
        if ref is not None and ref_ad.startswith("B0"):
            s_["r_goreli"] = s_["d_ort_pp"] / 100 / err_B0
        lb.append(s_)
        for s in ss:
            ham.append({"kol": v, "rol": rol, "seed": s, "run": k[s]["run"], "val_acc": k[s]["val_acc"],
                        "val_acc_notta": k[s]["val_acc_notta"], "val_nll": k[s]["val_nll"], "val_ece": k[s]["val_ece"],
                        "egitim_sure_sn": k[s]["egitim_sure_sn"], "sure_gecerli": k[s]["sure_gecerli"], "termal": k[s]["termal"],
                        "karsi_kol": ref_ad, "karsi_run": ref[s]["run"] if ref is not None else "",
                        "karsi_val_acc": ref[s]["val_acc"] if ref is not None else "",
                        "fark_pp": 100 * (k[s]["val_acc"] - ref[s]["val_acc"]) if ref is not None else ""})
        return s_

    # ───────────── H05b ─────────────
    h5b = {}
    tar5b = []
    for v, m in H05B.items():
        k = kol(rows, v, S_T, ("k4-tur2-v2",))
        h5b[v] = k
        s_ = ekle(v, "H05b tarama", k, H5t, "H05_hl10 (tur 1, 100–104)", S_T, T94)
        sb = satir(v, "H05b tarama vs B0", k, B0t, "B0_ab94", S_T, T94)
        tar5b.append({"m": m, "kol": v, "D_ort_pp": s_["d_ort_pp"], "D_std_pp": s_["d_std_pp"], "D_ga": [s_["ga_alt_pp"], s_["ga_ust_pp"]],
                      "D_p_iki": s_["p_iki"], "farklar_pp": s_["farklar_pp"], "delta_B0_pp": sb["d_ort_pp"],
                      "r_goreli_B0": sb["d_ort_pp"] / 100 / err_B0, "val_acc_ort": s_["val_acc_ort"], "val_acc_std": s_["val_acc_std"],
                      "maks_val_acc": s_["maks_val_acc"], "d_nll_vs_m10": s_["d_nll"], "d_ece_vs_m10": s_["d_ece"],
                      "iraksayan_seed": 0})
    # m=80: duman + ön-uçuş (koşulamadı)
    m80 = [r for r in rows if r["var"].startswith("H05b_hl80")]
    O["H05b_m80"] = [{"run": r["run"], "kuyruk": r["kuyruk"], "seed": r["seed"], "rc": r["rc"], "val_acc": r["val_acc"]} for r in m80]
    for r in m80:
        pj = r["dir"] / "progress.json"
        if pj.exists():
            O["H05b_m80"][[x["run"] for x in O["H05b_m80"]].index(r["run"])]["progress"] = json.loads(pj.read_text(encoding="utf-8"))
    ref900 = [r for r in rows if r["var"] in ("H05_hl10_surukleme",) and r["seed"] == 900]
    O["H05b_m80_duman_vs_m10_s900_pp"] = 100 * ([r for r in m80 if "duman" in r["var"]][0]["val_acc"] - ref900[0]["val_acc"])
    best5b = max(tar5b, key=lambda x: x["D_ort_pp"])
    k5b = "ÖLDÜR (tarama: max D̄ ≤ 0 → m*=10, a=1; doğrulama koşulmaz)" if best5b["D_ort_pp"] <= 0 else f"doğrulamaya → m={best5b['m']}"
    O["H05b"] = {"tarama": tar5b, "max_D_pp": best5b["D_ort_pp"], "argmax_m": best5b["m"], "karar": k5b,
                 "gorulmemis": any(t["D_ort_pp"] >= 2.0 or t["maks_val_acc"] >= 0.740 for t in tar5b),
                 "m10_logit_bosluk_tur1": 5.66, "ayirici_esik": 5.69}
    yaz_csv("h05b_tarama.csv", [{**t, "D_ga": f"[{t['D_ga'][0]:+.2f}, {t['D_ga'][1]:+.2f}]"} for t in tar5b])

    # ───────────── H08 ─────────────
    tar8 = []
    h8 = {}
    for v, lr in H08.items():
        k = kol(rows, v, S_T, ("k4-tur2-v2",))
        h8[v] = k
        s_ = ekle(v, "H08 tarama", k, B0t, "B0_ab94 (tur 1, 100–104)", S_T, T94)
        tar8.append({"lr": lr, "carpan": lr / 11.5, "kol": v, "d_ort_pp": s_["d_ort_pp"], "d_std_pp": s_["d_std_pp"],
                     "ga_alt_pp": s_["ga_alt_pp"], "ga_ust_pp": s_["ga_ust_pp"], "p_iki": s_["p_iki"], "d_nll": s_["d_nll"],
                     "d_ece": s_["d_ece"], "farklar_pp": s_["farklar_pp"]})
    tar8.sort(key=lambda x: x["lr"])
    yaz_csv("h08_tarama.csv", tar8)
    b8 = max(tar8, key=lambda x: x["d_ort_pp"])
    H8d = kol(rows, "H08_lr2x", S_D, ("k4-tur2-dogrulama",))
    s8 = ekle("H08_lr2x", "H08 doğrulama", H8d, B0d, "B0_ab94 (tur 1, 200–214)", S_D, T94)
    r8 = es(H8d, B0d)
    O["H08"] = {"tarama": tar8, "argmax": b8["kol"], "tarama_max_pp": b8["d_ort_pp"],
                "tarama_karar": "ÖLDÜR" if b8["d_ort_pp"] <= 0 else f"sürer → {b8['kol']}",
                "dogr_kol": "H08_lr2x", "dogr_n": 15, "dogr_d_pp": s8["d_ort_pp"], "dogr_std_pp": s8["d_std_pp"],
                "dogr_ga_pp": [s8["ga_alt_pp"], s8["ga_ust_pp"]], "dogr_p_iki": s8["p_iki"], "dogr_t": s8["t"],
                "wilcoxon_p": wilcoxon(r8["d"])["p"], "bootstrap_ga_pp": [100 * bootstrap_ga(r8["d"])[q] for q in ("alt", "ust")],
                "karar": "TUT" if (s8["d_ort_pp"] >= 0.3 and s8["p_iki"] < 0.05) else "ÖLDÜR",
                "kenar": b8["kol"] == "H08_lr2x", "gorulmemis": s8["d_ort_pp"] >= 2.0 or s8["maks_val_acc"] >= 0.793,
                "seed_d_ge_0p3": int(sum(100 * x >= 0.3 for x in r8["d"])), "seed_d_pos": int(sum(x > 0 for x in r8["d"]))}

    # ───────────── H02 ─────────────
    tar2 = []
    h2 = {}
    for v, e in H02.items():
        k = kol(rows, v, S_T, ("k4-tur2-v2",))
        h2[v] = k
        s_ = ekle(v, "H02 tarama", k, B0t, "B0_ab94 (tur 1, 100–104)", S_T, T94)
        tar2.append({"eps": e, "kol": v, "d_ort_pp": s_["d_ort_pp"], "d_std_pp": s_["d_std_pp"], "ga_alt_pp": s_["ga_alt_pp"],
                     "ga_ust_pp": s_["ga_ust_pp"], "p_iki": s_["p_iki"], "d_nll": s_["d_nll"], "d_ece": s_["d_ece"],
                     "d_notta_pp": s_["d_notta_pp"], "d_tta_kazanci_pp": s_["d_tta_kazanci_pp"], "farklar_pp": s_["farklar_pp"]})
    tar2.sort(key=lambda x: x["eps"])
    b2 = max(tar2, key=lambda x: x["d_ort_pp"])
    H2d = kol(rows, "H02_ls0p10", S_D, ("k4-tur2-dogrulama",))
    s2 = ekle("H02_ls0p10", "H02 doğrulama", H2d, B0d, "B0_ab94 (tur 1, 200–214)", S_D, T94)
    r2 = es(H2d, B0d)
    O["H02"] = {"tarama_max_pp": b2["d_ort_pp"], "argmax": b2["kol"],
                "tarama_karar": "ÖLDÜR" if b2["d_ort_pp"] <= 0 else f"sürer → {b2['kol']}",
                "dogr_kol": "H02_ls0p10", "dogr_d_pp": s2["d_ort_pp"], "dogr_std_pp": s2["d_std_pp"],
                "dogr_ga_pp": [s2["ga_alt_pp"], s2["ga_ust_pp"]], "dogr_p_iki": s2["p_iki"], "dogr_t": s2["t"],
                "wilcoxon_p": wilcoxon(r2["d"])["p"], "bootstrap_ga_pp": [100 * bootstrap_ga(r2["d"])[q] for q in ("alt", "ust")],
                "karar": "TUT" if (s2["d_ort_pp"] >= 0.3 and s2["p_iki"] < 0.05) else "ÖLDÜR",
                "gorulmemis": s2["d_ort_pp"] >= 1.2 or any(t["d_ort_pp"] >= 1.2 for t in tar2),
                "F3_714_geride_pp": b2["d_ort_pp"] - [t for t in tar2 if t["eps"] == 0.714][0]["d_ort_pp"]}

    # ───────────── H06 ─────────────
    tar6 = []
    h6 = {}
    for v, s_px in H06.items():
        k = kol(rows, v, S_T, ("k4-tur3",))
        h6[v] = k
        s_ = ekle(v, "H06 tarama", k, B0t, "B0_ab94 (tur 1, 100–104)", S_T, T94)
        tar6.append({"s": s_px, "kol": v, "d_ort_pp": s_["d_ort_pp"], "d_std_pp": s_["d_std_pp"], "ga_alt_pp": s_["ga_alt_pp"],
                     "ga_ust_pp": s_["ga_ust_pp"], "p_iki": s_["p_iki"], "d_nll": s_["d_nll"], "d_ece": s_["d_ece"],
                     "sure_medyan": s_["sure_medyan"],
                     "sure_artis_yuzde_vs_B0": 100 * (s_["sure_medyan"] / float(np.median([B0t[s]["egitim_sure_sn"] for s in S_T])) - 1),
                     "farklar_pp": s_["farklar_pp"]})
    yaz_csv("h06_tarama.csv", tar6)
    b6 = max(tar6, key=lambda x: x["d_ort_pp"])
    O["H06"] = {"tarama": tar6, "max_pp": b6["d_ort_pp"],
                "karar": "ÖLDÜR (tarama: max D̄ ≤ 0; doğrulama koşulmaz)" if b6["d_ort_pp"] <= 0 else f"doğrulamaya → {b6['kol']}"}

    # ───────────── H04 (sınır fazlası) ─────────────
    def sinir(s, x, eksen="sure"):
        pts = []
        for v, _ in H03_SEV:
            r = H03[v][s]
            assert r["sure_gecerli"] == 1
            pts.append((math.log(r["egitim_sure_sn"] if eksen == "sure" else r["flop_tahmini"]), r["val_acc"]))
        pts.sort()
        xs, ys = zip(*pts)
        lx = math.log(x)
        if lx < xs[0]:
            return float(ys[0] + (ys[1] - ys[0]) * (lx - xs[0]) / (xs[1] - xs[0])), True
        if lx > xs[-1]:
            return float(ys[-1] + (ys[-1] - ys[-2]) * (lx - xs[-1]) / (xs[-1] - xs[-2])), True
        return float(np.interp(lx, xs, ys)), False

    # seviye-ortalaması sınırı (şefin elle yaptığı yöntem; duyarlılık)
    ort_pts = sorted((math.log(np.mean([H03[v][s]["egitim_sure_sn"] for s in S_D])), np.mean([H03[v][s]["val_acc"] for s in S_D]))
                     for v, _ in H03_SEV)
    h4 = {}
    h4_seed, h4_oz = [], []
    p4 = {}
    for v, w in H04.items():
        k = kol(rows, v, S_D, ("k4-tur3",))
        h4[v] = k
        sr = ekle(v, "H04 (ham, vs B0)", k, B0d, "B0_ab94 (tur 1, 200–214)", S_D, H04_SURE[v])
        e, eF, eks, eksF = [], [], 0, 0
        for s in S_D:
            f, x = sinir(s, k[s]["egitim_sure_sn"])
            fF, xF = sinir(s, k[s]["flop_tahmini"], "flop")
            e.append(k[s]["val_acc"] - f)
            eF.append(k[s]["val_acc"] - fF)
            eks += x
            eksF += xF
            h4_seed.append({"kol": v, "seed": s, "run": k[s]["run"], "val_acc": k[s]["val_acc"], "egitim_sure_sn": k[s]["egitim_sure_sn"],
                            "f_s": f, "e_pp": 100 * (k[s]["val_acc"] - f), "ekstrapolasyon": x, "flop": k[s]["flop_tahmini"],
                            "f_s_flop": fF, "e_flop_pp": 100 * (k[s]["val_acc"] - fF), "flop_ekstrapolasyon": xF,
                            "B0_run": B0d[s]["run"], "sinir_runlari": ";".join(H03[vv][s]["run"] for vv, _ in H03_SEV if vv != "B0_ab94")})
        re_ = es_d(e)
        rF = es_d(eF)
        tmed = float(np.mean([k[s]["egitim_sure_sn"] for s in S_D]))
        xs, ys = zip(*ort_pts)
        e_ort_yontem = float(np.mean([k[s]["val_acc"] for s in S_D]) - np.interp(math.log(tmed), xs, ys))
        p4[v] = re_["p"]
        h4_oz.append({"kol": v, "w": w, "n": 15, "val_acc_ort": sr["val_acc_ort"], "val_acc_std": sr["val_acc_std"],
                      "ham_d_pp": sr["d_ort_pp"], "ham_ga": f"[{sr['ga_alt_pp']:+.2f}, {sr['ga_ust_pp']:+.2f}]", "ham_p": sr["p_iki"],
                      "sure_medyan": sr["sure_medyan"], "sure_beklenen": H04_SURE[v], "sure_oran": sr["sure_oran"],
                      "e_ort_pp": 100 * re_["ortalama"], "e_std_pp": 100 * re_["std"], "e_ga_alt_pp": 100 * re_["ga_alt"],
                      "e_ga_ust_pp": 100 * re_["ga_ust"], "e_t": re_["t"], "e_p_iki": re_["p"],
                      "e_wilcoxon_p": wilcoxon(re_["d"])["p"], "e_bootstrap_ga_pp": " ".join(f"{100 * bootstrap_ga(re_['d'])[q]:+.3f}" for q in ("alt", "ust")),
                      "e_seed_ge_2pp": int(sum(100 * x >= 2.0 for x in re_["d"])), "e_seed_ge_0p3": int(sum(100 * x >= 0.3 for x in re_["d"])),
                      "e_min_pp": 100 * float(min(re_["d"])), "e_maks_pp": 100 * float(max(re_["d"])),
                      "ekstrapolasyon_n": eks, "e_seviye_ort_yontemi_pp": 100 * e_ort_yontem,
                      "e_flop_ort_pp": 100 * rF["ortalama"], "e_flop_ga": f"[{100 * rF['ga_alt']:+.2f}, {100 * rF['ga_ust']:+.2f}]",
                      "flop_ekstrapolasyon_n": eksF, "flop_oran_vs_B0": float(np.mean([k[s]["flop_tahmini"] / B0d[s]["flop_tahmini"] for s in S_D])),
                      "flop_per_sn_oran_vs_B0": float(np.mean([(k[s]["flop_tahmini"] / k[s]["egitim_sure_sn"])
                                                               / (B0d[s]["flop_tahmini"] / B0d[s]["egitim_sure_sn"]) for s in S_D])),
                      "param_sayisi": k[S_D[0]]["param_sayisi"], "bellek_ayrilan_tepe_mb": max(k[s]["gpu_bellek_ayrilan_tepe_mb"] or 0 for s in S_D),
                      "d_nll": sr["d_nll"], "d_ece": sr["d_ece"], "d_notta_pp": sr["d_notta_pp"], "d_tta_kazanci_pp": sr["d_tta_kazanci_pp"],
                      "maks_val_acc": sr["maks_val_acc"]})
    hl4 = holm(p4)
    for x in h4_oz:
        x["e_p_holm3"] = hl4[x["kol"]]["p_holm"]
        x["seviye_tut"] = (x["e_ort_pp"] >= 0.3) and (x["e_p_holm3"] < 0.05)
    yaz_csv("h04_sinir_fazlasi_seed.csv", h4_seed)
    yaz_csv("h04_ozet.csv", h4_oz)
    tut4 = [x for x in h4_oz if x["seviye_tut"]]
    best4 = max(h4_oz, key=lambda x: x["e_ort_pp"])
    O["H04"] = {"seviyeler": h4_oz, "karar": "TUT" if tut4 else "ÖLDÜR", "tut_seviyeler": [x["kol"] for x in tut4],
                "argmax_e": best4["kol"], "w_yildiz": best4["w"],
                "gorulmemis_e_ge_2": any(x["e_ort_pp"] >= 2.0 for x in h4_oz), "gorulmemis_0793": any(x["maks_val_acc"] >= 0.793 for x in h4_oz),
                "sinir_seviye_ort": [(math.exp(a), b) for a, b in ort_pts]}
    # w2 − w1.5 (betimsel)
    rr = es_d([(h4["H04_w2x"][s]["val_acc"] - sinir(s, h4["H04_w2x"][s]["egitim_sure_sn"])[0])
               - (h4["H04_w1p5x"][s]["val_acc"] - sinir(s, h4["H04_w1p5x"][s]["egitim_sure_sn"])[0]) for s in S_D])
    O["H04"]["e_w2_eksi_w1p5"] = {"ort_pp": 100 * rr["ortalama"], "ga_pp": [100 * rr["ga_alt"], 100 * rr["ga_ust"]], "p": rr["p"]}

    yaz_csv("leaderboard_tur23.csv", lb)
    yaz_csv("eslesik_kosumlar.csv", ham)
    O["leaderboard"] = lb

    # ───────────── ön-uçuş / duman / sürüklenme ─────────────
    ou = []
    for r in rows:
        if r["kuyruk"] in K_TUR2 + K_TUR3 and (r["seed"] >= 900):
            ou.append({"kuyruk": r["kuyruk"], "asama": r["asama"], "var": r["var"], "seed": r["seed"], "run": r["run"], "rc": r["rc"],
                       "val_acc": r["val_acc"], "val_acc_notta": r["val_acc_notta"], "egitim_sure_sn": r["egitim_sure_sn"],
                       "sure_gecerli": r["sure_gecerli"]})
    yaz_csv("onucus_duman_surukleme.csv", ou)
    O["surukleme"] = [x for x in ou if "surukleme" in x["var"]]

    # ───────────── süre/termal denetimi (analize giren bütün tur 2–3 koşumları) ─────────────
    analiz = [h for h in ham if h["rol"] not in ()]
    O["sure_denetim"] = {"kosum": len({h["run"] for h in analiz}),
                         "sure_gecerli_0": sorted({h["run"] for h in analiz if h["sure_gecerli"] != 1}),
                         "termal_gecerli_degil": sorted({h["run"] for h in analiz if h["termal"] != "GECERLI"}),
                         "baska_surec": sorted({r["run"] for r in rows if r["kuyruk"] in K_TUR2 + K_TUR3 and r["baska_surec"]}),
                         "T94_kosum_bant_disi": sorted({h["run"] for h in analiz if not h["kol"].startswith("H04")
                                                        and not (BANT[0] <= h["egitim_sure_sn"] <= BANT[1])})}

    # ───────────── Holm (duyarlılık; K4 kararları ON-KAYIT §6'da Holm dışı) ─────────────
    t1 = json.loads((WS / "sonuclar" / "tahlil-tur1" / "ozet.json").read_text(encoding="utf-8"))
    ph23 = {"H08 doğrulama lr×2 (n=15, iki y.)": O["H08"]["dogr_p_iki"], "H02 doğrulama ε=0.1 (n=15, iki y.)": O["H02"]["dogr_p_iki"]}
    for x in h4_oz:
        ph23[f"H04 e {x['kol']} (n=15, iki y.)"] = x["e_p_iki"]
    hl23 = holm(ph23)
    phK4 = dict(ph23)
    for h in t1["holm"]:
        phK4[f"[tur1] {h['test']}"] = h["p"]
    hlK4 = holm(phK4)
    O["holm"] = [{"test": k, "p": v, "p_holm_tur23": hl23[k]["p_holm"] if k in hl23 else None,
                  "red_tur23": hl23[k]["red"] if k in hl23 else None, "p_holm_K4": hlK4[k]["p_holm"], "red_K4": hlK4[k]["red"]}
                 for k, v in phK4.items()]
    yaz_csv("holm_tur23.csv", O["holm"])

    # ───────────── mekanizma (preds.pt) ─────────────
    def pr(r):
        p = torch.load(r["dir"] / "preds.pt", map_location="cpu", weights_only=False)
        return p["logits_tta"].float().numpy(), p["labels"].numpy(), p["idx"].numpy()

    mek = []
    bazidx = None
    gruplar = [("B0_ab94", B0t, S_T), ("H05_hl10", H5t, S_T)] + [(v, h5b[v], S_T) for v in H05B] + \
              [(v, h8[v], S_T) for v in H08] + [(v, h2[v], S_T) for v in H02] + [(v, h6[v], S_T) for v in H06] + \
              [("B0_ab94", B0d, S_D), ("H08_lr2x", H8d, S_D), ("H02_ls0p10", H2d, S_D)] + [(v, h4[v], S_D) for v in H04]
    kalseed = {}
    for ad, K, ss in gruplar:
        for s in ss:
            z, y, idx = pr(K[s])
            if bazidx is None:
                bazidx = idx
            assert np.array_equal(idx, bazidx), "val indisleri farklı"
            kk = kalibrasyon(z, y)
            assert abs(kk["acc"] - K[s]["val_acc"]) < 1e-3, (ad, s, kk["acc"], K[s]["val_acc"])
            pc = np.bincount(z.argmax(1), minlength=100)
            eg, _ = stdout_egri(K[s]["dir"])
            kalseed[(ad, ss[0], s)] = {"nll": kk["nll"], "ece15": kk["ece15"], "guven_eksi_acc": kk["guven_eksi_acc"], "T_opt": kk["T_opt"],
                                       "bosluk": kk["logit_bosluk_dogru_medyan"], "norm": float(np.linalg.norm(z, axis=1).mean()),
                                       "tahmin_std": float(pc.std()), "tahmin_min": int(pc.min()),
                                       "train_acc_son": eg[-1][2] if eg else float("nan"), "train_kayip_son": eg[-1][1] if eg else float("nan")}
    for ad, K, ss in gruplar:
        blok = "100–104" if ss[0] == 100 else "200–214"
        xs = [kalseed[(ad, ss[0], s)] for s in ss]
        sat = {"kol": ad, "blok": blok, "n": len(ss)}
        for a in xs[0]:
            sat[a] = float(np.mean([x[a] for x in xs]))
        refad = "B0_ab94"
        if ad != "B0_ab94":
            for a in ("nll", "ece15", "bosluk", "norm", "train_acc_son"):
                d = np.array([kalseed[(ad, ss[0], s)][a] - kalseed[(refad, ss[0], s)][a] for s in ss])
                sat[f"d_{a}_vs_B0"] = float(d.mean())
                sat[f"p_{a}_vs_B0"] = eslestirilmis_t(d)["p"] if d.std() > 0 else float("nan")
        mek.append(sat)
    yaz_csv("mekanizma_kalibrasyon.csv", mek)
    O["mekanizma"] = mek

    # ───────────── σ̂_d (ON-KAYIT §5 mekanik kuralı + duyarlılık) ─────────────
    def kural(hucreler):
        hc = [{"hucre": a, "n": len(x), "df": len(x) - 1, "sd_pp": 100 * float(np.std(x, ddof=1))} for a, x in hucreler]
        for i, h in enumerate(hc):
            dg = [hc[j] for j in range(len(hc)) if j != i]
            dfr = sum(d["df"] for d in dg)
            vr = sum(d["df"] * d["sd_pp"] ** 2 for d in dg) / dfr
            F = h["sd_pp"] ** 2 / vr
            h.update({"F": F, "p_F": f_sf(F, h["df"], dfr), "esik": 0.05 / len(hc)})
        s_star = math.sqrt(sum(h["df"] * h["sd_pp"] ** 2 for h in hc) / sum(h["df"] for h in hc))
        buyuk = [h for h in hc if h["p_F"] < h["esik"]]
        if buyuk:
            s_star = max(h["sd_pp"] for h in buyuk)
        sd = math.sqrt(2) * s_star
        return hc, s_star, sd, seed_sayisi(sd / 100)["n"], [h["hucre"] for h in buyuk]

    acc = lambda K, ss: [K[s]["val_acc"] for s in ss]  # noqa: E731
    kural_h = [("B0_ab94 @T_94 (n=20)", acc(B0, S_H)), ("H03_ep0p5x @½T_94", acc(H03["H03_ep0p5x"], S_D)),
               ("H03_ep2x @2T_94", acc(H03["H03_ep2x"], S_D))]
    vekil = [("H05_hl10 200–214", acc(H5d, S_D)), ("H09_b512_T94 (n=20)", acc(kol(rows, "H09_b512_T94", S_H, K_TUR1), S_H)),
             ("H09_b512_ep9p9 200–214", acc(kol(rows, "H09_b512_ep9p9", S_D, K_TUR1), S_D)),
             ("H03_ep0p75x", acc(H03["H03_ep0p75x"], S_D)), ("H03_ep1p5x", acc(H03["H03_ep1p5x"], S_D)), ("H03_ep3x", acc(H03["H03_ep3x"], S_D)),
             ("H08_lr2x 200–214", acc(H8d, S_D)), ("H02_ls0p10 200–214", acc(H2d, S_D))] + \
            [(f"{v} 200–214", acc(h4[v], S_D)) for v in H04]
    sig = {}
    hc, ss_, sd_, nn_, bb = kural(kural_h)
    sig["kural_resmi"] = {"hucreler": hc, "s_star_pp": ss_, "sigma_d_hat_pp": sd_, "n_hat": nn_, "buyuk": bb}
    hcA, ssA, sdA, nA, bA = kural(kural_h + vekil)
    sig["kural_tum_K4_hucreleri"] = {"hucreler": hcA, "s_star_pp": ssA, "sigma_d_hat_pp": sdA, "n_hat": nA, "buyuk": bA}
    tek = []
    for a, x in vekil:
        h_, s1, d1, n1, b1 = kural(kural_h + [(a, x)])
        tek.append({"vekil_aday_hucre": a, "sd_vekil_pp": 100 * float(np.std(x, ddof=1)), "s_star_pp": s1, "sigma_d_hat_pp": d1,
                    "n_hat": n1, "F_buyuk": ";".join(b1)})
    sig["vekil_tek_tek"] = tek
    yaz_csv("sigma_hucre_resmi.csv", hc)
    yaz_csv("sigma_hucre_tum_K4.csv", hcA)
    yaz_csv("sigma_vekil_aday.csv", tek)
    # ampirik eşleştirilmiş σ_d (tur 2–3 çiftleri + tur 1)
    cift = []
    for x in lb:
        if "d_std_pp" in x and x["n"] >= 15:
            cift.append({"cift": f"{x['kol']} − {x['karsi_kol']}", "n": x["n"], "df": x["n"] - 1, "sd_d_pp": x["d_std_pp"]})
    for x in h4_oz:
        cift.append({"cift": f"{x['kol']} e (sınır fazlası)", "n": 15, "df": 14, "sd_d_pp": x["e_std_pp"]})
    for x in t1["sigma"]["ciftler"]:
        cift.append({"cift": "[tur1] " + x["cift"], "n": x["n"], "df": x["df"], "sd_d_pp": x["sd_d_pp"]})
    hv = math.sqrt(sum(c["df"] * c["sd_d_pp"] ** 2 for c in cift) / sum(c["df"] for c in cift))
    mx = max(cift, key=lambda c: c["sd_d_pp"])
    sig["ampirik_esli"] = {"ciftler": cift, "havuz_sd_d_pp": hv, "n_hat_havuz": seed_sayisi(hv / 100)["n"],
                           "en_kotu_cift": mx["cift"], "en_kotu_sd_d_pp": mx["sd_d_pp"], "n_hat_en_kotu": seed_sayisi(mx["sd_d_pp"] / 100)["n"]}
    yaz_csv("sigma_d_esli.csv", cift)
    # güç (guc_hesabi.py fonksiyonları)
    rng = np.random.default_rng(20261020)
    guc = {}
    for ad, sdv in (("resmi", sd_), ("tum_K4", sdA), ("vekil_en_kotu", max(t["sigma_d_hat_pp"] for t in tek)), ("planlama", 0.50)):
        tg, bg, _ = G.guc_mc(40, sdv / 100, 0.003, 0.003, rng, 20000, ga_ornek=0)
        guc[ad] = {"sigma_d_pp": sdv, "n_hat": seed_sayisi(sdv / 100)["n"], "guc_t_n40_etki0p3": tg, "guc_birlesik_n40_etki0p3": bg,
                   "mde_birlesik_n40_pp": 100 * G.mde_birlesik(40, sdv / 100, 0.003, rng, 20000)}
    sig["guc"] = guc
    O["sigma"] = sig

    # ───────────── bütçe ─────────────
    bt = []
    for q in K_TUR2 + K_TUR3:
        rr_ = [r for r in rows if r["kuyruk"] == q]
        if not rr_:
            continue
        bas = min(datetime.fromisoformat(r["bas"]) for r in rr_)
        bit = max(datetime.fromisoformat(r["bit"]) for r in rr_ if r["bit"])
        bt.append({"kuyruk": q, "kosum": len(rr_), "rc0": sum(r["rc"] == 0 for r in rr_), "rc_degil0": sum(r["rc"] != 0 for r in rr_),
                   "duvar_toplam_sa": sum(r["duvar"] or 0 for r in rr_) / 3600, "kuyruk_acikligi_sa": (bit - bas).total_seconds() / 3600,
                   "ilk": bas.isoformat(), "son": bit.isoformat(),
                   "analiz_disi_duvar_sa": sum((r["duvar"] or 0) for r in rr_ if r["seed"] >= 900) / 3600,
                   "analiz_kosum": sum(1 for r in rr_ if r["seed"] < 900 and r["rc"] == 0)})
    yaz_csv("butce_tur23.csv", bt)
    O["butce"] = bt

    (CIK / "ozet.json").write_text(json.dumps(O, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                  encoding="utf-8")
    pr_ = {k: O[k] for k in ("err_B0_200_214", "B0_100_104_ort", "H05b", "H05b_m80_duman_vs_m10_s900_pp", "H08", "H02", "H06", "H04",
                              "sure_denetim", "surukleme")}
    print(json.dumps(pr_, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({"holm": O["holm"], "sigma": {k: v for k, v in sig.items() if k not in ("ampirik_esli",)},
                      "ampirik": {k: v for k, v in sig["ampirik_esli"].items() if k != "ciftler"}, "butce": bt},
                     ensure_ascii=False, indent=1, default=str))
    print(json.dumps(mek, ensure_ascii=False, indent=0, default=str))


if __name__ == "__main__":
    main()

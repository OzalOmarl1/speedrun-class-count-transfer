# -*- coding: utf-8 -*-
"""
tahlil_tur4.py — K4c tur 4 (birleşim kartı H11) RESMÎ tahlili + ön-kayıtlı seçim kuralı S0–S3 (deney-tahlilci, mod 2).
GPU'suz (CUDA_VISIBLE_DEVICES="" önerilir; preds.pt map_location=cpu), salt-okunur. YALNIZ CIFAR-100 VAL koşumları.

Girdi: kuyruk `k4-tur4` aşama 3 (H11_{C,B,A}_{g05,g1,g2}, seed 300–314; 135 koşum). Duman (`k4-tur4-duman`), ön-uçuş (900/901) ve
sürüklenme (s900) koşumları karar analizine GİRMEZ (ayrı tablo). B0 vekil hücreleri (tur 1: B0_ab94 100–104 ∪ 200–214, H03_ep0p5x /
H03_ep2x 200–214) yalnız BETİMSEL ve EŞLEŞMEMİŞ karşılaştırmada kullanılır. Seed seçimi yok (eksik/çift seed → durur).
Hedef veri (tiny|in32|imagenet) dizinleri ad süzgeciyle açılmaz; metrics.json'da test_* görülürse durur.

Seçim kuralı (H11.md §3, KELİMESİ KELİMESİNE):
  S0 ıraksayan (val < 0.02 ya da sonlu değil) ya da süre bandını (G ±%5) kalıcı aşan aday düşer.
  S1 cari = C.  S2 B ⇔ D̄_T(B−C) ≥ +0.3 pp ∧ p < 0.05 ∧ Â(B−C) ≥ 0 → cari = B.
  S3 A ⇔ aynı üç koşul A − cari için → cari = A (S2 başarısız olsa da A, C'ye karşı sınanır).  R = cari.
  Â = G üzerinde log-T yamuk ortalaması (= ¼D(½T) + ½D(T) + ¼D(2T)). Holm uygulanmaz (duyarlılık olarak raporlanır).
σ̂_d: ON-KAYIT §5 mekanik kuralı muhur.sigma_kurali ile (B0 hücreleri + seçilen adayın @G hücreleri, 300–314).
Çıktı: sonuclar/tahlil-tur4/*.csv + ozet.json.   Kullanım: CUDA_VISIBLE_DEVICES="" "$PY" scripts/tahlil_tur4.py
"""
import csv
import json
import math
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
from istatistik import eslestirilmis_t, t_ppf, t_iki_yonlu_p, holm, seed_sayisi, bootstrap_ga, wilcoxon  # noqa: E402
from hata_kirilim import kalibrasyon, stdout_egri  # noqa: E402
import guc_hesabi as GH  # noqa: E402
import muhur as MU  # noqa: E402

CIK = WS / "sonuclar" / "tahlil-tur4"
CIK.mkdir(parents=True, exist_ok=True)
YASAK = re.compile(r"tiny|in32|imagenet", re.I)
K_TUR1 = ("k4-tur1-v2", "k4-tur1-dogrulama")
K_TUR4 = ("k4-tur4-duman", "k4-tur4")
S_T, S_D, S4 = list(range(100, 105)), list(range(200, 215)), list(range(300, 315))
GRID = (26.21, 52.42, 104.84)
GE = ("g05", "g1", "g2")
GAD = {"g05": "½T_94", "g1": "T_94", "g2": "2T_94"}
ADAY = ("C", "B", "A")
DELTA_PP = 0.3
IRAKSAMA = 0.02
# H11 kartı: vekil hata (err_B0), görülmemiş eşikleri (göreli r), beklenen aralıklar (pp) — kart §2, koşumdan önce yazıldı
ERR_KART = {"g05": 38.53, "g1": 30.48, "g2": 27.48}
R_ESIK = {"C": 0.119, "B": 0.178, "A": 0.27}
VAL_TAVAN = 0.793
VEKIL = {"g05": ("H03_ep0p5x", S_D), "g1": ("B0_ab94", S_T + S_D), "g2": ("H03_ep2x", S_D)}
BEKLENEN = [  # (ad, fark türü, G, alt, üst, kaynak)
    ("C − B0 vekili @T", "vekil", "C", "g1", 2.2, 2.6, "H11 §2 beklenen etki (H05 doğrulama GA)"),
    ("B − B0 vekili @T (nominal)", "vekil", "B", "g1", 2.41, 3.62, "H11 §2 (risk-düzeltilmiş alt +2.0)"),
    ("C − B0 vekili @½T", "vekil", "C", "g05", 1.0, 4.0, "H11 §2 bütçe etkileşimi"),
    ("C − B0 vekili @2T", "vekil", "C", "g2", 0.8, 2.4, "H11 §2 bütçe etkileşimi (küçülme)"),
    ("B − C @T", "esli", ("B", "C"), "g1", -0.4, 1.2, "H11 §2"),
    ("A − B @½T", "esli", ("A", "B"), "g05", -18.0, -8.0, "H11 §2"),
    ("A − B @T", "esli", ("A", "B"), "g1", -8.0, -3.0, "H11 §2"),
    ("A − B @2T", "esli", ("A", "B"), "g2", -1.0, 2.0, "H11 §2"),
]


# ───────────── koşum toplama ─────────────
def topla():
    rows = []
    for d in sorted((WS / "runs").iterdir()):
        if not d.is_dir() or YASAK.search(d.name) or not d.name.startswith(("20261019-", "20261020-", "20261025-")):
            continue
        cf = d / "config.json"
        if not cf.exists():
            continue
        c = json.loads(cf.read_text(encoding="utf-8"))
        if c.get("kuyruk") not in K_TUR1 + K_TUR4:
            continue
        dn = json.loads((d / ".done").read_text(encoding="utf-8")) if (d / ".done").exists() else {}
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8")) if (d / "metrics.json").exists() else {}
        if any(k.startswith("test_") for k in m):
            raise SystemExit(f"TEST METRİĞİ GÖRÜLDÜ: {d.name} — kilit ihlali, dur")
        mt = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        v = mt.get("veri", {}) if mt else {}
        if isinstance(v, dict) and mt and (v.get("veri") != "cifar100" or v.get("bolum") != "val"):
            raise SystemExit(f"CIFAR-100 val olmayan koşum: {d.name}")
        ter = mt.get("termal") or {}
        nan_log = False
        lg = d / "stdout.log"
        if c.get("kuyruk") in K_TUR4 and lg.exists():
            nan_log = bool(re.search(r"\bnan\b", lg.read_text(encoding="utf-8", errors="replace"), re.I))
        rows.append({"dir": d, "run": d.name, "kuyruk": c["kuyruk"], "asama": c.get("asama"), "var": c["varyant"],
                     "seed": int(c["seed"]), "rc": dn.get("rc"), "duvar": dn.get("sure_sn"), "bas": c.get("baslangic"),
                     "bit": dn.get("bitis"), "termal": ter.get("termal_durum"), "baska_surec": mt.get("gpu_baska_surec"),
                     "nan_log": nan_log, "hyp": c.get("komut", [])[-3] if c.get("komut") else None,
                     **{k: m.get(k) for k in ("val_acc", "val_acc_notta", "val_nll", "val_ece", "egitim_sure_sn", "sure_gecerli",
                                              "adim", "epoch", "epoch_hyp", "flop_tahmini", "param_sayisi", "gpu_bellek_tepe_mb",
                                              "gpu_bellek_ayrilan_tepe_mb", "varyant_sha256")}})
    return rows


def kol(rows, var, seedler, kuyruklar, asama=None):
    out = {}
    for r in rows:
        if r["var"] == var and r["seed"] in seedler and r["kuyruk"] in kuyruklar and r["rc"] == 0 and \
                (asama is None or r["asama"] == asama):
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
    bs = bootstrap_ga(d)
    r.update({"ga_alt": r["ortalama"] - h, "ga_ust": r["ortalama"] + h, "d": d, "wilcoxon_p": wilcoxon(d)["p"],
              "bs_alt": bs["alt"], "bs_ust": bs["ust"], "pozitif": int((d > 0).sum()), "ge_0p3": int((100 * d >= DELTA_PP).sum()),
              "le_m0p3": int((100 * d <= -DELTA_PP).sum())})
    return r


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    d = float(a.mean() - b.mean())
    h = t_ppf(0.975, df) * se
    return {"fark": d, "ga_alt": d - h, "ga_ust": d + h, "t": d / se, "df": df, "p": t_iki_yonlu_p(d / se, df)}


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


def a_hat(d05, d1, d2):
    """H_P4 aynası: A = Σ ½(Δ_i+Δ_{i+1})·log(T_{i+1}/T_i) / log(T_max/T_min) (G oranları 2 → ¼, ½, ¼)."""
    L = [math.log(GRID[1] / GRID[0]), math.log(GRID[2] / GRID[1])]
    return (0.5 * (d05 + d1) * L[0] + 0.5 * (d1 + d2) * L[1]) / sum(L)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = topla()
    O = {"zaman": datetime.now().isoformat(timespec="seconds"), "kaynak_betik": "scripts/tahlil_tur4.py"}

    # ───────────── H11 hücreleri (aşama 3, 300–314) ─────────────
    H = {(a, g): kol(rows, f"H11_{a}_{g}", S4, ("k4-tur4",), asama=3) for a in ADAY for g in GE}
    h11_tum = [r for r in rows if r["var"].startswith("H11_") and r["kuyruk"] in K_TUR4]
    O["kosum_sayilari"] = {"k4-tur4 aşama 3": sum(1 for r in rows if r["kuyruk"] == "k4-tur4" and r["asama"] == 3),
                           "k4-tur4 aşama 2 (ön-uçuş/sürüklenme)": sum(1 for r in rows if r["kuyruk"] == "k4-tur4" and r["asama"] == 2),
                           "k4-tur4-duman": sum(1 for r in rows if r["kuyruk"] == "k4-tur4-duman"),
                           "rc_degil_0": sorted(r["run"] for r in rows if r["kuyruk"] in K_TUR4 and r["rc"] != 0)}

    # ───────────── S0: ıraksama + süre bandı (her koşum) ─────────────
    s0 = {}
    for a in ADAY:
        ir, bant, sg, ter, bs, nanl = [], [], [], [], [], []
        for g, G in zip(GE, GRID):
            for s in S4:
                r = H[(a, g)][s]
                va = r["val_acc"]
                if va is None or not math.isfinite(va) or va < IRAKSAMA:
                    ir.append(r["run"])
                if r["nan_log"]:
                    nanl.append(r["run"])
                if abs(r["egitim_sure_sn"] / G - 1) > 0.05:
                    bant.append((r["run"], r["egitim_sure_sn"]))
                if r["sure_gecerli"] != 1:
                    sg.append(r["run"])
                if r["termal"] != "GECERLI":
                    ter.append(r["run"])
                if r["baska_surec"]:
                    bs.append(r["run"])
        s0[a] = {"iraksama": ir, "stdout_nan": nanl, "bant_disi": bant, "sure_gecerli_0": sg, "termal_degil": ter, "baska_surec": bs,
                 "dusur": bool(ir or bant)}
    # duman / ön-uçuş ıraksaması (bilgi; kural tam koşumlar için "herhangi bir seed")
    O["S0"] = s0
    adaylar = [a for a in ADAY if not s0[a]["dusur"]]

    # ───────────── hücre özetleri ─────────────
    hz = []
    for a in ADAY:
        for g, G in zip(GE, GRID):
            K = H[(a, g)]
            acc = [K[s]["val_acc"] for s in S4]
            oz = ozet(acc)
            sure = [K[s]["egitim_sure_sn"] for s in S4]
            hz.append({"aday": a, "G": GAD[g], "G_sn": G, "n": 15, "val_ort_pct": 100 * oz["ort"], "val_std_pp": 100 * oz["std"],
                       "ga_alt_pct": 100 * oz["ga_alt"], "ga_ust_pct": 100 * oz["ga_ust"], "min_pct": 100 * min(acc), "maks_pct": 100 * max(acc),
                       "notta_ort_pct": 100 * float(np.mean([K[s]["val_acc_notta"] for s in S4])),
                       "tta_kazanci_pp": 100 * float(np.mean([K[s]["val_acc"] - K[s]["val_acc_notta"] for s in S4])),
                       "nll_ort": float(np.mean([K[s]["val_nll"] for s in S4])), "ece_ort": float(np.mean([K[s]["val_ece"] for s in S4])),
                       "sure_medyan": float(np.median(sure)), "sure_min": min(sure), "sure_maks": max(sure),
                       "sure_oran_medyan": float(np.median(sure)) / G, "adim": K[S4[0]]["adim"], "epoch_hyp": K[S4[0]]["epoch_hyp"],
                       "param": K[S4[0]]["param_sayisi"], "bellek_ayrilan_tepe_mb": max(K[s]["gpu_bellek_ayrilan_tepe_mb"] or 0 for s in S4),
                       "flop_ort": float(np.mean([K[s]["flop_tahmini"] for s in S4])),
                       "varyant_sha_tek": len({K[s]["varyant_sha256"] for s in S4}) == 1,
                       "ilk_run": K[S4[0]]["run"], "son_run": K[S4[-1]]["run"]})
    yaz_csv("hucre_ozet.csv", hz)
    O["hucreler"] = hz

    # ───────────── eşleştirilmiş farklar ─────────────
    def fark(x, y, g):
        return es_d([H[(x, g)][s]["val_acc"] - H[(y, g)][s]["val_acc"] for s in S4])

    ciftler = [("B", "C"), ("A", "B"), ("A", "C")]
    ef, ham = [], []
    D = {}
    for x, y in ciftler:
        for g in GE:
            r = fark(x, y, g)
            D[(x, y, g)] = r
            Kx, Ky = H[(x, g)], H[(y, g)]
            ef.append({"cift": f"{x} − {y}", "G": GAD[g], "n": 15, "D_ort_pp": 100 * r["ortalama"], "D_std_pp": 100 * r["std"],
                       "ga_alt_pp": 100 * r["ga_alt"], "ga_ust_pp": 100 * r["ga_ust"], "t": r["t"], "p_iki": r["p"],
                       "wilcoxon_p": r["wilcoxon_p"], "bootstrap_ga_pp": f"[{100 * r['bs_alt']:+.3f}, {100 * r['bs_ust']:+.3f}]",
                       "seed_pozitif": r["pozitif"], "seed_ge_0p3": r["ge_0p3"], "seed_le_m0p3": r["le_m0p3"],
                       "d_nll": float(np.mean([Kx[s]["val_nll"] - Ky[s]["val_nll"] for s in S4])),
                       "d_ece": float(np.mean([Kx[s]["val_ece"] - Ky[s]["val_ece"] for s in S4])),
                       "d_notta_pp": 100 * float(np.mean([Kx[s]["val_acc_notta"] - Ky[s]["val_acc_notta"] for s in S4])),
                       "d_tta_kazanci_pp": 100 * float(np.mean([(Kx[s]["val_acc"] - Kx[s]["val_acc_notta"]) -
                                                                (Ky[s]["val_acc"] - Ky[s]["val_acc_notta"]) for s in S4])),
                       "bit_ayni_seed": sum(1 for s in S4 if Kx[s]["val_acc"] == Ky[s]["val_acc"] and Kx[s]["val_nll"] == Ky[s]["val_nll"]),
                       "farklar_pp": " ".join(f"{100 * v:+.2f}" for v in r["d"])})
            for s in S4:
                ham.append({"cift": f"{x} − {y}", "G": GAD[g], "seed": s, "run_x": Kx[s]["run"], "val_x": Kx[s]["val_acc"],
                            "run_y": Ky[s]["run"], "val_y": Ky[s]["val_acc"], "fark_pp": 100 * (Kx[s]["val_acc"] - Ky[s]["val_acc"])})
        # Â (seed başına)
        ah = es_d([a_hat(*[H[(x, g)][s]["val_acc"] - H[(y, g)][s]["val_acc"] for g in GE]) for s in S4])
        D[(x, y, "A")] = ah
        ef.append({"cift": f"{x} − {y}", "G": "Â (log-T yamuk)", "n": 15, "D_ort_pp": 100 * ah["ortalama"], "D_std_pp": 100 * ah["std"],
                   "ga_alt_pp": 100 * ah["ga_alt"], "ga_ust_pp": 100 * ah["ga_ust"], "t": ah["t"], "p_iki": ah["p"],
                   "wilcoxon_p": ah["wilcoxon_p"], "bootstrap_ga_pp": f"[{100 * ah['bs_alt']:+.3f}, {100 * ah['bs_ust']:+.3f}]",
                   "seed_pozitif": ah["pozitif"], "seed_ge_0p3": ah["ge_0p3"], "seed_le_m0p3": ah["le_m0p3"],
                   "farklar_pp": " ".join(f"{100 * v:+.2f}" for v in ah["d"])})
    # Holm duyarlılığı (9 G-farkı; ve 3 Â) — K4 kararları Holm dışı (H11 §3, ON-KAYIT §6)
    p9 = {f"{e['cift']} @{e['G']}": e["p_iki"] for e in ef if not e["G"].startswith("Â")}
    h9 = holm(p9)
    p12 = {f"{e['cift']} @{e['G']}": e["p_iki"] for e in ef}
    h12 = holm(p12)
    for e in ef:
        k = f"{e['cift']} @{e['G']}"
        e["p_holm_9"] = h9[k]["p_holm"] if k in h9 else None
        e["p_holm_12"] = h12[k]["p_holm"]
    yaz_csv("eslesik_farklar.csv", ef)
    yaz_csv("eslesik_kosumlar.csv", ham)
    O["eslesik"] = ef

    # ───────────── seçim kuralı S0–S3 (H11 §3, kelimesi kelimesine) ─────────────
    def kosul(x, y):
        dT, ah = D[(x, y, "g1")], D[(x, y, "A")]
        k1 = 100 * dT["ortalama"] >= DELTA_PP
        k2 = dT["p"] < 0.05
        k3 = ah["ortalama"] >= 0
        return {"karsilastirma": f"{x} − {y}", "D_T_pp": 100 * dT["ortalama"], "ga_T_pp": [100 * dT["ga_alt"], 100 * dT["ga_ust"]],
                "p_T": dT["p"], "A_hat_pp": 100 * ah["ortalama"], "A_hat_ga_pp": [100 * ah["ga_alt"], 100 * ah["ga_ust"]], "A_hat_p": ah["p"],
                "k1_D_ge_0p3": k1, "k2_p_lt_0p05": k2, "k3_A_ge_0": k3, "gecti": bool(k1 and k2 and k3),
                "zararli_bulgu": bool(100 * dT["ortalama"] <= -DELTA_PP and dT["p"] < 0.05)}

    sec = {"S0_dusen": [a for a in ADAY if s0[a]["dusur"]], "S1_cari": "C"}
    cari = "C"
    if "C" not in adaylar:
        sec["not"] = "C S0'da düştü — kural bu durumu öngörmüyor → DUR + şef"
    if "B" in adaylar:
        sec["S2"] = kosul("B", "C")
        if sec["S2"]["gecti"]:
            cari = "B"
    else:
        sec["S2"] = "B S0'da düştü"
    sec["S2_sonrasi_cari"] = cari
    if "A" in adaylar:
        sec["S3"] = kosul("A", cari)
        sec["S3_A_eksi_C_bilgi"] = kosul("A", "C")
        sec["S3_A_eksi_B_bilgi"] = kosul("A", "B")
        if sec["S3"]["gecti"]:
            cari = "A"
    else:
        sec["S3"] = "A S0'da düştü"
    sec["R"] = cari
    sec["kart_hipotezi_birlesim"] = "TUT" if (isinstance(sec["S2"], dict) and sec["S2"]["gecti"]) else "ÖLDÜR"
    sec["genislik_hipotezi"] = "TUT" if (isinstance(sec["S3"], dict) and sec["S3"]["gecti"]) else "ÖLDÜR"
    sec["birincil_ongoru_R_eq_B"] = cari == "B"
    sec["birincil_ongoru_A_reddedilir"] = sec["genislik_hipotezi"] == "ÖLDÜR"
    O["secim"] = sec

    # ───────────── B0 vekil hücreleri: betimsel, EŞLEŞMEMİŞ ─────────────
    V = {g: kol(rows, VEKIL[g][0], VEKIL[g][1], K_TUR1) for g in GE}
    H5 = kol(rows, "H05_hl10", S_T + S_D, K_TUR1)
    vk = []
    for g in GE:
        vacc = [V[g][s]["val_acc"] for s in VEKIL[g][1]]
        err_v = 100 * (1 - float(np.mean(vacc)))
        for a in ADAY:
            acc = [H[(a, g)][s]["val_acc"] for s in S4]
            w = welch(acc, vacc)
            vk.append({"aday": a, "G": GAD[g], "vekil": VEKIL[g][0], "vekil_n": len(vacc), "vekil_ort_pct": 100 * float(np.mean(vacc)),
                       "vekil_std_pp": 100 * float(np.std(vacc, ddof=1)),
                       "vekil_sure_medyan": float(np.median([V[g][s]["egitim_sure_sn"] for s in VEKIL[g][1]])),
                       "aday_ort_pct": 100 * float(np.mean(acc)), "delta_pp": 100 * w["fark"],
                       "welch_ga_pp": f"[{100 * w['ga_alt']:+.2f}, {100 * w['ga_ust']:+.2f}]", "welch_p": w["p"],
                       "err_vekil_pct": err_v, "r_goreli": 100 * w["fark"] / err_v, "r_goreli_kart_err": 100 * w["fark"] / ERR_KART[g],
                       "gorulmemis_esik_r": R_ESIK[a], "gorulmemis": 100 * w["fark"] / min(err_v, ERR_KART[g]) >= R_ESIK[a],
                       "etiket": "EŞLEŞMEMİŞ (vekil, farklı seed bloğu; betimsel)"})
    # C@T vs ebeveyn H05_hl10 (tur 1, 9.9 ep, n=20) — eşleşmemiş
    w5 = welch([H[("C", "g1")][s]["val_acc"] for s in S4], [H5[s]["val_acc"] for s in S_T + S_D])
    O["C_T_vs_H05_hl10_tur1"] = {"fark_pp": 100 * w5["fark"], "ga_pp": [100 * w5["ga_alt"], 100 * w5["ga_ust"]], "p": w5["p"],
                                 "H05_ort_pct": 100 * float(np.mean([H5[s]["val_acc"] for s in S_T + S_D])),
                                 "not": "eşleşmemiş; C@T 423 adım (9.834 ep), H05_hl10 426 adım (9.9 ep)"}
    yaz_csv("b0_vekil_betimsel.csv", vk)
    O["b0_vekil"] = vk
    O["maks_tek_kosum_val"] = max((r["val_acc"], r["run"]) for r in h11_tum if r["val_acc"] is not None)
    O["tavan_0793_asildi"] = O["maks_tek_kosum_val"][0] >= VAL_TAVAN

    # beklenen aralıklar
    bk = []
    for ad, tur, x, g, lo, hi, kay in BEKLENEN:
        if tur == "vekil":
            v = [z for z in vk if z["aday"] == x and z["G"] == GAD[g]][0]["delta_pp"]
        else:
            v = 100 * D[(x[0], x[1], g)]["ortalama"]
        bk.append({"ongoru": ad, "aralik": f"[{lo:+.1f}, {hi:+.1f}]", "olculen_pp": v,
                   "durum": "içinde" if lo <= v <= hi else ("altında" if v < lo else "üstünde"), "kaynak": kay})
    yaz_csv("beklenti_karsilastirma.csv", bk)
    O["beklenti"] = bk

    # ───────────── ön-uçuş / duman / sürüklenme (karar dışı) ─────────────
    ou = [{"kuyruk": r["kuyruk"], "asama": r["asama"], "var": r["var"], "seed": r["seed"], "run": r["run"], "rc": r["rc"],
           "val_acc": r["val_acc"], "val_acc_notta": r["val_acc_notta"], "egitim_sure_sn": r["egitim_sure_sn"], "sure_gecerli": r["sure_gecerli"]}
          for r in rows if r["kuyruk"] in K_TUR4 and r["seed"] >= 900]
    yaz_csv("onucus_duman_surukleme.csv", ou)
    O["onucus_duman_surukleme"] = ou
    # sürüklenme: tur 1 s900 referansları (tahlil-tur2-3: B0 0.6920, H05_hl10 0.7210, bit-aynı)
    ref900 = {r["var"]: r["val_acc"] for r in rows if r["kuyruk"] in K_TUR1 and r["seed"] == 900}
    O["surukleme"] = {x["var"]: {"val": x["val_acc"], "tur23_referans": {"B0_ab94_surukleme": 0.6920, "H05_hl10_surukleme": 0.7210}.get(x["var"])}
                      for x in ou if "surukleme" in x["var"]}

    # ───────────── mekanizma (preds.pt) ─────────────
    cc = torch.load(WS / "data" / "hazir" / "cifar100" / "coarse.pt", map_location="cpu", weights_only=False)
    f2c = np.asarray(cc["fine_to_coarse"])
    del cc

    def pr(r):
        p = torch.load(r["dir"] / "preds.pt", map_location="cpu", weights_only=False)
        return p["logits_tta"].float().numpy(), p["labels"].numpy(), p["idx"].numpy()

    bazidx = None
    sinif_B0 = []
    for s in S_D:  # zorluk sırası: B0_ab94 200–214 sınıf doğruluğu (tur 1 tanımı)
        z, y, idx = pr(V["g1"][s])
        bazidx = idx if bazidx is None else bazidx
        sinif_B0.append(np.array([(z.argmax(1) == y)[y == c].mean() for c in range(100)]))
    sira = np.argsort(np.mean(sinif_B0, 0))
    zor, kolay = sira[:25], sira[-25:]
    mk = {}
    for a in ADAY:
        for g in GE:
            for s in S4:
                r = H[(a, g)][s]
                z, y, idx = pr(r)
                assert np.array_equal(idx, bazidx), "val indisleri farklı"
                k = kalibrasyon(z, y)
                assert abs(k["acc"] - r["val_acc"]) < 1e-3, (a, g, s, k["acc"], r["val_acc"])
                pred = z.argmax(1)
                dog = pred == y
                yanlis = ~dog
                ic = (f2c[pred] == f2c[y]) & yanlis
                pc = np.bincount(pred, minlength=100)
                sc = np.array([dog[y == c].mean() for c in range(100)])
                eg, _ = stdout_egri(r["dir"])
                mk[(a, g, s)] = {"nll": k["nll"], "ece15": k["ece15"], "guven_eksi_acc": k["guven_eksi_acc"], "T_opt": k["T_opt"],
                                 "bosluk": k["logit_bosluk_dogru_medyan"], "norm": float(np.linalg.norm(z, axis=1).mean()),
                                 "tahmin_std": float(pc.std()), "tahmin_min": int(pc.min()),
                                 "zor25_pct": 100 * float(sc[zor].mean()), "kolay25_pct": 100 * float(sc[kolay].mean()),
                                 "hata_ic_pay": float(ic.sum() / max(yanlis.sum(), 1)),
                                 "train_acc_son": eg[-1][2] if eg else float("nan")}  # (ep, kayıp, train_acc) — tahlil_tur23 ile aynı
    mek = []
    for a in ADAY:
        for g in GE:
            xs = [mk[(a, g, s)] for s in S4]
            sat = {"aday": a, "G": GAD[g], "n": 15}
            for kk in xs[0]:
                sat[kk] = float(np.mean([x[kk] for x in xs]))
            sat["guven_gt_acc_seed"] = sum(1 for x in xs if x["guven_eksi_acc"] > 0)
            mek.append(sat)
    mekd = []
    for x, y in ciftler:
        for g in GE:
            sat = {"cift": f"{x} − {y}", "G": GAD[g]}
            for kk in ("nll", "ece15", "guven_eksi_acc", "bosluk", "norm", "T_opt", "zor25_pct", "kolay25_pct", "hata_ic_pay", "train_acc_son",
                       "tahmin_std"):
                d = np.array([mk[(x, g, s)][kk] - mk[(y, g, s)][kk] for s in S4])
                sat[f"d_{kk}"] = float(d.mean())
                sat[f"p_{kk}"] = eslestirilmis_t(d)["p"] if d.std() > 0 else float("nan")
            mekd.append(sat)
    yaz_csv("mekanizma_hucre.csv", mek)
    yaz_csv("mekanizma_fark.csv", mekd)
    O["mekanizma"] = mek
    O["mekanizma_fark"] = mekd
    # A@½T seed dağılımı (bimodallik/kararsızlık betimi)
    O["A_g05_seed"] = sorted(round(100 * H[("A", "g05")][s]["val_acc"], 2) for s in S4)

    # ───────────── σ̂_d kuralı (ON-KAYIT §5; muhur.sigma_kurali) ─────────────
    def sig_hucreler(aday):
        hc, kay = [], []
        for ad, var, ss, kre in MU.SIGMA_B0:
            h, _ = MU.hucre_topla(WS / "runs", var, ss, kre)
            hc.append((ad, [h[s]["val_acc"] for s in ss]))
            kay.append({"hucre": ad, "run_ilk": h[ss[0]]["run_id"], "run_son": h[ss[-1]]["run_id"]})
        for g, G in zip(GE, GRID):
            var = f"H11_{aday}_{g}"
            h, _ = MU.hucre_topla(WS / "runs", var, S4, MU.KUYRUK_TUR4)
            hc.append((f"{var} @{G:g} (300–314)", [h[s]["val_acc"] for s in S4]))
            kay.append({"hucre": var, "run_ilk": h[S4[0]]["run_id"], "run_son": h[S4[-1]]["run_id"]})
        return hc, kay

    sig = {}
    for a in ADAY:
        hc, kay = sig_hucreler(a)
        sk = MU.sigma_kurali(hc)
        sk["kaynak"] = kay
        sig[a] = sk
    O["sigma_secilen"] = {"aday": cari, **sig[cari]}
    O["sigma_duyarlilik_diger_adaylar"] = {a: {k: sig[a][k] for k in ("s_star_pp", "s_star_kaynak", "buyuk", "sigma_d_hat_pp", "n_hat", "karar")}
                                           for a in ADAY if a != cari}
    yaz_csv("sigma_hucre_secilen.csv", sig[cari]["hucreler"])
    # n_uç denetimi (H03 hücreleri; tur 4 değiştirmez)
    hc0, _ = sig_hucreler(cari)
    O["n_uc"] = MU.n_uc_denetimi(dict(hc0)[MU.SIGMA_B0[1][0]], dict(hc0)[MU.SIGMA_B0[2][0]])
    # güç (n = 40, gerçek fark 0.3 pp)
    rng = np.random.default_rng(20261025)
    sdv = sig[cari]["sigma_d_hat_pp"]
    tg, bg, _ = GH.guc_mc(40, sdv / 100, 0.003, 0.003, rng, 20000, ga_ornek=0)
    O["guc_n40"] = {"sigma_d_pp": sdv, "guc_t": tg, "guc_birlesik": bg, "mde_birlesik_pp": 100 * GH.mde_birlesik(40, sdv / 100, 0.003, rng, 20000)}
    # ampirik eşleştirilmiş σ_d (300–314 çiftleri; bilgi)
    O["sigma_d_esli_tur4"] = {e["cift"] + " @" + e["G"]: e["D_std_pp"] for e in ef}

    # ───────────── N_dev (n_dev_say.py; açık uçlu ARA sayım) ─────────────
    nd_json = CIK / "n_dev_tur4.json"
    cmd = [sys.executable, str(WS / "scripts" / "n_dev_say.py"), "--baslangic", MU.BASLANGIC, "--G", *[str(g) for g in GRID],
           "--cikti", str(nd_json), "--dev-sureler-cikti", str(CIK / "n_dev_tur4_sureler.json")]
    pr_ = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    O["n_dev_komut"] = " ".join(cmd[1:])
    O["n_dev_rc"] = pr_.returncode
    O["n_dev_stdout_kuyruk"] = pr_.stdout[-3000:]
    if nd_json.exists():
        O["n_dev"] = json.loads(nd_json.read_text(encoding="utf-8"))

    # ───────────── bütçe ─────────────
    bt = []
    for q in K_TUR4:
        rr = [r for r in rows if r["kuyruk"] == q]
        bas = min(datetime.fromisoformat(r["bas"]) for r in rr)
        bit = max(datetime.fromisoformat(r["bit"]) for r in rr if r["bit"])
        bt.append({"kuyruk": q, "kosum": len(rr), "rc0": sum(r["rc"] == 0 for r in rr), "duvar_toplam_sa": sum(r["duvar"] or 0 for r in rr) / 3600,
                   "analiz_disi_duvar_sa": sum((r["duvar"] or 0) for r in rr if r["seed"] >= 900) / 3600,
                   "kuyruk_acikligi_sa": (bit - bas).total_seconds() / 3600, "ilk": bas.isoformat(), "son": bit.isoformat()})
    for a in ADAY:
        bt.append({"kuyruk": f"aday {a} (aşama 3)", "kosum": 45,
                   "duvar_toplam_sa": sum((H[(a, g)][s]["duvar"] or 0) for g in GE for s in S4) / 3600})
    yaz_csv("butce_tur4.csv", bt)
    O["butce"] = bt

    (CIK / "ozet.json").write_text(json.dumps(O, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                  encoding="utf-8")
    print(json.dumps({k: O[k] for k in ("kosum_sayilari", "S0", "secim", "C_T_vs_H05_hl10_tur1", "maks_tek_kosum_val", "tavan_0793_asildi",
                                        "surukleme", "A_g05_seed", "n_uc", "guc_n40", "butce")},
                     ensure_ascii=False, indent=1, default=str))
    print(json.dumps({"sigma_secilen": {k: v for k, v in O["sigma_secilen"].items() if k != "kaynak"},
                      "sigma_diger": O["sigma_duyarlilik_diger_adaylar"]}, ensure_ascii=False, indent=1, default=str))
    print("N_dev rc", O["n_dev_rc"], json.dumps({k: O.get("n_dev", {}).get(k) for k in ("n_dev", "gpu_sa", "G_dokum", "dislanan", "uyarilar")},
                                                 ensure_ascii=False, default=str)[:3000])


if __name__ == "__main__":
    main()

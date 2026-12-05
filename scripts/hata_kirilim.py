# -*- coding: utf-8 -*-
"""
hata_kirilim.py — K3.5 hata analizi (deney-tahlilci, mod 1). GPU'suz, yalnız okuma.

Girdi (YALNIZ izinli koşumlar; ad süzgeci dizin AÇILMADAN uygulanır):
  • CIFAR-10 replikasyon:  runs/*_rep94_c10_s<k>, runs/*_rep94muon_c10_s<k>  (test_* = CIFAR-10 resmî test, replikasyon protokolü)
  • CIFAR-100 VAL:         runs/*_B0_<kol>_s<k> (k3-b0; ab95 için B0_ab95v2), runs/*_B1_uzun_s<k>, runs/*_KAL2_w*  (tiny/in32 HARİÇ)
  Hedef veri koşumları (KAL_tiny*, KAL2_tiny*, KAL2_in32*) ve CIFAR-100 test hiç açılmaz.
  coarse eşlemesi: data/hazir/cifar100/coarse.pt → yalnız fine_to_coarse + coarse_classes kullanılır.

Çıktı: sonuclar/hata-analizi/{kol_ozet,sinif_kirilim,superclass_kirilim,kal2_duyarlilik,karisiklik_cift,
        guven_histogram,egitim_egri}.csv + ozet.json
K5'te kazanan için: --ek-kol 'AD=^regex$' ile aynı kırılım (önce/sonra) üretilir.

Kullanım:  "$PY" scripts/hata_kirilim.py [--ek-kol 'R_T94=_R_T94_s\\d+$']
"""
import argparse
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
from istatistik import eslestirilmis_t, seed_sayisi, t_ppf  # noqa: E402

YASAK = re.compile(r"tiny|in32|imagenet", re.I)
CIKTI = WS / "sonuclar" / "hata-analizi"

# CIFAR-100 val kolları (seed 0–4; ön-uçuş 900/901 ve duman analize girmez)
B0_KOLLAR = {
    "ab94": r"_B0_ab94_s(\d+)$",
    "ab94muon": r"_B0_ab94muon_s(\d+)$",
    "ab95v2": r"_B0_ab95v2_s(\d+)$",
    "ab96faster": r"_B0_ab96faster_s(\d+)$",
    "ab96": r"_B0_ab96_s(\d+)$",
    "B1_uzun": r"_B1_uzun_s(\d+)$",
}
ESKI_AB95 = r"_B0_ab95_s(\d+)$"  # yalnız doğruluk tutarlılığı (süresi yapıntılı)
C10_KOLLAR = {"ab94": r"_rep94_c10_s(\d+)$", "ab94muon": r"_rep94muon_c10_s(\d+)$"}
# CIFAR-10 literatür değerleri (yalnız ölçmediğimiz kollar için; KURULUM.md §4 ← airbench README/docstring)
C10_LIT = {"ab94": (0.9401, "Tablo 4 n=1e4"), "ab94muon": (0.9401, "README n=200"), "ab95v2": (0.9501, "README n=200"),
           "ab96": (0.9603, "README n=400"), "ab96faster": (0.9600, "README n=200")}
SEEDLER_B0 = set(range(5))


def kosumlar(desen, seedler=None):
    out = {}
    for d in sorted((WS / "runs").iterdir()):
        if not d.is_dir() or YASAK.search(d.name):
            continue
        m = re.search(desen, d.name)
        if not m:
            continue
        s = int(m.group(1))
        if seedler is not None and s not in seedler:
            continue
        if not (d / "metrics.json").exists():
            continue
        out[s] = d
    return out


def oku(d):
    return json.loads((d / "metrics.json").read_text(encoding="utf-8"))


def stdout_egri(d):
    """Epoch satırları: (epoch, train_acc[son batch], val_acc_notta). Legacy: 7 sütun, muon: 5 sütun."""
    p = d / "stdout.log"
    if not p.exists():
        return [], None
    satirlar, son = [], None
    warm = True
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.startswith("|"):
            continue
        h = [x.strip() for x in ln.strip().strip("|").split("|")]
        if h and h[0] == "warmup":
            warm = True
            continue
        if h and h[0].isdigit():
            warm = False
        if warm:
            continue
        sayi = []
        for x in h[1:]:
            try:
                sayi.append(float(x))
            except ValueError:
                pass
        if len(h) > 1 and h[1] == "eval":
            son = sayi
            continue
        if len(h) > 1 and h[1].isdigit() and len(sayi) >= 4:
            ep = int(h[1])
            satirlar.append((ep, sayi[-4], sayi[-3]))  # train_acc, val_acc (TTA'sız)
    return satirlar, son


def preds(d, test=False):
    f = d / ("preds_test.pt" if test else "preds.pt")
    if not f.exists():
        return None
    p = torch.load(f, map_location="cpu", weights_only=False)
    return p


def ece(conf, dogru, kutu=15):
    sinir = np.linspace(0, 1, kutu + 1)
    e = 0.0
    for lo, hi in zip(sinir[:-1], sinir[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - dogru[m].mean())
    return e


def nll_T(z, y, T):
    zt = z / T
    zt = zt - zt.max(1, keepdims=True)
    lse = np.log(np.exp(zt).sum(1))
    return float((lse - zt[np.arange(len(y)), y]).mean())


def en_iyi_T(z, y):
    grid = np.exp(np.linspace(np.log(0.05), np.log(5.0), 241))
    v = [nll_T(z, y, t) for t in grid]
    i = int(np.argmin(v))
    return float(grid[i]), float(v[i])


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def kalibrasyon(z, y):
    p = softmax(z)
    conf = p.max(1)
    pred = p.argmax(1)
    dogru = (pred == y).astype(float)
    T, nllT = en_iyi_T(z, y)
    zs = np.sort(z, 1)
    bosluk = zs[:, -1] - zs[:, :-1].mean(1)  # top-1 logit − diğerlerinin ortalaması
    hist = []
    for lo in np.arange(0, 1, 0.1):
        m = (conf > lo) & (conf <= lo + 0.1)
        hist.append((round(lo, 1), int(m.sum()), float(dogru[m].mean()) if m.any() else float("nan"),
                     float(conf[m].mean()) if m.any() else float("nan")))
    return {"acc": float(dogru.mean()), "ort_guven": float(conf.mean()), "guven_eksi_acc": float(conf.mean() - dogru.mean()),
            "ece15": float(ece(conf, dogru)), "nll": nll_T(z, y, 1.0), "T_opt": T, "nll_T_opt": nllT,
            "ece15_T_opt": float(ece(softmax(z / T).max(1), dogru)),
            "logit_bosluk_dogru_medyan": float(np.median(bosluk[dogru == 1])), "hist": hist,
            "p_dogru_sinif_ort": float(p[np.arange(len(y)), y].mean())}


def ozet(x):
    x = np.asarray(x, float)
    n = x.size
    if n == 0:
        return {"n": 0}
    sd = float(x.std(ddof=1)) if n > 1 else float("nan")
    h = t_ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "ort": float(x.mean()), "std": sd, "ga_alt": float(x.mean() - h), "ga_ust": float(x.mean() + h),
            "min": float(x.min()), "max": float(x.max()), "medyan": float(np.median(x))}


def eslesik(a, b):
    ortak = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in ortak])
    r = eslestirilmis_t(d)
    h = t_ppf(0.975, r["df"]) * r["se"]
    r.update({"seedler": ortak, "ga_alt": r["ortalama"] - h, "ga_ust": r["ortalama"] + h, "farklar": d.tolist()})
    return r


def chi2_ppf(p, df):
    # Wilson–Hilferty yaklaşımı (σ için GA; küçük n uyarısıyla raporlanır)
    from statistics import NormalDist
    z = NormalDist().inv_cdf(p)
    return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ek-kol", action="append", default=[], help="AD=regex (CIFAR-100 val; grup 1 = seed)")
    a = ap.parse_args(argv)
    kollar = dict(B0_KOLLAR)
    for e in a.ek_kol:
        ad, rx = e.split("=", 1)
        kollar[ad] = rx
    CIKTI.mkdir(parents=True, exist_ok=True)
    co = torch.load(WS / "data/hazir/cifar100/coarse.pt", map_location="cpu", weights_only=False)
    f2c = np.asarray(co["fine_to_coarse"].tolist())
    cnames = list(co["coarse_classes"])
    del co  # test_coarse KULLANILMAZ
    O = {"kaynak_kosumlar": {}, "kollar": {}, "c10": {}}

    # ───── CIFAR-10 replikasyon ─────
    for k, rx in C10_KOLLAR.items():
        ks = kosumlar(rx, None)
        ks = {s: d for s, d in ks.items() if s < 900}
        M = {s: oku(d) for s, d in ks.items()}
        acc = {s: m["test_acc"] for s, m in M.items()}
        egr = {s: stdout_egri(d) for s, d in ks.items()}
        kal = []
        for s, d in ks.items():
            p = preds(d, test=True)
            if p is not None:
                kal.append(kalibrasyon(p["logits_tta"].float().numpy(), p["labels"].numpy()))
        O["c10"][k] = {
            "kosumlar": [d.name for d in ks.values()], "acc_seed": acc,
            "acc": ozet(list(acc.values())), "notta": ozet([m["test_acc_notta"] for m in M.values()]),
            "tta_kazanc": ozet([m["test_acc"] - m["test_acc_notta"] for m in M.values()]),
            "nll": ozet([m["test_nll"] for m in M.values()]), "ece": ozet([m["test_ece"] for m in M.values()]),
            "sure": ozet([m["egitim_sure_sn"] for m in M.values() if m.get("sure_gecerli")]),
            "adim": M[min(M)]["adim"], "epoch_hyp": M[min(M)]["epoch_hyp"],
            "train_acc_son": ozet([e[1][-4] for e in egr.values() if e[1]]),
            "kal": {kk: ozet([x[kk] for x in kal]) for kk in ["ort_guven", "guven_eksi_acc", "ece15", "T_opt", "nll_T_opt",
                                                             "ece15_T_opt", "logit_bosluk_dogru_medyan", "p_dogru_sinif_ort"]},
            "hist": kal[0]["hist"] if kal else None,
        }

    # ───── CIFAR-100 val kolları ─────
    sinif = {}   # kol -> (seed x 100) sınıf doğruluğu
    karis = {}   # kol -> 100x100 toplam karışıklık
    hist_rows = []
    egri_rows = []
    for k, rx in kollar.items():
        ks = kosumlar(rx, SEEDLER_B0 if k != "B1_uzun" else {0, 1, 2})
        if not ks:
            continue
        M = {s: oku(d) for s, d in ks.items()}
        O["kaynak_kosumlar"][k] = [d.name for d in ks.values()]
        kal, sa, CM = [], [], np.zeros((100, 100), int)
        intra, inter, coarse_ok = [], [], []
        for s, d in ks.items():
            p = preds(d)
            z = p["logits_tta"].float().numpy()
            y = p["labels"].numpy()
            pr = z.argmax(1)
            kal.append(kalibrasyon(z, y))
            np.add.at(CM, (y, pr), 1)
            sa.append([float((pr[y == c] == c).mean()) for c in range(100)])
            err = pr != y
            ia = (f2c[pr[err]] == f2c[y[err]])
            intra.append(float(ia.sum() / len(y)))
            inter.append(float((~ia).sum() / len(y)))
            coarse_ok.append(float((f2c[pr] == f2c[y]).mean()))
            # alt_grup ile tutarlılık
            ag = M[s].get("alt_grup") or {}
            if ag:
                fark = max(abs(ag[f"sinif_{c}"] - sa[-1][c]) for c in range(100))
                assert fark < 1e-4, (d.name, fark)
            for lo, nn, ac, cf in kal[-1]["hist"]:
                hist_rows.append({"kol": k, "seed": s, "kosum": d.name, "kutu_alt": lo, "n": nn, "acc": ac, "ort_guven": cf})
            eg, _ = stdout_egri(d)
            for ep, tr, va in eg:
                egri_rows.append({"kol": k, "seed": s, "kosum": d.name, "epoch": ep, "train_acc_son_batch": tr, "val_acc_notta": va})
        sinif[k] = np.array(sa)
        karis[k] = CM
        egr = {s: stdout_egri(d) for s, d in ks.items()}
        acc = {s: m["val_acc"] for s, m in M.items()}
        O["kollar"][k] = {
            "acc_seed": acc, "acc": ozet(list(acc.values())),
            "notta": ozet([m["val_acc_notta"] for m in M.values()]),
            "tta_kazanc": ozet([m["val_acc"] - m["val_acc_notta"] for m in M.values()]),
            "nll": ozet([m["val_nll"] for m in M.values()]), "ece": ozet([m["val_ece"] for m in M.values()]),
            "sure": ozet([m["egitim_sure_sn"] for m in M.values() if m.get("sure_gecerli")]),
            "sure_gecerli": sum(int(m.get("sure_gecerli", 0)) for m in M.values()),
            "adim": M[min(M)]["adim"], "epoch_hyp": M[min(M)]["epoch_hyp"], "param": M[min(M)]["param_sayisi"],
            "flop": M[min(M)]["flop_tahmini"], "bellek_mb": ozet([m["gpu_bellek_tepe_mb"] for m in M.values()]),
            "tta_level": M[min(M)]["tta_level"],
            "train_acc_son": ozet([e[1][-4] for e in egr.values() if e[1]]) if k != "B1_uzun" else {"n": 0},
            "intra_hata_orani": ozet(intra), "inter_hata_orani": ozet(inter), "coarse_acc": ozet(coarse_ok),
            "intra_pay": ozet([i / (i + j) for i, j in zip(intra, inter)]),
            "sinif_acc_std_siniflar_arasi": ozet([float(np.std(r, ddof=1)) for r in sa]),
            "kal": {kk: ozet([x[kk] for x in kal]) for kk in ["acc", "ort_guven", "guven_eksi_acc", "ece15", "nll", "T_opt", "nll_T_opt",
                                                             "ece15_T_opt", "logit_bosluk_dogru_medyan", "p_dogru_sinif_ort"]},
        }
    # eski ab95 (doğruluk tutarlılığı)
    ke = kosumlar(ESKI_AB95, SEEDLER_B0)
    O["eski_ab95_acc_seed"] = {s: oku(d)["val_acc"] for s, d in ke.items()}

    # ───── eşleştirilmiş farklar / σ_d ─────
    kl = [k for k in ["ab94", "ab94muon", "ab95v2", "ab96faster", "ab96"] if k in O["kollar"]]
    ciftler = {}
    for i, x in enumerate(kl):
        for yk in kl[i + 1:]:
            ciftler[f"{yk}-{x}"] = eslesik(O["kollar"][yk]["acc_seed"], O["kollar"][x]["acc_seed"])
    O["ciftler_c100"] = ciftler
    O["muon_c10"] = eslesik(O["c10"]["ab94muon"]["acc_seed"], {s: v for s, v in O["c10"]["ab94"]["acc_seed"].items()})
    # fark-farkı (C100 Δ − C10 Δ), bağımsız örneklemler (Welch)
    d1, d2 = np.array(ciftler["ab94muon-ab94"]["farklar"]), np.array(O["muon_c10"]["farklar"])
    se = math.sqrt(d1.var(ddof=1) / d1.size + d2.var(ddof=1) / d2.size)
    nu = se ** 4 / ((d1.var(ddof=1) / d1.size) ** 2 / (d1.size - 1) + (d2.var(ddof=1) / d2.size) ** 2 / (d2.size - 1))
    dd = d1.mean() - d2.mean()
    O["muon_fark_farki"] = {"ort": dd, "se": se, "df_welch": nu, "ga_alt": dd - t_ppf(0.975, nu) * se, "ga_ust": dd + t_ppf(0.975, nu) * se}
    # bağımsız (eşleşmesiz) Welch muon−ab94 C100
    a1 = np.array(list(O["kollar"]["ab94muon"]["acc_seed"].values()))
    a0 = np.array(list(O["kollar"]["ab94"]["acc_seed"].values()))
    se = math.sqrt(a1.var(ddof=1) / a1.size + a0.var(ddof=1) / a0.size)
    nu = se ** 4 / ((a1.var(ddof=1) / a1.size) ** 2 / (a1.size - 1) + (a0.var(ddof=1) / a0.size) ** 2 / (a0.size - 1))
    O["muon_c100_welch"] = {"ort": float(a1.mean() - a0.mean()), "se": se, "df": nu,
                            "ga_alt": float(a1.mean() - a0.mean() - t_ppf(0.975, nu) * se), "ga_ust": float(a1.mean() - a0.mean() + t_ppf(0.975, nu) * se)}
    # σ_d ve güç
    sd_max_ad = max(ciftler, key=lambda c: ciftler[c]["std"])
    sd_ab94_ab95 = ciftler["ab95v2-ab94"]["std"]
    sig_ab94 = O["kollar"]["ab94"]["acc"]["std"]
    guc = {}
    for ad, sd in [("en_kotu_cift:" + sd_max_ad, ciftler[sd_max_ad]["std"]), ("ab95v2-ab94", sd_ab94_ab95),
                   ("sqrt2*sigma_ab94", math.sqrt(2) * sig_ab94)]:
        df = 4
        ust = sd * math.sqrt(df / chi2_ppf(0.05, df))  # σ'nın tek yönlü %95 üst sınırı (n=5)
        guc[ad] = {"sigma_d": sd, "n_guc": seed_sayisi(sd)["n"], "sigma_d_ust95": ust, "n_guc_ust95": seed_sayisi(ust)["n"]}
    O["guc"] = guc
    O["c10_c100_std_orani"] = {k: O["kollar"][k]["acc"]["std"] / O["c10"][k]["acc"]["std"] for k in ["ab94", "ab94muon"]}

    # ───── sınıf / süper-sınıf ─────
    sinif_rows = []
    names = None
    p0 = preds(kosumlar(B0_KOLLAR["ab94"], {0})[0])
    names = list(p0["classes"])
    y0 = p0["labels"].numpy()
    nval = np.bincount(y0, minlength=100)
    for c in range(100):
        r = {"sinif_id": c, "sinif": names[c], "superclass": cnames[f2c[c]], "n_val": int(nval[c])}
        for k in sinif:
            r[f"{k}_ort"] = round(float(sinif[k][:, c].mean()), 4)
            r[f"{k}_std_seed"] = round(float(sinif[k][:, c].std(ddof=1)), 4) if sinif[k].shape[0] > 1 else ""
        # en sık karıştırıldığı sınıf (ab94)
        row = karis["ab94"][c].copy(); row[c] = 0
        j = int(row.argmax())
        r["ab94_en_sik_karisan"] = names[j]
        r["ab94_en_sik_karisan_ayni_super"] = int(f2c[j] == f2c[c])
        r["ab94_en_sik_karisan_oran"] = round(float(row[j] / karis["ab94"][c].sum()), 4)
        r["delta_ab96_ab94"] = round(r["ab96_ort"] - r["ab94_ort"], 4)
        r["delta_muon_ab94"] = round(r["ab94muon_ort"] - r["ab94_ort"], 4)
        sinif_rows.append(r)
    # tutarlılık: sınıf doğruluk sıralamalarının kollar arası Spearman'ı + ab94 iç güvenilirlik (seed {0,1} vs {2,3,4})
    O["sinif_spearman"] = {f"{a}~{b}": spearman(sinif[a].mean(0), sinif[b].mean(0)) for i, a in enumerate(sinif) for b in list(sinif)[i + 1:]}
    O["sinif_ic_guvenilirlik_ab94"] = spearman(sinif["ab94"][:2].mean(0), sinif["ab94"][2:].mean(0))
    # sınıflar arası varyansın ne kadarı gerçek: seed-ort. sınıf acc varyansı vs binom/seed gürültüsü
    for k in sinif:
        m = sinif[k].mean(0)
        S = sinif[k].shape[0]
        gurultu = float((sinif[k].var(0, ddof=1) / S).mean()) if S > 1 else float("nan")
        O["kollar"][k]["sinif_arasi_var"] = {"seed_ort_std": float(m.std(ddof=1)), "seed_gurultu_std": math.sqrt(gurultu) if S > 1 else None,
                                             "en_kotu10": [(names[i], round(float(m[i]), 3)) for i in np.argsort(m)[:10]],
                                             "en_iyi10": [(names[i], round(float(m[i]), 3)) for i in np.argsort(m)[::-1][:10]],
                                             "q10": float(np.quantile(m, 0.1)), "q90": float(np.quantile(m, 0.9))}
    super_rows = []
    for k in karis:
        CM = karis[k]
        for g in range(20):
            fs = np.where(f2c == g)[0]
            tot = CM[fs].sum()
            dog = CM[fs, fs].sum()
            ayni_super = CM[np.ix_(fs, fs)].sum()
            super_rows.append({"kol": k, "superclass": cnames[g], "n_ornek_toplam": int(tot), "fine_acc": round(dog / tot, 4),
                               "coarse_acc": round(ayni_super / tot, 4), "hata_orani": round(1 - dog / tot, 4),
                               "super_ici_hata_orani": round((ayni_super - dog) / tot, 4),
                               "super_arasi_hata_orani": round((tot - ayni_super) / tot, 4),
                               "super_ici_pay": round((ayni_super - dog) / max(tot - dog, 1), 4)})
    # en sık karışan çiftler (ab94, ab96)
    cift_rows = []
    for k in ["ab94", "ab96", "B1_uzun"]:
        CM = karis[k].astype(float)
        S = len(O["kaynak_kosumlar"][k])
        U = CM + CM.T
        np.fill_diagonal(U, 0)
        iu = np.triu_indices(100, 1)
        top = np.argsort(U[iu])[::-1][:20]
        for t in top:
            i, j = iu[0][t], iu[1][t]
            cift_rows.append({"kol": k, "sinif_a": names[i], "sinif_b": names[j], "ayni_super": int(f2c[i] == f2c[j]),
                              "karisma_seed_basi": round(U[i, j] / S, 2), "superclass_a": cnames[f2c[i]], "superclass_b": cnames[f2c[j]]})
    # süper-sınıf zorluğu kollar arası tutarlılık
    sp = {}
    for k in karis:
        sp[k] = np.array([r["fine_acc"] for r in super_rows if r["kol"] == k])
    O["super_spearman"] = {f"{a}~{b}": spearman(sp[a], sp[b]) for i, a in enumerate(sp) for b in list(sp)[i + 1:]}

    # ───── KAL2 (CIFAR-100 val, s0) ─────
    kal2 = []
    for d in sorted((WS / "runs").iterdir()):
        if not d.is_dir() or YASAK.search(d.name) or "_KAL2_" not in d.name:
            continue
        m = re.search(r"_KAL2_w([\d.]+)_b(\d+)_t(\d)_e([\d.]+)(?:_c(\d+))?_s(\d+)$", d.name)
        if not m or not (d / "metrics.json").exists():
            continue
        x = oku(d)
        eg, son = stdout_egri(d)
        kal2.append({"kosum": d.name, "w": float(m.group(1)), "b": int(m.group(2)), "tta": int(m.group(3)), "epoch": float(m.group(4)),
                     "cutout": int(m.group(5) or 0), "seed": int(m.group(6)), "val_acc": x["val_acc"], "val_acc_notta": x["val_acc_notta"],
                     "tta_kazanc": x["val_acc"] - x["val_acc_notta"], "val_nll": x["val_nll"], "val_ece": x["val_ece"],
                     "egitim_sure_sn": x["egitim_sure_sn"], "sure_gecerli": x.get("sure_gecerli"), "adim": x["adim"],
                     "param": x["param_sayisi"], "flop": x["flop_tahmini"], "bellek_tepe_mb": x["gpu_bellek_tepe_mb"],
                     "train_acc_son_batch": son[-4] if son else ""})
    # ───── yaz ─────
    def yaz(ad, rows):
        if not rows:
            return
        with open(CIKTI / ad, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    kol_rows = []
    for k, v in O["c10"].items():
        kol_rows.append({"veri": "cifar10_test(replikasyon)", "kol": k, "n": v["acc"]["n"], "acc_ort": v["acc"]["ort"], "acc_std": v["acc"]["std"],
                         "acc_ga_alt": v["acc"]["ga_alt"], "acc_ga_ust": v["acc"]["ga_ust"], "notta_ort": v["notta"]["ort"],
                         "tta_kazanc_ort": v["tta_kazanc"]["ort"], "tta_kazanc_std": v["tta_kazanc"]["std"], "nll_ort": v["nll"]["ort"],
                         "ece_ort": v["ece"]["ort"], "ort_guven": v["kal"]["ort_guven"]["ort"], "T_opt": v["kal"]["T_opt"]["ort"],
                         "nll_T_opt": v["kal"]["nll_T_opt"]["ort"], "sure_medyan_sn": v["sure"]["medyan"], "adim": v["adim"],
                         "epoch_hyp": v["epoch_hyp"], "train_acc_son_batch": v["train_acc_son"]["ort"], "intra_pay": "", "coarse_acc": "",
                         "kaynak": f"runs/*_{'rep94' if k=='ab94' else 'rep94muon'}_c10_s0..{v['acc']['n']-1}"})
    for k, v in O["kollar"].items():
        kol_rows.append({"veri": "cifar100_val", "kol": k, "n": v["acc"]["n"], "acc_ort": v["acc"]["ort"], "acc_std": v["acc"]["std"],
                         "acc_ga_alt": v["acc"]["ga_alt"], "acc_ga_ust": v["acc"]["ga_ust"], "notta_ort": v["notta"]["ort"],
                         "tta_kazanc_ort": v["tta_kazanc"]["ort"], "tta_kazanc_std": v["tta_kazanc"]["std"], "nll_ort": v["nll"]["ort"],
                         "ece_ort": v["ece"]["ort"], "ort_guven": v["kal"]["ort_guven"]["ort"], "T_opt": v["kal"]["T_opt"]["ort"],
                         "nll_T_opt": v["kal"]["nll_T_opt"]["ort"], "sure_medyan_sn": v["sure"].get("medyan"), "adim": v["adim"],
                         "epoch_hyp": v["epoch_hyp"], "train_acc_son_batch": v["train_acc_son"].get("ort", ""),
                         "intra_pay": v["intra_pay"]["ort"], "coarse_acc": v["coarse_acc"]["ort"],
                         "kaynak": ";".join(O["kaynak_kosumlar"][k])})
    yaz("kol_ozet.csv", kol_rows)
    yaz("sinif_kirilim.csv", sinif_rows)
    yaz("superclass_kirilim.csv", super_rows)
    yaz("kal2_duyarlilik.csv", kal2)
    yaz("karisiklik_cift.csv", cift_rows)
    yaz("guven_histogram.csv", hist_rows)
    yaz("egitim_egri.csv", egri_rows)
    O["kal2"] = kal2
    for k in O["c10"]:
        O["c10"][k]["acc_seed"] = {str(s): v for s, v in O["c10"][k]["acc_seed"].items()}
    (CIKTI / "ozet.json").write_text(json.dumps(O, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("tamam", CIKTI)


if __name__ == "__main__":
    main()

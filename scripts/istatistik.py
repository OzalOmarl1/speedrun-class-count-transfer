# -*- coding: utf-8 -*-
"""
istatistik.py — ön kayıt (ON-KAYIT-TASLAK §5) analiz araçları. scipy YOK: numpy + math (düzenli tamamlanmamış beta ile t dağılımı,
kesin Wilcoxon dağılımı). SK/leaderboard.py ile ad/işlev çakışmaz (o, yaklaşık t-CDF ile tablo üretir; bu modül ön-kayıt kararını verir).

Ön kayıt eşlemesi:
  • Eşleştirilmiş fark: AYNI seed indeksi her kolda (eslestir) — eşleşmeyen seed'ler raporlanır, analize girmez.
  • KARAR TESTİ (birincil): iki yönlü eşleştirilmiş t-testi (eslestirilmis_t).
  • Duyarlılık: Wilcoxon işaretli sıra (wilcoxon; sıfırlar atılır = "wilcox"; n≤50 ve bağsız → kesin dağılım, aksi hâlde bağ
    düzeltmeli normal yaklaşım) + bootstrap %95 GA (bootstrap_ga; yüzdelik, 10 000 yeniden örnekleme, SABİT seed).
  • Holm (holm): TEK aile (şef KARAR 2, 2026-10-12) = H_P1…H_P9; düzeltme t-testi p'lerine uygulanır.
  • Etki büyüklüğü: ortalama fark (pp) + d_z = ort/std (eşleştirilmiş Cohen d) + Hedges düzeltmeli g_z.
  • "Doğrulandı" ⇔ Holm-düzeltilmiş p < α VE ortalama fark ≥ δ (0.3 pp) VE %95 GA alt sınırı > 0 (karar()).
  • Seed sayısı (güç kuralı): n = max(25, ⌈((t_{1−α_H/2} + t_{0.80})·σ_d/δ)²⌉), α_H = 0.05/9 (seed_sayisi).
Birimler: doğruluk KESİR (0.7123); δ varsayılanı 0.003 (= 0.3 pp).

Komutlar (GPU'suz):
  python scripts/istatistik.py analiz --girdi aile.json --cikti-dir sonuclar/istatistik/<ad>
      aile.json = {"metrik":"val_acc","hipotezler":[{"id":"H_P1","aciklama":"R − B2","a":{"1000":0.71,...},"b":{...}}, ...]}
  python scripts/istatistik.py kosumlardan --kok WS --metrik val_acc --id X --kol-a '^R_T94$' --kol-b '^B2_T94$' >> girdi
  python scripts/istatistik.py guc --sigma-d 0.004 [--delta 0.003] [--alfa 0.05] [--m 9]
Test kümesi metrikleri (test_*) koşum taramasında REDDEDİLİR (rc=3); K5 test analizi kilit açıldıktan sonra ayrı araçla/izinle.
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

DELTA = 0.003            # 0.3 pp
ALFA = 0.05
BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 20261013  # sabit (ön kayıtta yazılır)


# ───────────── dağılımlar ─────────────
def _betacf(a, b, x, maxit=500, eps=3e-16):
    """Düzenli tamamlanmamış beta için sürekli kesir (Lentz; Numerical Recipes §6.4)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            return h
    raise ArithmeticError("betacf yakınsamadı")


def betainc(a, b, x):
    """I_x(a, b) — düzenli tamamlanmamış beta."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    if math.isinf(t):
        return 1.0 if t > 0 else 0.0
    x = df / (df + t * t)
    kuyruk = 0.5 * betainc(df / 2.0, 0.5, x)   # P(T > |t|)
    return 1.0 - kuyruk if t > 0 else kuyruk


def t_iki_yonlu_p(t, df):
    if not math.isfinite(t):
        return 0.0
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def t_ppf(p, df):
    """t dağılımı nicelik fonksiyonu (ikiye bölme; |hata| < 1e-10)."""
    if not 0.0 < p < 1.0:
        raise ValueError("0<p<1")
    lo, hi = -1e4, 1e4
    for _ in range(200):
        orta = 0.5 * (lo + hi)
        if t_cdf(orta, df) < p:
            lo = orta
        else:
            hi = orta
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


# ───────────── eşleştirme ve testler ─────────────
def eslestir(a, b):
    """a, b: {seed: değer}. Ortak seed'ler (sıralı) için d = a − b. Dönüş: (seedler, d ndarray, eşleşmeyen)."""
    a = {int(k): float(v) for k, v in a.items()}
    b = {int(k): float(v) for k, v in b.items()}
    ortak = sorted(set(a) & set(b))
    eslesmeyen = {"yalniz_a": sorted(set(a) - set(b)), "yalniz_b": sorted(set(b) - set(a))}
    d = np.array([a[s] - b[s] for s in ortak], dtype=float)
    if not np.all(np.isfinite(d)):
        raise ValueError("sonlu olmayan değer")
    return ortak, d, eslesmeyen


def eslestirilmis_t(d):
    d = np.asarray(d, dtype=float)
    n = d.size
    if n < 2:
        raise ValueError("eşleştirilmiş t için n ≥ 2")
    ort = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    if se == 0.0:
        t = 0.0 if ort == 0.0 else math.copysign(math.inf, ort)
    else:
        t = ort / se
    return {"n": n, "ortalama": ort, "std": sd, "se": se, "t": t, "df": df, "p": t_iki_yonlu_p(t, df) if se else
            (1.0 if ort == 0.0 else 0.0)}


def _sira(x):
    """Ortalama sıralar (bağlarda ortalama), 1-tabanlı."""
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind="mergesort")
    s = np.empty(len(x))
    i = 0
    xs = x[o]
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        s[o[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return s


def _wilcoxon_kesin_dagilim(n):
    """W+ sayımları: c[w] = {1..n} alt kümelerinden toplamı w olanların sayısı."""
    ust = n * (n + 1) // 2
    c = np.zeros(ust + 1, dtype=object)  # büyük tamsayı güvenli
    c[0] = 1
    for r in range(1, n + 1):
        c[r:] = c[r:] + c[:-r].copy() if r <= ust else c[r:]
    return c


def wilcoxon(d, kesin_n_maks=50):
    """İki yönlü Wilcoxon işaretli sıra. Sıfır farklar atılır ('wilcox'). Dönüş: W+, W−, p, yöntem."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0.0]
    n = d.size
    if n == 0:
        return {"n_etkin": 0, "W_arti": 0.0, "W_eksi": 0.0, "p": 1.0, "yontem": "tum_farklar_sifir"}
    r = _sira(np.abs(d))
    w_arti = float(r[d > 0].sum())
    w_eksi = float(r[d < 0].sum())
    baglar = len(np.unique(np.abs(d))) < n
    if n <= kesin_n_maks and not baglar:
        c = _wilcoxon_kesin_dagilim(n)
        top = 2 ** n
        w = int(round(w_arti))
        alt = sum(int(x) for x in c[:w + 1]) / top
        ust = sum(int(x) for x in c[w:]) / top
        p = min(1.0, 2.0 * min(alt, ust))
        yontem = "kesin"
    else:
        _, say = np.unique(np.abs(d), return_counts=True)
        ort = n * (n + 1) / 4.0
        var = n * (n + 1) * (2 * n + 1) / 24.0 - float(((say ** 3) - say).sum()) / 48.0
        z = (w_arti - ort) / math.sqrt(var) if var > 0 else 0.0
        p = min(1.0, 2.0 * norm_sf(abs(z)))
        yontem = "normal_bag_duzeltmeli"
    return {"n_etkin": n, "W_arti": w_arti, "W_eksi": w_eksi, "istatistik": min(w_arti, w_eksi), "p": p,
            "yontem": yontem}


def bootstrap_ga(d, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED, duzey=0.95):
    """Ortalama farkın yüzdelik bootstrap GA'sı. numpy default_rng(seed) → aynı seed aynı GA."""
    d = np.asarray(d, dtype=float)
    if d.size < 2:
        raise ValueError("bootstrap için n ≥ 2")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(int(B), d.size))
    ort = d[idx].mean(axis=1)
    a = (1.0 - duzey) / 2.0
    lo, hi = np.quantile(ort, [a, 1.0 - a])
    return {"alt": float(lo), "ust": float(hi), "B": int(B), "seed": int(seed), "duzey": duzey, "yontem": "yuzdelik"}


def holm(p, alfa=ALFA):
    """Holm–Bonferroni (adım-aşağı). p: liste ya da {id: p}. Dönüş aynı biçimde {id: {"p","p_holm","red"}} / liste."""
    sozluk = isinstance(p, dict)
    anahtar = list(p.keys()) if sozluk else list(range(len(p)))
    deg = [float(p[k]) for k in anahtar]
    m = len(deg)
    sira = sorted(range(m), key=lambda i: (deg[i], i))
    p_duz = [0.0] * m
    enb = 0.0
    for j, i in enumerate(sira):
        enb = max(enb, min(1.0, (m - j) * deg[i]))
        p_duz[i] = enb
    sonuc = [{"p": deg[i], "p_holm": p_duz[i], "red": p_duz[i] < alfa} for i in range(m)]
    return {k: sonuc[i] for i, k in enumerate(anahtar)} if sozluk else sonuc


def etki_buyuklugu(d):
    d = np.asarray(d, dtype=float)
    n = d.size
    ort = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    dz = ort / sd if sd and math.isfinite(sd) else float("nan")
    j = 1.0 - 3.0 / (4.0 * (n - 1) - 1.0) if n > 2 else float("nan")
    return {"ortalama_fark": ort, "ortalama_fark_pp": 100.0 * ort, "d_z": dz, "g_z": dz * j if math.isfinite(dz) else dz}


def karar(ortalama, p_holm, ga_alt, delta=DELTA, alfa=ALFA):
    if p_holm < alfa and ortalama >= delta and ga_alt > 0:
        return "DOGRULANDI"
    if p_holm < alfa and ortalama > 0:
        return "ANLAMLI_MARJ_ALTI" if ortalama < delta else "ANLAMLI_GA_SIFIRI_KAPSIYOR"
    return "DESTEKLENMEDI"


def seed_sayisi(sigma_d, delta=DELTA, alfa=ALFA, m=9, guc=0.80, n_min=25, n_maks=10_000):
    """Güç kuralı n = max(n_min, ⌈((t_{1−α_H/2} + t_{guc})·σ_d/δ)²⌉), α_H = alfa/m; t serbestlik n−1 ile sabit noktaya yinelenir."""
    a_h = alfa / m
    n = n_min
    for _ in range(100):
        df = max(n - 1, 1)
        gerek = math.ceil(((t_ppf(1 - a_h / 2, df) + t_ppf(guc, df)) * sigma_d / delta) ** 2)
        yeni = max(n_min, min(gerek, n_maks))
        if yeni == n:
            break
        n = yeni
    return {"n": n, "alfa_holm": a_h, "sigma_d": sigma_d, "delta": delta, "guc": guc}


def aile_analizi(hipotezler, delta=DELTA, alfa=ALFA, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED):
    """hipotezler: [{"id","a","b"[,"aciklama","delta","olcek"]}]. Tek Holm ailesi (t-testi p'leri). Dönüş: satır listesi.
    Hipotez başına "delta" verilirse karar o marjla verilir (ON-KAYIT §5 H_P5: göreli hata ölçeği, δ_rel = 0.003/0.3052;
    KULLANICI KARARI 2026-10-19); "olcek" yalnız etiket ("pp" varsayılan | "goreli"). Holm ailesi ve α değişmez."""
    satirlar = []
    for h in hipotezler:
        d_h = float(h.get("delta", delta))
        seedler, d, esm = eslestir(h["a"], h["b"])
        tt = eslestirilmis_t(d)
        wx = wilcoxon(d)
        ga = bootstrap_ga(d, B=B, seed=seed)
        eb = etki_buyuklugu(d)
        satirlar.append({"id": h["id"], "aciklama": h.get("aciklama", ""), "n": tt["n"], "seedler": seedler,
                         "eslesmeyen": esm, "ortalama_fark": tt["ortalama"], "ortalama_fark_pp": eb["ortalama_fark_pp"],
                         "std_fark": tt["std"], "t": tt["t"], "df": tt["df"], "p_t": tt["p"],
                         "p_wilcoxon": wx["p"], "wilcoxon_yontem": wx["yontem"], "W_arti": wx["W_arti"],
                         "ga_alt": ga["alt"], "ga_ust": ga["ust"], "d_z": eb["d_z"], "g_z": eb["g_z"],
                         "delta": d_h, "olcek": h.get("olcek", "pp")})
    hl = holm({s["id"]: s["p_t"] for s in satirlar}, alfa)
    for s in satirlar:
        s["p_holm"] = hl[s["id"]]["p_holm"]
        s["karar"] = karar(s["ortalama_fark"], s["p_holm"], s["ga_alt"], s["delta"], alfa)
    return satirlar


def _kosum_degerleri(kok, desen, metrik):
    if metrik.startswith("test_"):
        raise PermissionError("test_* metrikleri koşum taramasında okunmaz (test kilidi; K5'e kadar).")
    rx = re.compile(desen)
    out = {}
    for d in sorted((Path(kok) / "runs").iterdir()):
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            done = json.loads((d / ".done").read_text(encoding="utf-8"))
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, NotADirectoryError):
            continue
        if done.get("rc") != 0 or not rx.search(str(cfg.get("varyant", ""))) or metrik not in m:
            continue
        s = int(cfg.get("seed", m.get("seed")))
        if s in out:
            raise ValueError(f"{desen}: seed {s} için birden çok koşum ({d.name}) — deseni daralt ya da tekrarı ayıkla")
        out[s] = float(m[metrik])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    a1 = sp.add_parser("analiz")
    a1.add_argument("--girdi", required=True)
    a1.add_argument("--cikti-dir", required=True)
    a1.add_argument("--delta", type=float, default=DELTA)
    a1.add_argument("--alfa", type=float, default=ALFA)
    a1.add_argument("--bootstrap", type=int, default=BOOTSTRAP_B)
    a1.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    a2 = sp.add_parser("kosumlardan")
    a2.add_argument("--kok", required=True)
    a2.add_argument("--metrik", default="val_acc")
    a2.add_argument("--id", required=True)
    a2.add_argument("--kol-a", required=True)
    a2.add_argument("--kol-b", required=True)
    a3 = sp.add_parser("guc")
    a3.add_argument("--sigma-d", type=float, required=True)
    a3.add_argument("--delta", type=float, default=DELTA)
    a3.add_argument("--alfa", type=float, default=ALFA)
    a3.add_argument("--m", type=int, default=9)
    a = p.parse_args(argv)
    if a.komut == "guc":
        print(json.dumps(seed_sayisi(a.sigma_d, a.delta, a.alfa, a.m), ensure_ascii=False))
        return 0
    if a.komut == "kosumlardan":
        try:
            h = {"id": a.id, "aciklama": f"{a.kol_a} − {a.kol_b} ({a.metrik})",
                 "a": _kosum_degerleri(a.kok, a.kol_a, a.metrik), "b": _kosum_degerleri(a.kok, a.kol_b, a.metrik)}
        except PermissionError as e:
            print(f"REDDEDİLDİ: {e}", file=sys.stderr)
            return 3
        print(json.dumps(h, ensure_ascii=False))
        return 0
    girdi = json.loads(Path(a.girdi).read_text(encoding="utf-8"))
    satirlar = aile_analizi(girdi["hipotezler"], a.delta, a.alfa, a.bootstrap, a.seed)
    od = Path(a.cikti_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "aile.json").write_text(json.dumps({"metrik": girdi.get("metrik"), "delta": a.delta, "alfa": a.alfa,
                                              "bootstrap": {"B": a.bootstrap, "seed": a.seed},
                                              "holm_aile": [s["id"] for s in satirlar], "satirlar": satirlar},
                                             ensure_ascii=False, indent=2), encoding="utf-8")
    alanlar = ["id", "n", "ortalama_fark_pp", "std_fark", "t", "df", "p_t", "p_holm", "p_wilcoxon", "ga_alt", "ga_ust",
               "d_z", "g_z", "delta", "olcek", "karar"]
    with open(od / "aile.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar, extrasaction="ignore")
        w.writeheader()
        for s in satirlar:
            w.writerow(s)
    for s in satirlar:
        print(f"{s['id']:<8} n={s['n']:>3} Δ={s['ortalama_fark_pp']:+.3f}pp p_t={s['p_t']:.4g} p_holm={s['p_holm']:.4g} "
              f"GA=[{100 * s['ga_alt']:+.3f},{100 * s['ga_ust']:+.3f}]pp → {s['karar']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

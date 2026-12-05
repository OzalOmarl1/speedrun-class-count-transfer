# -*- coding: utf-8 -*-
"""
guc_hesabi.py — ON-KAYIT §5 güç kuralının doğrulaması (n = 40, σ_d planlama 0.50 pp, Holm 9 test). GPU YOK, torch YOK; yalnız
numpy + scripts/istatistik.py (ön kayıttaki karar fonksiyonlarının kendisi). Hiçbir koşum dosyası okunmaz (yalnız planlama sabitleri).

Hesaplananlar (hepsi planlama değerleriyle; mühürde σ̂_d K4'ten yeniden ölçülür — ON-KAYIT §5):
  1. Formül n'i (istatistik.seed_sayisi) σ_d ∈ {0.27, 0.40, 0.45, 0.50, 0.52, 0.55, 0.60, 0.68} için.
  2. n = 40'ta (ve karşılaştırma için 25'te) seed-eşli fark testinin gücü, α_H = 0.05/9 (Holm'un EN SIKI basamağı → alt sınır):
     (a) yalnız t bileşeni (formülün varsaydığı güç), (b) ön kaydın birleşik "DOĞRULANDI" kuralı (p_Holm < 0.05 VE ortalama ≥ δ
     VE GA alt > 0; GA koşulu p < α_H iken bağlayıcı değildir — örneklemle denetlenir). Gerçek etki Δ ızgarası üzerinde Monte Carlo.
  3. Birleşik kuralın %80 güç verdiği en küçük gerçek etki (MDE_birlesik).
  4. H_P4 (Pareto alanı A, G = {½,1,2}·T_94 log-eşit aralıklı → A = ¼Δ₁ + ½Δ₂ + ¼Δ₃): sd_A = √0.375·σ_d.
  5. H_P5 (KULLANICI KARARI 2026-10-19: göreli hata) d_s = r_s(½T) − r_s(2T), r_s(T) = (err_B0,s − err_B2,s)/err_B0,s;
     δ_rel = 0.3 pp / 30.52 % = 0.00983 (K3 B0_ab94 val hata ortalaması; sabit). Planlama: err_B0(½T) ≈ 0.42, err_B0(2T) ≈ 0.26,
     kollar arası fark yalnız ortalamada; σ_run = 0.355 pp her hücrede (hata-analizi §5 havuzlanmış).

Kullanım:  "$PY" scripts/guc_hesabi.py [--cikti sonuclar/guc/guc_n40.json] [--sim 20000] [--seed 20261019]
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
import istatistik as I  # noqa: E402

DELTA = I.DELTA                 # 0.003 (0.3 pp)
ALFA = I.ALFA                   # 0.05
M_HOLM = 9
SIGMA_RUN = 0.00355             # havuzlanmış run-std (hata-analizi §5; df=20)
SIGMA_D_PLAN = 0.005            # √2 × 0.355 pp ≈ 0.50 pp
ERR_T94 = 0.3052                # K3 B0_ab94 CIFAR-100 val hata ortalaması (hata-analizi §1b)
DELTA_REL = DELTA / ERR_T94     # H_P5 göreli marj (sabit)
ERR_YARIM, ERR_IKI = 0.42, 0.26  # planlama: B0 hata ½T_94 / 2T_94 (KAL2 w1 e3 %48.7, e9.9 %30.6; H03 kartı r 0.107–0.179)


def guc_mc(n, sigma, etki, delta, rng, sim, alfa_h=ALFA / M_HOLM, ga_ornek=300, B=2000):
    """Seed-eşli farklar d ~ N(etki, sigma²), n seed. Dönüş: t-gücü, birleşik güç, GA koşulunun bağlayıcılığı (örneklem)."""
    d = rng.normal(etki, sigma, size=(sim, n))
    ort = d.mean(1)
    sd = d.std(1, ddof=1)
    t = ort / (sd / math.sqrt(n))
    # Holm-düzeltilmiş p (en sıkı basamak): p·9 < 0.05 ⇔ p < α/9 ⇔ |t| > t_{1−α_H/2, n−1} (istatistik.t_ppf)
    tkr = I.t_ppf(1 - alfa_h / 2, n - 1)
    t_red = (np.abs(t) > tkr) & (ort > 0)
    bir = t_red & (ort >= delta)
    # GA koşulu: bootstrap %95 alt sınır > 0 — örneklemde denetle (yüzde kaç birleşik-red'de GA ≤ 0 çıkıyor)
    idx = np.flatnonzero(bir)[:ga_ornek]
    ga_bag = 0
    for i in idx:
        bs = rng.choice(d[i], size=(B, n), replace=True).mean(1)
        if np.quantile(bs, 0.025) <= 0:
            ga_bag += 1
    return float(t_red.mean()), float(bir.mean()), (int(ga_bag), int(len(idx)))


def mde_birlesik(n, sigma, delta, rng, sim, hedef=0.80):
    lo, hi = delta, delta + 4 * sigma / math.sqrt(n) + 0.01
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        _, g, _ = guc_mc(n, sigma, mid, delta, rng, sim, ga_ornek=0)
        lo, hi = (mid, hi) if g < hedef else (lo, mid)
    return hi


def hp5_sd(rng, sim=200000, err_a=ERR_YARIM, err_b=ERR_IKI, sd_a=SIGMA_RUN, sd_b=SIGMA_RUN):
    """d_s = r_s(½T) − r_s(2T) için sd (dört bağımsız kol-hücresi B0/B2 × ½T/2T, ortak gerçek ortalama farkı 0 altında;
    B2 hücre varyansı B0'ınkine eşit varsayılır)."""
    e0a = rng.normal(err_a, sd_a, sim); e2a = rng.normal(err_a, sd_a, sim)
    e0b = rng.normal(err_b, sd_b, sim); e2b = rng.normal(err_b, sd_b, sim)
    r_a = (e0a - e2a) / e0a
    r_b = (e0b - e2b) / e0b
    return float((r_a - r_b).std(ddof=1)), float(r_a.std(ddof=1)), float(r_b.std(ddof=1))


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cikti", default=str(WS / "sonuclar" / "guc" / "guc_n40.json"))
    ap.add_argument("--sim", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--hp5-olcum", type=float, nargs=4, metavar=("ERR_YARIM", "ERR_IKI", "SD_YARIM", "SD_IKI"), default=None,
                    help="H_P5 n'ini ÖLÇÜLMÜŞ değerlerle hesapla (kesir): B0 hatası ½T/2T ve hücre run-std'leri → yalnız H_P5 çıktısı")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    if a.hp5_olcum:
        ea, eb, sa, sb = a.hp5_olcum
        sd5, sda, sdb = hp5_sd(rng, err_a=ea, err_b=eb, sd_a=sa, sd_b=sb)
        n5 = I.seed_sayisi(sd5, delta=DELTA_REL, m=M_HOLM)["n"]
        out = {"zaman": datetime.now().isoformat(timespec="seconds"), "sim": a.sim, "rng_seed": a.seed,
               "girdi": {"err_yarimT": ea, "err_ikiT": eb, "sd_yarimT": sa, "sd_ikiT": sb, "delta_rel": DELTA_REL,
                         "alfa_holm_en_siki": ALFA / M_HOLM, "kaynak": "sonuclar/tahlil-tur1.md §5 (H03 0.5×/2×, n=15)"},
               "sd_d_rel": round(sd5, 5), "sd_r_yarimT": round(sda, 5), "sd_r_ikiT": round(sdb, 5), "formul_n": n5, "guc": {}}
        for n in sorted({40, 66, 69, n5}):
            tg, bg, _ = guc_mc(n, sd5, DELTA_REL, DELTA_REL, rng, a.sim, ga_ornek=0)
            out["guc"][f"n{n}"] = {"guc_t": round(tg, 4), "guc_birlesik_deltada": round(bg, 4),
                                   "mde_birlesik_rel": round(mde_birlesik(n, sd5, DELTA_REL, rng, a.sim), 5)}
        Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
        Path(a.cikti).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    out = {"zaman": datetime.now().isoformat(timespec="seconds"), "sim": a.sim, "rng_seed": a.seed,
           "sabitler": {"delta": DELTA, "alfa": ALFA, "m_holm": M_HOLM, "alfa_holm_en_siki": ALFA / M_HOLM,
                        "sigma_run": SIGMA_RUN, "sigma_d_plan": SIGMA_D_PLAN, "err_T94": ERR_T94, "delta_rel": DELTA_REL,
                        "err_yarimT": ERR_YARIM, "err_ikiT": ERR_IKI}}
    # 1. formül
    out["formul_n"] = {f"{s*100:.2f}pp": I.seed_sayisi(s, m=M_HOLM)["n"] for s in
                       (0.0027, 0.0040, 0.0045, 0.0050, 0.0052, 0.0055, 0.0060, 0.0068)}
    # 2–3. çift karşılaştırmaları (H_P1–H_P3, H_P6–H_P9)
    out["cift"] = {}
    for n in (25, 40):
        sat = {}
        for etki_pp in (0.30, 0.35, 0.40, 0.45, 0.50):
            tg, bg, ga = guc_mc(n, SIGMA_D_PLAN, etki_pp / 100, DELTA, rng, a.sim)
            sat[f"{etki_pp:.2f}pp"] = {"guc_t": round(tg, 4), "guc_birlesik": round(bg, 4), "ga_baglayici": f"{ga[0]}/{ga[1]}"}
        mde = mde_birlesik(n, SIGMA_D_PLAN, DELTA, rng, a.sim)
        sat["mde_birlesik_pp"] = round(100 * mde, 3)
        out["cift"][f"n{n}"] = sat
    # 4. H_P4 (Pareto alanı)
    sd_a = math.sqrt(0.375) * SIGMA_D_PLAN
    tg, bg, _ = guc_mc(40, sd_a, DELTA, DELTA, rng, a.sim, ga_ornek=0)
    out["H_P4"] = {"sd_A_pp": round(100 * sd_a, 4), "n40_etki_0.30pp": {"guc_t": round(tg, 4), "guc_birlesik": round(bg, 4)},
                   "mde_birlesik_pp": round(100 * mde_birlesik(40, sd_a, DELTA, rng, a.sim), 3)}
    # 5. H_P5 (göreli)
    sd5, sda, sdb = hp5_sd(rng)
    tg, bg, _ = guc_mc(40, sd5, DELTA_REL, DELTA_REL, rng, a.sim, ga_ornek=0)
    out["H_P5"] = {"sd_d_rel": round(sd5, 5), "sd_r_yarimT": round(sda, 5), "sd_r_ikiT": round(sdb, 5),
                   "delta_rel": round(DELTA_REL, 5),
                   "n40_etki_delta_rel": {"guc_t": round(tg, 4), "guc_birlesik": round(bg, 4)},
                   "mde_birlesik_rel": round(mde_birlesik(40, sd5, DELTA_REL, rng, a.sim), 5),
                   "formul_n_delta_rel": I.seed_sayisi(sd5, delta=DELTA_REL, m=M_HOLM)["n"]}
    out["H_P5"]["mde_birlesik_pp_esdeger_T94"] = round(100 * out["H_P5"]["mde_birlesik_rel"] * ERR_T94, 3)
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

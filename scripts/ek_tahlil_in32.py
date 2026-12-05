# -*- coding: utf-8 -*-
"""
ek_tahlil_in32.py — EK ön-kayıt (hipotezler/EK-ONKAYIT-IN32-200.md §5–§6) final tahlili. KOŞUMDAN ÖNCE yazıldı ve EK mühüre girer.
YALNIZ bütün EK kuyrukları (ek-in32-{50,200}-b0, ek-in32-{50,200}) bitip `ek_k5_kuyruk_uret.py denetle --dogruluk` temizken BİR KEZ
koşulur; çıktı dizini varsa REDDEDER (ikinci bakış yok).

Birincil (TEK Holm ailesi, 6 test; istatistik.aile_analizi = ana K5 ile aynı: eşleştirilmiş t, Holm, Wilcoxon, bootstrap GA, karar δ 0.3 pp;
sabit n_c = 500, ŞEF KARARI (C)):
  H_E1 R − B0 (IN32-200) · H_E2 R − B2-akt (IN32-200) · H_E3 R − B0 (IN32-50) · H_E4 R − B2-akt (IN32-50) ·
  H_E5 R − B0 (IN32-100@500) · H_E6 R − B2-akt (IN32-100@500); seed 2000–2039, test_acc.
Betimsel (Holm DIŞI, "post-hoc betimsel"): GA ⊂ [−δ, +δ] eşdeğerlik okuması; alan-içi K eğilimi (K ∈ {50, 100, 200} @ n_c 500:
log K'ye karşı seed-ortalama R−B0 / R−B2-akt farklarının OLS eğimi); n_c etkisi (IN32-100@500 ↔ ana K5 IN32-100@≈1217, aynı sınıflar
ve aynı 5 000 test görüntüsü; eşleşmemiş, yeniden koşulmaz); Tiny-ortak sınıflar çıkarılmış sınıf-başı doğruluk ortalaması (alt_grup).
Kaynak: runs/*/ (config.kuyruk ∈ EK kuyrukları, .done rc == 0, metrics.test_acc). *_suretekrar koşumları doğruluk için KULLANILMAZ
(§8 termal: doğruluk orijinal koşumdan). Bir (varyant, seed) için iki orijinal koşum ya da eksik seed → DUR rc=2.

  "$PY" scripts/ek_tahlil_in32.py [--cikti-dir sonuclar/ek_in32]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import istatistik as I  # noqa: E402

VERI = {"in32_50": "imagenet32_50", "in32_100n500": "imagenet32_100_n500", "in32_200": "imagenet32_200"}
K_DEGER = {"in32_50": 50, "in32_100n500": 100, "in32_200": 200}
KUYRUKLAR = ["ek-in32-50-b0", "ek-in32-50", "ek-in32-100n500-b0", "ek-in32-100n500", "ek-in32-200-b0", "ek-in32-200"]
SEED = list(range(2000, 2040))
HIPOTEZ = [("H_E1", "in32_200", "B0"), ("H_E2", "in32_200", "B2_akt"), ("H_E3", "in32_50", "B0"), ("H_E4", "in32_50", "B2_akt"),
           ("H_E5", "in32_100n500", "B0"), ("H_E6", "in32_100n500", "B2_akt")]
K5_IN32 = {"kuyruklar": ["k5-in32-b0", "k5-in32"], "kisa": "in32"}


class Dur(Exception):
    pass


def kosumlar(kok, kuyruklar):
    out = {}
    for d in sorted((Path(kok) / "runs").iterdir()):
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            jd = json.loads((d / ".done").read_text(encoding="utf-8"))
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, NotADirectoryError):
            continue
        if c.get("kuyruk") not in kuyruklar or jd.get("rc") != 0 or str(c.get("varyant", "")).endswith("_suretekrar"):
            continue
        v, s = c["varyant"], int(c["seed"])
        if "test_acc" not in m:
            raise Dur(f"{d.name}: test_acc yok")
        if s in out.setdefault(v, {}):
            raise Dur(f"{v} seed {s}: birden çok orijinal koşum ({d.name}) — ayıklanmaz, teşhis")
        out[v][s] = m
    return out


def kol(K, kisa, ad):
    v = f"{ad}_FINAL_{kisa}_T94h"
    x = K.get(v, {})
    return {s: float(x[s]["test_acc"]) for s in x}


def analiz(kok=WS, B=I.BOOTSTRAP_B):
    K = kosumlar(kok, KUYRUKLAR)
    hip = []
    for hid, kisa, rakip in HIPOTEZ:
        a, b = kol(K, kisa, "R"), kol(K, kisa, rakip)
        for ad, x in (("R", a), (rakip, b)):
            if sorted(x) != SEED:
                raise Dur(f"{kisa} {ad}: seed kümesi {len(x)}/40 (eksik {sorted(set(SEED) - set(x))[:5]}) — 40 seed tamamlanmadan tahlil yok")
        hip.append({"id": hid, "a": a, "b": b, "aciklama": f"R − {rakip} ({VERI[kisa]}, test, T_94^{kisa})"})
    satir = I.aile_analizi(hip, B=B)
    for s in satir:
        s["esdegerlik_betimsel"] = bool(-s["delta"] < s["ga_alt"] and s["ga_ust"] < s["delta"])
    betimsel = {"K_tablosu": {}, "K_egilimi": {}, "n_c_etkisi": {}, "tiny_disi": {}}
    tiny = {}
    for kisa, v in VERI.items():
        hz = json.loads((Path(kok) / "data" / "hazir" / v / "hazirlama.json").read_text(encoding="utf-8"))
        wn = json.loads((Path(kok) / "data" / "hazir" / v / "wnids.json").read_text(encoding="utf-8"))["wnids"]
        tiny[kisa] = [i for i, w in enumerate(wn) if w in set(hz.get("tiny_kesisim_wnid") or [])]
    for kisa in VERI:
        r = {}
        for ad in ("R", "B0", "B2_akt"):
            x = K.get(f"{ad}_FINAL_{kisa}_T94h", {})
            acc = []
            for s in SEED:
                ag = (x.get(s) or {}).get("alt_grup") or {}
                ks = [k for k in ag if int(k.split("_")[1]) not in set(tiny[kisa])]
                if ks:
                    acc.append(float(np.mean([ag[k] for k in ks])))
            r[ad] = {"n": len(acc), "ort": float(np.mean(acc)) if acc else None}
        betimsel["tiny_disi"][kisa] = {"tiny_ortak_sinif_n": len(tiny[kisa]), "kollar": r}
    K5 = kosumlar(kok, K5_IN32["kuyruklar"])

    def fark(Kx, kisa, rakip):
        Rk, Bk = kol(Kx, kisa, "R"), kol(Kx, kisa, rakip)
        return [Rk[s] - Bk[s] for s in SEED if s in Rk and s in Bk]

    for kisa in VERI:
        row = {"K": K_DEGER[kisa], "n_c": 500}
        for rakip in ("B0", "B2_akt"):
            d = fark(K, kisa, rakip)
            row[f"R-{rakip}_pp"] = 100 * float(np.mean(d)) if d else None
        betimsel["K_tablosu"][kisa] = row
    for rakip in ("B0", "B2_akt"):
        x = np.log([K_DEGER[k] for k in VERI])
        y = [betimsel["K_tablosu"][k][f"R-{rakip}_pp"] for k in VERI]
        if None not in y:
            betimsel["K_egilimi"][f"R-{rakip}"] = {"egim_pp_log_K": float(np.polyfit(x, y, 1)[0]), "nokta": 3,
                                                   "not": "betimsel; 3 nokta, GA yok, Holm dışı"}
        d500, d1217 = fark(K, "in32_100n500", rakip), fark(K5, K5_IN32["kisa"], rakip)
        betimsel["n_c_etkisi"][f"R-{rakip}"] = {
            "n_c_500_pp": 100 * float(np.mean(d500)) if d500 else None, "n_c_1217_pp_K5": 100 * float(np.mean(d1217)) if d1217 else None,
            "not": "aynı 100 sınıf, aynı 5 000 test görüntüsü; ayrı koşumlar (eşleşmemiş), betimsel"}
    return {"birincil": satir, "betimsel": betimsel}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--cikti-dir", default=str(WS / "sonuclar" / "ek_in32"))
    a = p.parse_args(argv)
    cd = Path(a.cikti_dir)
    if cd.exists():
        print(f"[ek_tahlil] REDDEDİLDİ rc=2: {cd} var — tahlil BİR KEZ koşulur", file=sys.stderr)
        return 2
    try:
        r = analiz()
    except Dur as e:
        print(f"[ek_tahlil] DUR rc=2: {e}", file=sys.stderr)
        return 2
    cd.mkdir(parents=True)
    (cd / "aile.json").write_text(json.dumps(r, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    L = ["# EK tahlil — ImageNet32 K ∈ {50, 100, 200} @ n_c 500 (TEK Holm ailesi, 6 test; EK-ONKAYIT §5)", "",
         "| Id | karşılaştırma | n | ort. fark (pp) | %95 GA (pp) | p_t | p_Holm | karar | GA ⊂ ±δ (betimsel) |", "|---|---|---|---|---|---|---|---|---|"]
    for s in r["birincil"]:
        L.append(f"| {s['id']} | {s['aciklama']} | {s['n']} | {100 * s['ortalama_fark']:+.3f} | [{100 * s['ga_alt']:+.3f}, {100 * s['ga_ust']:+.3f}] | "
                 f"{s['p_t']:.3g} | {s['p_holm']:.3g} | {s['karar']} | {'evet' if s['esdegerlik_betimsel'] else 'hayır'} |")
    L += ["", "## Betimsel (Holm dışı, post-hoc betimsel)", "", "```", json.dumps(r["betimsel"], ensure_ascii=False, indent=1), "```"]
    (cd / "tahlil-ek-in32.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

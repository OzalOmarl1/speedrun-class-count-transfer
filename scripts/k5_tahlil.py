# -*- coding: utf-8 -*-
"""
k5_tahlil.py — K5 (kilitli test, BİR KEZ) final tahlili: ON-KAYIT §5 birincil aile H_P1…H_P9 (tek Holm ailesi) + §6 ikincil/betimsel.
RUNBOOK 4.9: bütün K5 kuyrukları bitip `denetle --dogruluk` temizken koşulur; hedef doğrulukları burada BİRLİKTE açılır.

Kaynak: runs/*/ (config.json:kuyruk ∈ K5 kuyrukları, .done:rc == 0, metrics.json:test_acc). Bir (varyant, seed) için birden çok koşum → DUR rc=2
(seed seçimi olmasın diye tekrar ayıklanmaz). Karar istatistiği `istatistik.aile_analizi` (eşleştirilmiş t, Holm, Wilcoxon, bootstrap GA).

  H_P1 R − B2 @T_94 · H_P2 R − B0 @T_94 · H_P3 R − B1 @T_94  (CIFAR-100, 1000–1039)
  H_P4 A(R,B2) = G üzerinde log-T yamuk ortalaması, seed başına (1000–1039), a = A_s, b = 0
  H_P5 göreli: r_s(T) = (err_B0 − err_B2)/err_B0; d_s = r_s(½T_94) − r_s(2T_94) (1000–1068), δ_rel = 0.003/0.3052
  H_P6 R − B0 (Tiny) · H_P7 R − B0 (IN32) · H_P8 R − B2-akt (Tiny) · H_P9 R − B2-akt (IN32)   (2000–2039)

Kullanım (Git Bash, env.sh):  "$PY" scripts/k5_tahlil.py --cikti-dir sonuclar/k5
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import istatistik as I  # noqa: E402

KUYRUKLAR = ["k5-cifar100", "k5-cifar100-devam", "k5-cifar100-betimsel", "k5-tiny-b0", "k5-tiny", "k5-in32-b0", "k5-in32",
             "k5-tiny-b2hedef"]
G = [26.21, 52.42, 104.84]
DELTA_REL = 0.003 / 0.3052
C100 = list(range(1000, 1040))
UC = list(range(1000, 1069))
HEDEF = list(range(2000, 2040))
B2_HEDEF_TINY = "B2_akt_tinyimagenet32_T107.063_5d90b5153ea6"


class Dur(Exception):
    pass


def kosumlar(kok):
    """{varyant: {seed: metrics}} — yalnız K5 kuyrukları, rc == 0."""
    out = {}
    for d in sorted((Path(kok) / "runs").iterdir()):
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            jd = json.loads((d / ".done").read_text(encoding="utf-8"))
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, NotADirectoryError):
            continue
        if c.get("kuyruk") not in KUYRUKLAR or jd.get("rc") != 0:
            continue
        v, s = c["varyant"], int(c["seed"])
        if "test_acc" not in m:
            raise Dur(f"{d.name}: test_acc yok")
        if s in out.setdefault(v, {}):
            raise Dur(f"{v} seed {s}: birden çok koşum ({d.name}) — tekrar ayıklanmaz, teşhis gerekir")
        out[v][s] = {**m, "_run": d.name}
    return out


def acc(K, v, seedler):
    if v not in K:
        raise Dur(f"varyant yok: {v}")
    eksik = [s for s in seedler if s not in K[v]]
    if eksik:
        raise Dur(f"{v}: eksik seed {eksik[:5]}… ({len(eksik)})")
    return {str(s): float(K[v][s]["test_acc"]) for s in seedler}


def a_puani(dlar):
    """log-T yamuk ortalaması (ON-KAYIT §5 H_P4)."""
    top = sum(0.5 * (dlar[i] + dlar[i + 1]) * math.log(G[i + 1] / G[i]) for i in range(len(G) - 1))
    return top / math.log(G[-1] / G[0])


def birincil(K):
    R1, B2_1, B0_1 = (acc(K, f"{k}_FINAL_cifar100_g1", C100) for k in ("R", "B2", "B0"))
    B1_1 = acc(K, "B1_FINAL_cifar100_g1", C100)
    R = [acc(K, f"R_FINAL_cifar100_g{g}", C100) for g in ("05", "1", "2")]
    B2 = [acc(K, f"B2_FINAL_cifar100_g{g}", C100) for g in ("05", "1", "2")]
    A = {s: a_puani([R[i][s] - B2[i][s] for i in range(3)]) for s in R1}
    B0u = [acc(K, f"B0_FINAL_cifar100_g{g}", UC) for g in ("05", "2")]
    B2u = [acc(K, f"B2_FINAL_cifar100_g{g}", UC) for g in ("05", "2")]

    def r(i, s):
        e0, e2 = 1 - B0u[i][s], 1 - B2u[i][s]
        return (e0 - e2) / e0

    hp5a = {s: r(0, s) for s in B0u[0]}
    hp5b = {s: r(1, s) for s in B0u[0]}
    Rt, B0t, B2t = (acc(K, f"{k}_FINAL_tiny_T94h", HEDEF) for k in ("R", "B0", "B2_akt"))
    Ri, B0i, B2i = (acc(K, f"{k}_FINAL_in32_T94h", HEDEF) for k in ("R", "B0", "B2_akt"))
    return [
        {"id": "H_P1", "aciklama": "R − B2 @T_94 (CIFAR-100 test)", "a": R1, "b": B2_1},
        {"id": "H_P2", "aciklama": "R − B0 @T_94 (CIFAR-100 test)", "a": R1, "b": B0_1},
        {"id": "H_P3", "aciklama": "R − B1 @T_94 (CIFAR-100 test)", "a": R1, "b": B1_1},
        {"id": "H_P4", "aciklama": "A(R,B2): G üzerinde log-T yamuk ortalaması (CIFAR-100 test)", "a": A, "b": {s: 0.0 for s in A}},
        {"id": "H_P5", "aciklama": "Λ_rel(½T_94) − Λ_rel(2T_94), Λ_rel = (err_B0 − err_B2)/err_B0 (CIFAR-100 test)",
         "a": hp5a, "b": hp5b, "delta": DELTA_REL, "olcek": "goreli"},
        {"id": "H_P6", "aciklama": "R − B0 (Tiny-ImageNet32 test, T_94^tiny)", "a": Rt, "b": B0t},
        {"id": "H_P7", "aciklama": "R − B0 (ImageNet32-100 test, T_94^in32)", "a": Ri, "b": B0i},
        {"id": "H_P8", "aciklama": "R − B2-aktarım (Tiny-ImageNet32 test)", "a": Rt, "b": B2t},
        {"id": "H_P9", "aciklama": "R − B2-aktarım (ImageNet32-100 test)", "a": Ri, "b": B2i},
    ]


def ozet(K, v):
    x = K.get(v, {})
    a = np.array([m["test_acc"] for m in x.values()], dtype=float)
    t = np.array([m.get("egitim_sure_sn") for m in x.values() if m.get("egitim_sure_sn") is not None], dtype=float)
    nt = np.array([m.get("test_acc_notta") for m in x.values() if m.get("test_acc_notta") is not None], dtype=float)
    return {"varyant": v, "n": int(a.size), "ort": float(a.mean()) if a.size else None,
            "std": float(a.std(ddof=1)) if a.size > 1 else None, "ort_notta": float(nt.mean()) if nt.size else None,
            "egitim_sure_medyan": float(np.median(t)) if t.size else None,
            "ece_ort": float(np.mean([m["test_ece"] for m in x.values() if "test_ece" in m])) if x else None}


def ikincil(K):
    """§6 — Holm dışı, keşif/betimsel. Ayrı aile (Holm yok); yalnız eşleştirilmiş t + GA bilgi amaçlı."""
    d = {}
    hp = []
    for g in ("05", "2"):
        hp.append({"id": f"pp_Λ_g{g}", "a": acc(K, f"B2_FINAL_cifar100_g{g}", UC), "b": acc(K, f"B0_FINAL_cifar100_g{g}", UC)})
    l05 = {s: hp[0]["a"][s] - hp[0]["b"][s] for s in hp[0]["a"]}
    l2 = {s: hp[1]["a"][s] - hp[1]["b"][s] for s in hp[1]["a"]}
    kesif = [{"id": "H_P5_pp", "aciklama": "Λ(½T) − Λ(2T), Λ = acc_B2 − acc_B0 (pp; ikincil)", "a": l05, "b": l2}]
    for g, ad in (("05", "½T_94"), ("2", "2T_94")):
        kesif.append({"id": f"R−B2@{ad}", "aciklama": f"R − B2 @{ad} (CIFAR-100 test)",
                      "a": acc(K, f"R_FINAL_cifar100_g{g}", C100), "b": acc(K, f"B2_FINAL_cifar100_g{g}", C100)})
        kesif.append({"id": f"R−B0@{ad}", "aciklama": f"R − B0 @{ad} (CIFAR-100 test)",
                      "a": acc(K, f"R_FINAL_cifar100_g{g}", C100), "b": acc(K, f"B0_FINAL_cifar100_g{g}", C100)})
    if B2_HEDEF_TINY in K:
        kesif.append({"id": "R−B2hedef@Tiny", "aciklama": "R − B2-hedef (Tiny test; B2-hedef azaltılmış ≤8 GPU-sa, ikincil)",
                      "a": acc(K, "R_FINAL_tiny_T94h", HEDEF), "b": acc(K, B2_HEDEF_TINY, HEDEF)})
        kesif.append({"id": "B2hedef−B2akt@Tiny", "aciklama": "B2-hedef − B2-aktarım (Tiny test)",
                      "a": acc(K, B2_HEDEF_TINY, HEDEF), "b": acc(K, "B2_akt_FINAL_tiny_T94h", HEDEF)})
    abl = list(range(1000, 1010))
    for b in ("batch", "headlr", "lr"):
        kesif.append({"id": f"ablasyon_eksi_{b}", "aciklama": f"R − R_eksi_{b} @T_94 (n=10; tek-bileşen ablasyonu)",
                      "a": acc(K, "R_FINAL_cifar100_g1", abl), "b": acc(K, f"R_FINAL_cifar100_g1_eksi_{b}", abl)})
    satir = []
    for h in kesif:
        r = I.aile_analizi([h])[0]
        r.pop("p_holm", None)
        r["karar"] = "KEŞİF (Holm dışı; karar yok)"
        satir.append(r)
    d["kesif"] = satir
    d["kollar"] = [ozet(K, v) for v in sorted(K)]
    return d


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--kok", default=str(Path(__file__).resolve().parent.parent))
    p.add_argument("--cikti-dir", default="sonuclar/k5")
    a = p.parse_args(argv)
    try:
        K = kosumlar(a.kok)
        hip = birincil(K)
    except Dur as e:
        print(f"[k5_tahlil] DUR rc=2: {e}")
        return 2
    od = Path(a.kok) / a.cikti_dir
    od.mkdir(parents=True, exist_ok=True)
    girdi = od / "aile_girdi.json"
    girdi.write_text(json.dumps({"metrik": "test_acc", "hipotezler": hip}, ensure_ascii=False, indent=1), encoding="utf-8")
    rc = I.main(["analiz", "--girdi", str(girdi), "--cikti-dir", str(od)])
    ik = ikincil(K)
    (od / "ikincil.json").write_text(json.dumps(ik, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n── İKİNCİL (Holm dışı, keşif) ──")
    for s in ik["kesif"]:
        print(f"{s['id']:<22} n={s['n']:>3} Δ={s['ortalama_fark_pp']:+.3f}pp p_t={s['p_t']:.4g} "
              f"GA=[{100 * s['ga_alt']:+.3f},{100 * s['ga_ust']:+.3f}]pp")
    print("\n── KOLLAR (test_acc ort ± std, TTA'sız ort, eğitim süresi medyanı) ──")
    for k in ik["kollar"]:
        print(f"{k['varyant']:<46} n={k['n']:>3} {100 * k['ort']:.2f} ± {100 * (k['std'] or 0):.2f}  "
              f"notta {100 * (k['ort_notta'] or float('nan')):.2f}  t̃={k['egitim_sure_medyan']:.2f}s")
    return rc


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""
k6_uzun_format.py — G3 (makale için sonradan eklendi — deney-gelistirici, 2026-10-27).

K5 final koşumlarının seed-düzeyi uzun-format tablosu (süre–doğruluk ve FLOP figürleri için). Koşum süzgeci k5_tahlil.kosumlar ile
BİREBİR aynıdır (K5 kuyrukları, .done rc == 0, (varyant, seed) tekrarı → DUR). Yeni koşum/seçim yok; yalnız metrics.json + meta.json okunur.

Doğrulama (bağlayıcı): varyant başına ortalama/std/notta/medyan süre/ECE → sonuclar/k5/ikincil.json:kollar ile |fark| ≤ 1e-9;
sonuclar/leaderboard.csv ile yazıldığı 6 ondalık hassasiyette (round(x, 6) == değer; süre 3 ondalık) birebir. Uyuşmazlıkta rc=2 (DUR).

Çıktı: sonuclar/k6/k5_uzun.csv
Kullanım (Git Bash):  source env/env.sh && CUDA_VISIBLE_DEVICES= "$PY" scripts/k6_uzun_format.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k6_ortak as O  # noqa: E402

SUTUN = ["varyant", "kol", "veri", "G_etiket", "T_sn", "seed", "test_acc", "test_acc_notta", "test_nll", "test_ece",
         "egitim_sure_sn", "sure_orani_T", "sure_gecerli", "epoch", "epoch_hyp", "adim", "ornek_gecis", "flop_tahmini", "flop_egitim",
         "flop_tta", "flop_ileri_ornek", "param_sayisi", "tta_level", "derle", "norm", "batch_size", "genislik_carpani", "kuyruk", "run_id",
         "kaynak"]


def satirlar_uret(K):
    out = []
    for v in sorted(K):
        kol, veri, g, T = O.kol_coz(v)
        for s in sorted(K[v]):
            m = K[v][s]
            rd = O.WS / "runs" / m["_run"]
            meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
            cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
            he = meta.get("hyp_etkin") or {}
            gen = (he.get("net", {}).get("widths", {}).get("block1"))
            out.append({
                "varyant": v, "kol": kol, "veri": veri, "G_etiket": g, "T_sn": T, "seed": int(s),
                "test_acc": float(m["test_acc"]), "test_acc_notta": m.get("test_acc_notta"), "test_nll": m.get("test_nll"),
                "test_ece": m.get("test_ece"), "egitim_sure_sn": m.get("egitim_sure_sn"),
                "sure_orani_T": m["egitim_sure_sn"] / T if m.get("egitim_sure_sn") is not None else None,
                "sure_gecerli": m.get("sure_gecerli"), "epoch": m.get("epoch"), "epoch_hyp": m.get("epoch_hyp"), "adim": m.get("adim"),
                "ornek_gecis": m.get("ornek_gecis"), "flop_tahmini": m.get("flop_tahmini"), "flop_egitim": m.get("flop_egitim"),
                "flop_tta": m.get("flop_tta"), "flop_ileri_ornek": m.get("flop_ileri_ornek"), "param_sayisi": m.get("param_sayisi"),
                "tta_level": m.get("tta_level"), "derle": bool(meta.get("derle")), "norm": meta.get("norm"),
                "batch_size": he.get("opt", {}).get("batch_size", m.get("batch")),
                "genislik_carpani": (gen / 64.0) if gen else None,
                "kuyruk": cfg.get("kuyruk"), "run_id": m["_run"],
                "kaynak": f"runs/{m['_run']}/metrics.json+meta.json",
            })
    return out


def dogrula(satir):
    """ikincil.json:kollar (tam hassasiyet, ≤1e-9) ve leaderboard.csv (yazılı hassasiyet) ile karşılaştır. Dönüş: (hata listesi, rapor)."""
    ik = json.loads((O.WS / "sonuclar" / "k5" / "ikincil.json").read_text(encoding="utf-8"))["kollar"]
    lb = list(csv.DictReader(open(O.WS / "sonuclar" / "leaderboard.csv", encoding="utf-8")))
    grup = {}
    for r in satir:
        grup.setdefault(r["varyant"], []).append(r)
    hata, rapor = [], []
    maks = 0.0
    for k in ik:
        v = k["varyant"]
        x = grup.get(v, [])
        a = np.array([r["test_acc"] for r in x])
        nt = np.array([r["test_acc_notta"] for r in x if r["test_acc_notta"] is not None])
        t = np.array([r["egitim_sure_sn"] for r in x if r["egitim_sure_sn"] is not None])
        e = np.array([r["test_ece"] for r in x if r["test_ece"] is not None])
        bizim = {"n": a.size, "ort": a.mean(), "std": a.std(ddof=1), "ort_notta": nt.mean(), "egitim_sure_medyan": np.median(t),
                 "ece_ort": e.mean()}
        if bizim["n"] != k["n"]:
            hata.append(f"{v}: n {bizim['n']} ≠ {k['n']}")
        for alan in ("ort", "std", "ort_notta", "egitim_sure_medyan", "ece_ort"):
            fark = abs(float(bizim[alan]) - float(k[alan]))
            maks = max(maks, fark)
            if fark > 1e-9:
                hata.append(f"{v}: {alan} |fark| {fark:.3g} > 1e-9")
    for r in lb:
        v = r["varyant"]
        x = grup.get(v, [])
        a = np.array([q["test_acc"] for q in x])
        nt = np.array([q["test_acc_notta"] for q in x])
        t = np.array([q["egitim_sure_sn"] for q in x])
        e = np.array([q["test_ece"] for q in x])
        kars = [("n", a.size, int(r["n"]), 0), ("test_acc_ort", a.mean(), float(r["test_acc_ort"]), 6),
                ("test_acc_std", a.std(ddof=1), float(r["test_acc_std"]), 6), ("test_acc_notta_ort", nt.mean(), float(r["test_acc_notta_ort"]), 6),
                ("egitim_sure_medyan_sn", np.median(t), float(r["egitim_sure_medyan_sn"]), 3), ("test_ece_ort", e.mean(), float(r["test_ece_ort"]), 6)]
        for ad, b, l, nd in kars:
            if (round(float(b), nd) if nd else int(b)) != l:
                hata.append(f"leaderboard {v}: {ad} {b} → round {round(float(b), nd)} ≠ {l}")
    rapor.append(f"ikincil.json kolları: {len(ik)} varyant × 5 alan; maks |fark| = {maks:.3g} (eşik 1e-9)")
    rapor.append(f"leaderboard.csv: {len(lb)} satır × 6 alan, yazılı hassasiyette (6 ondalık; süre 3) karşılaştırıldı")
    eksik = sorted(set(grup) - {k['varyant'] for k in ik})
    if eksik:
        hata.append(f"ikincil.json'da olmayan varyant: {eksik}")
    return hata, rapor, maks


def main():
    O.test_kilidi_kontrol()
    K = O.k5_kosumlar()
    s = satirlar_uret(K)
    hata, rapor, maks = dogrula(s)
    for r in rapor:
        print("[G3 doğrulama]", r)
    if hata:
        for h in hata:
            print("[G3 DUR]", h)
        return 2
    yol = O.yaz_csv("k5_uzun.csv", s, SUTUN)
    O.meta_kaydet("G3", __file__, [yol],
                  {"runs": "runs/*/ (config.kuyruk ∈ k5_tahlil.KUYRUKLAR, .done rc==0)",
                   "ikincil.json_sha256": O.sha256(O.WS / "sonuclar/k5/ikincil.json"),
                   "leaderboard.csv_sha256": O.sha256(O.WS / "sonuclar/leaderboard.csv")},
                  {"dogrulama": rapor, "maks_abs_fark_ikincil": maks, "durum": "GEÇTİ", "etiket": O.ETIKET})
    print(f"[G3] {len(s)} satır, {len({r['varyant'] for r in s})} varyant; doğrulama GEÇTİ (maks |fark| {maks:.3g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

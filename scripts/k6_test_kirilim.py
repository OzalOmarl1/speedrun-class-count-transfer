# -*- coding: utf-8 -*-
"""
k6_test_kirilim.py — G1 + G2 (makale için sonradan eklendi — deney-gelistirici, 2026-10-27).

G1  Test hata kırılımı (ON-KAYIT §6 ikincil: süper-sınıf, kalibrasyon). CIFAR-100: R, B0, B2 @ {½T, T, 2T}_94 + B1 @T_94; seed 1000–1039
    (H_P1–H_P4 ile aynı eşli seed bloğu). Kaynak: runs/*FINAL_cifar100*/preds_test.pt (logits_tta, kolun tta_level'ı; argmax) +
    data/hazir/cifar100/coarse.pt (fine_to_coarse, test_coarse) + metrics.json (test_nll, test_ece, test_acc_notta).
    Hedefler (Tiny-ImageNet32, ImageNet32-100; preds yok — konsol maskesi): metrics.json:alt_grup (sınıf başı doğruluk) + test_nll/test_ece;
    kollar R, B0, B2-aktarım (+ Tiny'de B2-hedef), seed 2000–2039.
G2  Yakın-kopya duyarlılığı (ON-KAYIT-TASLAK.md:57, :397). Birincil tanım (ON-KAYIT:57): "bizim dHash ≤4 listemiz + ciFAIR'in yayımlanan
    kopya listesi" → çıkarılan = dhash_dup_idx.json:test_idx ∪ cifair_dup_idx.json:train_yakin_kopya_test_idx. Ek (betimsel) alt kümeler:
    yalnız ciFAIR, yalnız dHash≤4, ciFAIR + test-içi yinelenenler (Barz & Denzler %10 tanımı). Kalan alt kümede H_P1–H_P4 farkları
    (eşli seed, istatistik.py: eslestirilmis_t + bootstrap_ga B=10 000 seed 20261013; H_P4 = k5_tahlil.a_puani).

Hepsi BETİMSEL: test bir kez açıldı (sonuclar/tahlil-k5.md); bu betik seçim/ayar yapmaz, seed atmaz, kol eklemez. CPU (map_location="cpu").
Tutarlılık denetimleri: preds idx permütasyonu, coarse eşlemesi, preds-argmax doğruluğu ↔ metrics.test_acc, sınıf doğruluğu ↔ alt_grup;
tam kümede preds'ten hesaplanan H_P1–H_P4 farkı ↔ sonuclar/k5/aile.csv. Uyuşmazlıklar SAYILIR ve raporlanır (bastırılmaz).

Çıktılar (sonuclar/k6/): test_kirilim_kol.csv, test_kirilim_kol_fark.csv, test_kirilim_superclass.csv, test_kirilim_superclass_fark.csv,
  test_kirilim_sinif.csv, test_kirilim_sinif_ozet.csv, yakin_kopya.csv, yakin_kopya_kol.csv
Kullanım:  source env/env.sh && CUDA_VISIBLE_DEVICES= "$PY" scripts/k6_test_kirilim.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k6_ortak as O  # noqa: E402

I, K5 = O.I, O.K5
C100 = K5.C100
HEDEF = K5.HEDEF
GLER = ("g05", "g1", "g2")
KAYNAK_PREDS = "runs/<run>/preds_test.pt + data/hazir/cifar100/coarse.pt"


def yakin_kopya_kumeleri():
    d = O.WS / "data" / "hazir" / "cifar100"
    c = json.loads((d / "cifair_dup_idx.json").read_text(encoding="utf-8"))
    h = json.loads((d / "dhash_dup_idx.json").read_text(encoding="utf-8"))
    cif = set(int(i) for i in c["train_yakin_kopya_test_idx"])
    dh = set(int(i) for i in h["test_idx"])
    ici = set(int(i) for i in c["test_ici_yinelenen_test_idx"])
    assert len(cif) == c["n"] == 891 and len(dh) == h["n"] == 528 and h["esik"] == 4, "indis dosyası beklenen sayıda değil"
    return {
        "birlesik_onkayit": (cif | dh, "ciFAIR train-yakın-kopya (891) ∪ dHash≤4 (528) — ON-KAYIT-TASLAK.md:57 birincil tanım", True),
        "cifair": (cif, "yalnız ciFAIR train-yakın-kopya listesi (891; exact+near+very similar)", False),
        "dhash4": (dh, "yalnız dHash-64 Hamming ≤4 test→train (528)", False),
        "cifair_test_ici_dahil": (cif | ici, "ciFAIR train-yakın-kopya ∪ test-içi yinelenen (200 indis / 104 çift) — Barz & Denzler %10 tanımı", False),
    }, {"cifair_dup_idx.json_sha256": O.sha256(d / "cifair_dup_idx.json"), "dhash_dup_idx.json_sha256": O.sha256(d / "dhash_dup_idx.json"),
        "coarse.pt_sha256": O.sha256(d / "coarse.pt")}


def kosum_ozeti(rd, f2c, test_coarse, maskeler):
    p = torch.load(rd / "preds_test.pt", map_location="cpu", weights_only=False)
    idx = p["idx"].numpy()
    n = idx.size
    if n != 10000 or not np.array_equal(np.sort(idx), np.arange(n)):
        raise SystemExit(f"[G1] DUR: {rd.name} idx 0..9999 permütasyonu değil")
    sira = np.argsort(idx)  # test.pt sırasına diz
    z = p["logits_tta"].float().numpy()[sira]
    y = p["labels"].numpy()[sira]
    if not np.array_equal(f2c[y], test_coarse):
        raise SystemExit(f"[G1] DUR: {rd.name} coarse eşlemesi tutarsız")
    pred = z.argmax(1)
    dogru = pred == y
    cp = f2c[pred]
    ct = test_coarse
    sinif = np.array([dogru[y == c].mean() for c in range(100)])
    sup_f = np.array([dogru[ct == g].mean() for g in range(20)])
    sup_c = np.array([(cp[ct == g] == g).mean() for g in range(20)])
    alt = {}
    for ad, (cik, _, _) in maskeler.items():
        m = np.ones(n, bool)
        m[list(cik)] = False
        alt[ad] = (float(dogru[m].mean()), float(dogru[~m].mean()))
    return {"acc": float(dogru.mean()), "coarse_acc": float((cp == ct).mean()),
            "super_ici_hata": float((~dogru & (cp == ct)).mean()), "super_arasi_hata": float((cp != ct).mean()),
            "sinif": sinif, "sup_fine": sup_f, "sup_coarse": sup_c, "alt": alt, "tta_level": int(p["tta_level"]),
            "classes": list(p["classes"])}


def main():
    O.test_kilidi_kontrol()
    t0 = time.time()
    torch.set_num_threads(4)
    K = O.k5_kosumlar()
    co = torch.load(O.WS / "data/hazir/cifar100/coarse.pt", map_location="cpu", weights_only=False)
    f2c = co["fine_to_coarse"].numpy()
    test_coarse = co["test_coarse"].numpy()
    cnames = list(co["coarse_classes"])
    maskeler, girdi_sha = yakin_kopya_kumeleri()

    # ── CIFAR-100 kolları: preds_test.pt ──
    kollar = [(k, g) for g in GLER for k in ("R", "B0", "B2")] + [("B1", "g1")]
    D = {}  # (kol, g) → {seed: özet}
    uyumsuz_acc, maks_acc, maks_alt = 0, 0.0, 0.0
    sinif_adlari = None
    for kol, g in kollar:
        v = f"{kol}_FINAL_cifar100_{g}"
        D[(kol, g)] = {}
        for s in C100:
            m = K[v][s]
            oz = kosum_ozeti(O.WS / "runs" / m["_run"], f2c, test_coarse, maskeler)
            sinif_adlari = sinif_adlari or oz["classes"]
            fark = abs(oz["acc"] - float(m["test_acc"]))
            maks_acc = max(maks_acc, fark)
            uyumsuz_acc += fark > 1e-6
            ag = np.array([m["alt_grup"][f"sinif_{c}"] for c in range(100)])
            maks_alt = max(maks_alt, float(np.abs(ag - oz["sinif"]).max()))
            oz.update({"test_nll": float(m["test_nll"]), "test_ece": float(m["test_ece"]), "test_acc_metrics": float(m["test_acc"]),
                       "test_acc_notta": float(m["test_acc_notta"])})
            D[(kol, g)][s] = oz
        print(f"[G1] {v}: {len(D[(kol, g)])} seed okundu ({time.time() - t0:.0f} s)")
    G_ad = {g: O.G_T[g][0] for g in GLER}

    # ── G1: kol özeti ──
    kol_rows = []
    for (kol, g), x in D.items():
        r = {"veri": "cifar100", "kol": kol, "G_etiket": G_ad[g], "n": len(x)}
        for alan in ("acc", "test_acc_metrics", "coarse_acc", "super_ici_hata", "super_arasi_hata", "test_nll", "test_ece", "test_acc_notta"):
            st = O.ozet_stat([o[alan] for o in x.values()])
            r[f"{alan}_ort"], r[f"{alan}_std"] = st["ort"], st["std"]
        r["super_ici_pay_ort"] = float(np.mean([o["super_ici_hata"] / (1 - o["acc"]) for o in x.values()]))
        r["kaynak"] = f"{KAYNAK_PREDS} + metrics.json (seed 1000–1039)"
        kol_rows.append(r)
    # hedefler: metrics.json
    hedef_kollar = {"tinyimagenet32": [("R", "R_FINAL_tiny_T94h"), ("B0", "B0_FINAL_tiny_T94h"), ("B2_aktarim", "B2_akt_FINAL_tiny_T94h"),
                                       ("B2_hedef", K5.B2_HEDEF_TINY)],
                    "imagenet32_100": [("R", "R_FINAL_in32_T94h"), ("B0", "B0_FINAL_in32_T94h"), ("B2_aktarim", "B2_akt_FINAL_in32_T94h")]}
    H = {}
    for veri, liste in hedef_kollar.items():
        for kol, v in liste:
            x = {s: K[v][s] for s in HEDEF}
            H[(veri, kol)] = x
            r = {"veri": veri, "kol": kol, "G_etiket": O.T_HEDEF["tiny" if veri.startswith("tiny") else "in32"][0], "n": len(x)}
            for alan, kaynak_alan in (("acc", "test_acc"), ("test_acc_metrics", "test_acc"), ("test_nll", "test_nll"), ("test_ece", "test_ece"),
                                      ("test_acc_notta", "test_acc_notta")):
                st = O.ozet_stat([float(m[kaynak_alan]) for m in x.values()])
                r[f"{alan}_ort"], r[f"{alan}_std"] = st["ort"], st["std"]
            r["kaynak"] = f"runs/*{v}_s20*/metrics.json (seed 2000–2039; preds yok — konsol maskesi)"
            kol_rows.append(r)
    sut_kol = ["veri", "kol", "G_etiket", "n", "acc_ort", "acc_std", "test_acc_metrics_ort", "test_acc_metrics_std", "coarse_acc_ort",
               "coarse_acc_std", "super_ici_hata_ort", "super_ici_hata_std", "super_arasi_hata_ort", "super_arasi_hata_std", "super_ici_pay_ort",
               "test_nll_ort", "test_nll_std", "test_ece_ort", "test_ece_std", "test_acc_notta_ort", "test_acc_notta_std", "kaynak"]
    ciktilar = [O.yaz_csv("test_kirilim_kol.csv", kol_rows, sut_kol)]

    # ── G1: eşli farklar (kol düzeyi metrikler) ──
    karsilastirmalar = [(g, "R", "B0") for g in GLER] + [(g, "R", "B2") for g in GLER] + [("g1", "R", "B1")]
    fark_rows = []
    for g, a, b in karsilastirmalar:
        for alan, birim in (("acc", "kesir"), ("coarse_acc", "kesir"), ("super_ici_hata", "kesir"), ("super_arasi_hata", "kesir"),
                            ("test_nll", "nat"), ("test_ece", "kesir")):
            e = O.eslesik_fark({s: o[alan] for s, o in D[(a, g)].items()}, {s: o[alan] for s, o in D[(b, g)].items()})
            fark_rows.append({"veri": "cifar100", "G_etiket": G_ad[g], "karsilastirma": f"{a}−{b}", "metrik": alan, "birim": birim, **e,
                              "kaynak": f"{KAYNAK_PREDS} + metrics.json; istatistik.py bootstrap_ga"})
    for veri, liste in hedef_kollar.items():
        for b in [k for k, _ in liste if k != "R"]:
            for alan, birim in (("test_acc", "kesir"), ("test_nll", "nat"), ("test_ece", "kesir")):
                e = O.eslesik_fark({s: float(m[alan]) for s, m in H[(veri, "R")].items()}, {s: float(m[alan]) for s, m in H[(veri, b)].items()})
                fark_rows.append({"veri": veri, "G_etiket": O.T_HEDEF["tiny" if veri.startswith("tiny") else "in32"][0],
                                  "karsilastirma": f"R−{b}", "metrik": "acc" if alan == "test_acc" else alan, "birim": birim, **e,
                                  "kaynak": "runs/*/metrics.json; istatistik.py bootstrap_ga"})
    sut_f = ["veri", "G_etiket", "karsilastirma", "metrik", "birim", "n", "ort_fark", "std_fark", "ga_alt", "ga_ust", "p_t_betimsel",
             "seed_pozitif", "seed_negatif", "eslesmeyen", "kaynak"]
    ciktilar.append(O.yaz_csv("test_kirilim_kol_fark.csv", fark_rows, sut_f))

    # ── G1: süper-sınıf ──
    sup_rows, supf_rows = [], []
    for (kol, g), x in D.items():
        F = np.array([o["sup_fine"] for o in x.values()])
        C = np.array([o["sup_coarse"] for o in x.values()])
        for j in range(20):
            sup_rows.append({"G_etiket": G_ad[g], "superclass_id": j, "superclass": cnames[j], "kol": kol, "n_seed": len(x),
                             "n_ornek_seed_basi": int((test_coarse == j).sum()), "fine_acc_ort": F[:, j].mean(),
                             "fine_acc_std": F[:, j].std(ddof=1), "coarse_acc_ort": C[:, j].mean(), "coarse_acc_std": C[:, j].std(ddof=1),
                             "kaynak": f"{KAYNAK_PREDS} (seed 1000–1039)"})
    for g, a, b in karsilastirmalar:
        for j in range(20):
            for alan, ad in (("sup_fine", "fine_acc"), ("sup_coarse", "coarse_acc")):
                e = O.eslesik_fark({s: o[alan][j] for s, o in D[(a, g)].items()}, {s: o[alan][j] for s, o in D[(b, g)].items()})
                supf_rows.append({"G_etiket": G_ad[g], "superclass_id": j, "superclass": cnames[j], "karsilastirma": f"{a}−{b}", "metrik": ad,
                                  "n": e["n"], "ort_fark_pp": 100 * e["ort_fark"], "ga_alt_pp": 100 * e["ga_alt"], "ga_ust_pp": 100 * e["ga_ust"],
                                  "seed_pozitif": e["seed_pozitif"], "seed_negatif": e["seed_negatif"],
                                  "not": "20 süper-sınıf × karşılaştırma ayrı GA; çoklu karşılaştırma düzeltmesi YOK (betimsel)",
                                  "kaynak": f"{KAYNAK_PREDS}; istatistik.py bootstrap_ga"})
    ciktilar.append(O.yaz_csv("test_kirilim_superclass.csv", sup_rows))
    ciktilar.append(O.yaz_csv("test_kirilim_superclass_fark.csv", supf_rows))

    # ── G1: sınıf-başı ──
    sinif_rows, sozet_rows = [], []

    def sinif_karsilastir(veri, G_etiket, kars, A, Bm, adlar, sup, kaynak):
        """A, Bm: {seed: ndarray(K)} sınıf doğrulukları."""
        Kc = len(adlar)
        farklar, gap, gan = [], 0, 0
        for c in range(Kc):
            e = O.eslesik_fark({s: v[c] for s, v in A.items()}, {s: v[c] for s, v in Bm.items()})
            a_o = float(np.mean([v[c] for v in A.values()]))
            b_o = float(np.mean([v[c] for v in Bm.values()]))
            farklar.append(100 * e["ort_fark"])
            gap += e["ga_alt"] > 0
            gan += e["ga_ust"] < 0
            sinif_rows.append({"veri": veri, "G_etiket": G_ad.get(G_etiket, G_etiket), "karsilastirma": kars, "sinif_id": c, "sinif": adlar[c],
                               "superclass": sup[c] if sup else "", "a_ort": a_o, "b_ort": b_o, "ort_fark_pp": 100 * e["ort_fark"],
                               "ga_alt_pp": 100 * e["ga_alt"], "ga_ust_pp": 100 * e["ga_ust"], "seed_pozitif": e["seed_pozitif"],
                               "seed_negatif": e["seed_negatif"], "n": e["n"], "kaynak": kaynak})
        f = np.array(farklar)
        sozet_rows.append({"veri": veri, "G_etiket": G_ad.get(G_etiket, G_etiket), "karsilastirma": kars, "n_sinif": Kc,
                           "n_a_buyuk": int((f > 0).sum()), "n_a_kucuk": int((f < 0).sum()), "n_esit": int((f == 0).sum()),
                           "ort_fark_pp": f.mean(), "medyan_fark_pp": float(np.median(f)), "std_fark_pp": f.std(ddof=1),
                           "q10_pp": float(np.quantile(f, 0.1)), "q90_pp": float(np.quantile(f, 0.9)), "min_pp": f.min(),
                           "min_sinif": adlar[int(f.argmin())], "maks_pp": f.max(), "maks_sinif": adlar[int(f.argmax())],
                           "n_sinif_ga_pozitif": int(gap), "n_sinif_ga_negatif": int(gan),
                           "not": f"{Kc} sınıf ayrı bootstrap GA; çoklu karşılaştırma düzeltmesi YOK — yalnız dağılım betimi",
                           "kaynak": kaynak})

    sup_ad = [cnames[f2c[c]] for c in range(100)]
    for g, a, b in karsilastirmalar:
        sinif_karsilastir("cifar100", g, f"{a}−{b}", {s: o["sinif"] for s, o in D[(a, g)].items()},
                          {s: o["sinif"] for s, o in D[(b, g)].items()}, sinif_adlari, sup_ad, f"{KAYNAK_PREDS} (seed 1000–1039)")
    for veri, liste in hedef_kollar.items():
        Kc = 200 if veri.startswith("tiny") else 100
        al = {k: {s: np.array([m["alt_grup"][f"sinif_{c}"] for c in range(Kc)]) for s, m in H[(veri, k)].items()} for k, _ in liste}
        Gh = O.T_HEDEF["tiny" if veri.startswith("tiny") else "in32"][0]
        for b in [k for k, _ in liste if k != "R"]:
            sinif_karsilastir(veri, Gh, f"R−{b}", al["R"], al[b], [f"sinif_{c}" for c in range(Kc)], None,
                              "runs/*/metrics.json:alt_grup (seed 2000–2039)")
    ciktilar.append(O.yaz_csv("test_kirilim_sinif.csv", sinif_rows))
    ciktilar.append(O.yaz_csv("test_kirilim_sinif_ozet.csv", sozet_rows))

    # ── G2: yakın-kopya duyarlılığı ──
    aile = {r["id"]: r for r in csv.DictReader(open(O.WS / "sonuclar/k5/aile.csv", encoding="utf-8"))}

    def hp_degerleri(secici):
        """secici(özet) → doğruluk. H_P1–H_P4 için (a, b) seed sözlükleri."""
        acc = {(k, g): {s: secici(o) for s, o in D[(k, g)].items()} for (k, g) in D}
        A = {s: K5.a_puani([acc[("R", g)][s] - acc[("B2", g)][s] for g in GLER]) for s in C100}
        return {"H_P1": (acc[("R", "g1")], acc[("B2", "g1")]), "H_P2": (acc[("R", "g1")], acc[("B0", "g1")]),
                "H_P3": (acc[("R", "g1")], acc[("B1", "g1")]), "H_P4": (A, {s: 0.0 for s in A})}

    tam = {h: O.eslesik_fark(*ab) for h, ab in hp_degerleri(lambda o: o["acc"]).items()}
    tam_uyum = {h: abs(100 * tam[h]["ort_fark"] - float(aile[h]["ortalama_fark_pp"])) for h in tam}
    yk_rows, ykk_rows = [], []
    acik = {"H_P1": "R − B2 @T_94", "H_P2": "R − B0 @T_94", "H_P3": "R − B1 @T_94", "H_P4": "A(R,B2) log-T yamuk (½T, T, 2T)"}
    for ad, (cik, tanim, birincil) in maskeler.items():
        alt = {h: O.eslesik_fark(*ab) for h, ab in hp_degerleri(lambda o, ad=ad: o["alt"][ad][0]).items()}
        for h in ("H_P1", "H_P2", "H_P3", "H_P4"):
            yk_rows.append({"alt_kume": ad, "birincil_tanim": birincil, "tanim": tanim, "n_cikarilan": len(cik), "n_kalan": 10000 - len(cik),
                            "hipotez": h, "aciklama": acik[h], "n_seed": alt[h]["n"],
                            "tam_kume_fark_pp": 100 * tam[h]["ort_fark"], "aile_csv_fark_pp": float(aile[h]["ortalama_fark_pp"]),
                            "tam_kume_ga_alt_pp": 100 * tam[h]["ga_alt"], "tam_kume_ga_ust_pp": 100 * tam[h]["ga_ust"],
                            "alt_kume_fark_pp": 100 * alt[h]["ort_fark"], "alt_kume_ga_alt_pp": 100 * alt[h]["ga_alt"],
                            "alt_kume_ga_ust_pp": 100 * alt[h]["ga_ust"], "alt_kume_p_t_betimsel": alt[h]["p_t_betimsel"],
                            "degisim_pp": 100 * (alt[h]["ort_fark"] - tam[h]["ort_fark"]),
                            "seed_pozitif_alt": alt[h]["seed_pozitif"],
                            "kaynak": f"{KAYNAK_PREDS}; data/hazir/cifar100/{{cifair,dhash}}_dup_idx.json; istatistik.py; k5_tahlil.a_puani"})
        for (kol, g), x in D.items():
            ykk_rows.append({"alt_kume": ad, "kol": kol, "G_etiket": G_ad[g], "n_seed": len(x),
                             "acc_tam_ort": float(np.mean([o["acc"] for o in x.values()])),
                             "acc_kalan_ort": float(np.mean([o["alt"][ad][0] for o in x.values()])),
                             "acc_cikarilan_ort": float(np.mean([o["alt"][ad][1] for o in x.values()])),
                             "n_cikarilan": len(cik), "kaynak": KAYNAK_PREDS})
    ciktilar.append(O.yaz_csv("yakin_kopya.csv", yk_rows))
    ciktilar.append(O.yaz_csv("yakin_kopya_kol.csv", ykk_rows))

    denet = {"preds_argmax_vs_metrics_test_acc": {"kosum": len(kollar) * len(C100), "uyumsuz_gt_1e-6": int(uyumsuz_acc), "maks_abs": maks_acc},
             "sinif_acc_vs_alt_grup_maks_abs": maks_alt,
             "tam_kume_HP_vs_aile_csv_maks_abs_pp": {h: v for h, v in tam_uyum.items()},
             "seedler": "CIFAR-100 1000–1039; hedef 2000–2039", "sure_sn": round(time.time() - t0, 1)}
    print("[G1/G2 denetim]", json.dumps(denet, ensure_ascii=False))
    O.meta_kaydet("G1+G2", __file__, ciktilar, {**girdi_sha, "aile.csv_sha256": O.sha256(O.WS / "sonuclar/k5/aile.csv")},
                  {"etiket": "ön-kayıtlı ikincil (ON-KAYIT §6: süper-sınıf, kalibrasyon, yakın-kopya) — betimsel, Holm dışı",
                   "denetim": denet})
    return 0


if __name__ == "__main__":
    sys.exit(main())

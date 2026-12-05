# -*- coding: utf-8 -*-
"""
k6_b2_vs_r_konfig.py — G6 (makale için sonradan eklendi — deney-gelistirici, 2026-10-27).

B2 donmuş konfigürasyonları ile R'nin (ve B0 reçetesinin) parametre tablosu. Her sütun K5'te FİİLEN koşan yapılandırmadır:
runs/*_<varyant>_s1000 (CIFAR-100) / _s2000 (hedef) meta.json:hyp_etkin + meta.norm. Beyan edilen kaynakla çapraz denetlenir:
B2 → sonuclar/b2/<calisma>/dondurulmus.json:params, R → sonuclar/r_hyp/R_<veri>_params.json:params, B0 → sonuclar/b2/c100_T94/denemeler.csv
deneme 0 (= B0 reçetesi, enqueue). Ayrıca B2'nin üç G'deki (½T, T, 2T) donmuş params'ı birbirine eşit mi denetlenir (manifest Belirsizlik 2).
Türetilmiş satırlar: lr_sgd_govde = lr/(1024·(1+1/(1−momentum))) (varyantlar/ortak/airbench94.py:358-359), lr_sgd_head = lr_sgd_govde·head_lr_mult,
head_lr_mutlak = lr·head_lr_mult. hyp_etkin'de alan yoksa reçete varsayılanı (head_lr_mult 1, cutout 0) — "varsayılan" notuyla.

Çıktı: sonuclar/k6/b2_vs_r_konfig.csv
Kullanım:  source env/env.sh && CUDA_VISIBLE_DEVICES= "$PY" scripts/k6_b2_vs_r_konfig.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k6_ortak as O  # noqa: E402

PARAM = ["lr", "momentum", "weight_decay", "bias_scaler", "label_smoothing", "whiten_bias_epochs", "batch_size", "translate", "cutout",
         "genislik_carpani", "scaling_factor", "batchnorm_momentum", "tta_level", "head_lr_mult", "norm"]
# sütun → (varyant öneki, seed, beyan kaynağı)
SUTUNLAR = [
    ("B0_c100", "B0_FINAL_cifar100_g{g}", 1000, ("b0", None)),
    ("R_c100", "R_FINAL_cifar100_g{g}", 1000, ("r", "sonuclar/r_hyp/R_cifar100_params.json")),
    ("B2_c100", "B2_FINAL_cifar100_g{g}", 1000, ("b2", "sonuclar/b2/c100_T94{x}/dondurulmus.json")),
    ("R_tiny", "R_FINAL_tiny_T94h", 2000, ("r", "sonuclar/r_hyp/R_tiny_params.json")),
    ("B2_aktarim_tiny", "B2_akt_FINAL_tiny_T94h", 2000, ("b2", "sonuclar/b2/c100_T94/dondurulmus.json")),
    ("B2_hedef_tiny", O.K5.B2_HEDEF_TINY, 2000, ("b2", "sonuclar/b2/tiny_T94/dondurulmus.json")),
    ("R_in32", "R_FINAL_in32_T94h", 2000, ("r", "sonuclar/r_hyp/R_in32_params.json")),
    ("B2_aktarim_in32", "B2_akt_FINAL_in32_T94h", 2000, ("b2", "sonuclar/b2/c100_T94/dondurulmus.json")),
]
GX = {"05": "x05", "1": "", "2": "x2"}


def duz(meta):
    he = meta["hyp_etkin"]
    o, a, n = he.get("opt", {}), he.get("aug", {}), he.get("net", {})
    v = {"lr": o["lr"], "momentum": o["momentum"], "weight_decay": o["weight_decay"], "bias_scaler": o["bias_scaler"],
         "label_smoothing": o["label_smoothing"], "whiten_bias_epochs": o["whiten_bias_epochs"], "batch_size": o["batch_size"],
         "translate": a.get("translate"), "cutout": a.get("cutout", 0), "genislik_carpani": n["widths"]["block1"] / 64.0,
         "scaling_factor": n["scaling_factor"], "batchnorm_momentum": n["batchnorm_momentum"], "tta_level": n["tta_level"],
         "head_lr_mult": o.get("head_lr_mult", 1.0), "norm": meta["norm"], "train_epochs": o["train_epochs"]}
    vars_ = [k for k, var in (("cutout", "cutout" not in a), ("head_lr_mult", "head_lr_mult" not in o)) if var]
    return v, vars_


def esit(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))


def main():
    K = O.k5_kosumlar()
    b0_beyan = next(r for r in csv.DictReader(open(O.WS / "sonuclar/b2/c100_T94/denemeler.csv", encoding="utf-8")) if r["deneme"] == "0")
    kol = {}
    denetim = []
    for ad, desen, seed, (tur, beyan) in SUTUNLAR:
        gler = ("05", "1", "2") if "{g}" in desen else (None,)
        paramlar, epochlar, adimlar, notlar = None, {}, {}, []
        for g in gler:
            v = desen.format(g=g) if g else desen
            m = K[v][seed]
            meta = json.loads((O.WS / "runs" / m["_run"] / "meta.json").read_text(encoding="utf-8"))
            p, vars_ = duz(meta)
            if vars_:
                notlar.append(f"hyp_etkin'de yok → reçete varsayılanı: {', '.join(vars_)}")
            epochlar[g or "hedef"] = p.pop("train_epochs")
            adimlar[g or "hedef"] = m.get("adim")
            if paramlar is None:
                paramlar = p
            else:
                fark = [k for k in PARAM if not esit(paramlar[k], p[k])]
                denetim.append(f"{ad}: G'ler arası epoch dışı params {'AYNI' if not fark else 'FARKLI: ' + str(fark)}")
            # beyan çapraz denetimi
            if tur == "b0":
                bey = {k: b0_beyan[k] for k in PARAM}
                kaynak = "sonuclar/b2/c100_T94/denemeler.csv deneme 0"
            else:
                yol = beyan.format(x=GX[g]) if g else beyan
                bey = json.loads((O.WS / yol).read_text(encoding="utf-8"))["params"]
                kaynak = yol
            uyumsuz = [k for k in PARAM if not esit(p[k], bey[k] if not isinstance(p[k], (int, float)) or isinstance(p[k], bool)
                                                    else float(bey[k]))]
            etiket = json.loads((O.WS / "runs" / m["_run"] / "config.json").read_text(encoding="utf-8")).get("etiket", "")
            if not uyumsuz:
                durum = "UYUMLU"
            elif set(uyumsuz) <= {"genislik_carpani", "batch_size"} and "geri çekilme" in etiket:
                durum = f"BEKLENEN FARK {uyumsuz} (ön-kayıtlı bellek geri çekilmesi; config.etiket: {etiket.split('geri çekilme')[1].strip()})"
                notlar.append(f"bellek geri çekilmesi: {uyumsuz} (config.etiket)")
            else:
                durum = "UYUMSUZ " + str(uyumsuz)
            denetim.append(f"{ad}{'@g' + g if g else ''}: koşum hyp_etkin ↔ {kaynak}: {durum}")
        kol[ad] = {"p": paramlar, "epoch": epochlar, "adim": adimlar, "not": sorted(set(notlar)),
                   "kaynak": f"runs/*_{desen.format(g='*') if '{g}' in desen else desen}_s{seed}/meta.json:hyp_etkin"}
    for d in denetim:
        print("[G6 denetim]", d)
    rows = []
    adlar = [s[0] for s in SUTUNLAR]

    def satir(parametre, deger, tur="parametre", aciklama=""):
        r = {"parametre": parametre, "tur": tur, **{a: deger(a) for a in adlar}}
        b2, rr = r.get("B2_c100"), r.get("R_c100")
        if isinstance(b2, (int, float)) and isinstance(rr, (int, float)) and not isinstance(b2, bool) and rr:
            r["oran_B2_c100_over_R_c100"] = b2 / rr
        r["aciklama"] = aciklama
        r["kaynak"] = "runs/*_s1000|s2000/meta.json:hyp_etkin (koşan); beyan: b2/*/dondurulmus.json, r_hyp/R_*_params.json, b2/c100_T94/denemeler.csv#0"
        rows.append(r)

    for k in PARAM:
        satir(k, lambda a, k=k: kol[a]["p"][k])
    kss = lambda a: 1024 * (1 + 1 / (1 - kol[a]["p"]["momentum"]))  # noqa: E731
    satir("lr_sgd_govde", lambda a: kol[a]["p"]["lr"] / kss(a), "türetilmiş", "lr/(1024·(1+1/(1−m))) — airbench94.py:358-359")
    satir("lr_sgd_head", lambda a: kol[a]["p"]["lr"] / kss(a) * kol[a]["p"]["head_lr_mult"], "türetilmiş", "lr_sgd_govde·head_lr_mult")
    satir("head_lr_mutlak", lambda a: kol[a]["p"]["lr"] * kol[a]["p"]["head_lr_mult"], "türetilmiş", "lr·head_lr_mult (lr birimi)")
    for g, et in (("05", "½T_94"), ("1", "T_94"), ("2", "2T_94"), ("hedef", "T_94^hedef")):
        satir(f"train_epochs@{et}", lambda a, g=g: kol[a]["epoch"].get(g), "epoch (Φ_T)")
        satir(f"adim@{et}", lambda a, g=g: kol[a]["adim"].get(g), "adım (metrics.json)")
    satir("not", lambda a: "; ".join(kol[a]["not"]), "not")
    satir("kaynak_kosum", lambda a: kol[a]["kaynak"], "kaynak")
    # B2 arama özeti (dondurulmus.json)
    for cal, et in (("c100_T94x05", "½T_94"), ("c100_T94", "T_94"), ("c100_T94x2", "2T_94"), ("tiny_T94", "T_94^tiny")):
        d = json.loads((O.WS / f"sonuclar/b2/{cal}/dondurulmus.json").read_text(encoding="utf-8"))
        hedef_sutun = "B2_hedef_tiny" if cal.startswith("tiny") else "B2_c100"
        r = {"parametre": f"b2_arama@{et}", "tur": "B2 arama özeti", **{a: None for a in adlar}}
        b = d.get("butce", {})
        r[hedef_sutun] = (f"konfig {d.get('konfig_ozet')}; val 7-seed ort {d.get('yedi_ort')}; deneme {b.get('deneme_tamam')}/{b.get('deneme_hedef')}; "
                          f"değerlendirme arama {b.get('degerlendirme_arama')} + doğrulama {b.get('degerlendirme_dogrulama')} = "
                          f"{b.get('n_b2_gerceklesen')} (verilen {b.get('n_b2_verilen')}); azaltılmış {b.get('azaltilmis')}")
        r["aciklama"] = "val (test değil); butce alanları dondurulmus.json:butce"
        r["kaynak"] = f"sonuclar/b2/{cal}/dondurulmus.json"
        rows.append(r)
    sut = ["parametre", "tur"] + adlar + ["oran_B2_c100_over_R_c100", "aciklama", "kaynak"]
    yol = O.yaz_csv("b2_vs_r_konfig.csv", rows, sut)
    bozuk = [d for d in denetim if "UYUMSUZ" in d]
    O.meta_kaydet("G6", __file__, [yol], {"b2": "sonuclar/b2/*/dondurulmus.json", "r_hyp": "sonuclar/r_hyp/R_*_params.json"},
                  {"etiket": "konfigürasyon tablosu (betimsel; val araması çıktısı + K5 koşum meta'sı)", "denetim": denetim,
                   "uyumsuz": len(bozuk)})
    return 1 if bozuk else 0


if __name__ == "__main__":
    sys.exit(main())

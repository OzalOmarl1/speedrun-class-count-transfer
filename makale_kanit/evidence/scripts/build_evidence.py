# -*- coding: utf-8 -*-
"""
build_evidence.py — speedrun-transfer kanıt defteri (evidence/evidence.json) üreticisi.

Deney WS SALT-OKUNUR (hiçbir dosya yazılmaz; istatistik.py içe aktarılırken bytecode yazımı kapalı).
Her kayıt: id, metrik, yontem, veri_seti, butce, deger (makale birimi: % ya da pp), birim, ham_deger (kaynaktaki ham değer),
donusum, n, ga_alt/ga_ust (makale biriminde), p_t, p_holm, ..., kaynak ("yazilim"|"literatur"), kaynak_dosya (WS köküne göre),
kaynak_konum (satır/anahtar/sütun), bolum (val|test|—), etiket (birincil | ikincil-kesif | on-kayitli-ikincil | post-hoc-betimsel |
K4-val-kart | K3-val-betimsel | replikasyon | literatur | protokol | deney-kaydi), durum ("gecerli"), uyari (varsa).

Kullanım:  <venv python> evidence/scripts/build_evidence.py  [--cache <cache_dir>]
"""
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True  # deney WS'ye __pycache__ yazma

WS = Path(r"E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f")
MWS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import numpy as np  # noqa: E402
import istatistik as ist  # noqa: E402  (salt-oku; ön-kayıtlı t + bootstrap GA aynı fonksiyonlarla)

KAYIT = []
IDS = set()


def rec(id_, metrik, yontem, veri, butce, deger, birim, dosya, konum, bolum, etiket, **ek):
    if id_ in IDS:
        raise SystemExit(f"yinelenen id {id_}")
    IDS.add(id_)
    r = {"id": id_, "metrik": metrik, "yontem": yontem, "veri_seti": veri, "butce": butce, "deger": deger, "birim": birim}
    r.update({("not" if k == "not_" else k): v for k, v in ek.items() if v is not None})
    r.update({"kaynak": ek.get("kaynak", "yazilim"), "kaynak_dosya": dosya, "kaynak_konum": konum, "bolum": bolum,
              "etiket": etiket, "durum": "gecerli"})
    KAYIT.append(r)
    return r


def oku_csv(rel):
    with open(WS / rel, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def oku_json(rel):
    with open(WS / rel, encoding="utf-8") as f:
        return json.load(f)


def fl(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def pp(x):
    v = fl(x)
    return None if v is None else v * 100.0


VERI_AD = {"cifar100": "CIFAR-100", "tinyimagenet32": "Tiny-ImageNet32", "imagenet32_100": "ImageNet32-100"}
G_AD = {"½T_94": "G05", "T_94": "G1", "2T_94": "G2", "T_95": "T95", "T_96": "T96", "T_94^tiny": "Th", "T_94^in32": "Th"}

# ───────────────────────── 0. protokol / mühür ─────────────────────────
muhur = oku_json("sonuclar/muhur/MUHUR.json")
for k, birim, ad in [("T_94", "s", "T_94 (B0_ab94 CIFAR-100 val medyan eğitim süresi)"), ("T_95", "s", "T_95 (betimsel)"),
                     ("T_96", "s", "T_96 (betimsel)"), ("n", "seed", "K5 seed sayısı n"), ("n_uc", "seed", "H_P5 kolları seed sayısı n_uç")]:
    rec(f"PROT-{k}", ad, "protokol", "CIFAR-100", "—", muhur[k], birim, "sonuclar/muhur/MUHUR.json", f"anahtar {k}", "—", "protokol")
uzun = oku_csv("sonuclar/k6/k5_uzun.csv")
for veri, g in [("tinyimagenet32", "T_94^tiny"), ("imagenet32_100", "T_94^in32")]:
    t = sorted({r["T_sn"] for r in uzun if r["veri"] == veri})
    assert len(t) == 1
    rec(f"PROT-T94-{VERI_AD[veri]}", f"T_94^hedef ({VERI_AD[veri]}; B0 2000–2004 medyanı)", "protokol", VERI_AD[veri], g,
        float(t[0]), "s", "sonuclar/k6/k5_uzun.csv", f"sütun T_sn (veri={veri})", "test", "protokol")
for i, g in enumerate([26.21, 52.42, 104.84]):
    rec(f"PROT-G{i}", "bütçe ızgarası G noktası", "protokol", "CIFAR-100", ["½T_94", "T_94", "2T_94"][i], g, "s",
        "sonuclar/muhur/MUHUR.json", f"b2_plan[{[1, 0, 2][i]}].G", "—", "protokol")
aile = oku_json("sonuclar/k5/aile.json")
rec("PROT-delta", "pratik marj δ", "protokol", "—", "—", aile["delta"] * 100, "pp", "sonuclar/k5/aile.json", "anahtar delta", "—",
    "protokol", ham_deger=aile["delta"], donusum="×100")
hp5 = [s for s in aile["satirlar"] if s["id"] == "H_P5"][0]
rec("PROT-delta_rel", "H_P5 göreli marj δ_rel = 0.003/0.3052", "protokol", "CIFAR-100", "—", hp5["delta"] * 100, "% puan",
    "sonuclar/k5/aile.json", "satirlar[H_P5].delta", "—", "protokol", ham_deger=hp5["delta"], donusum="×100")
rec("PROT-bootstrap_B", "bootstrap yeniden örnekleme sayısı", "protokol", "—", "—", aile["bootstrap"]["B"], "",
    "sonuclar/k5/aile.json", "bootstrap.B", "—", "protokol")
rec("PROT-bootstrap_seed", "bootstrap seed", "protokol", "—", "—", aile["bootstrap"]["seed"], "", "sonuclar/k5/aile.json",
    "bootstrap.seed", "—", "protokol")
rec("PROT-holm_m", "Holm aile büyüklüğü", "protokol", "—", "—", len(aile["holm_aile"]), "test", "sonuclar/k5/aile.json",
    "holm_aile", "—", "protokol")
ndev = oku_json("sonuclar/muhur/n_dev.json")
rec("PROT-N_dev", "geliştirme koşum sayısı N_dev (B2 eşit bütçe)", "protokol", "CIFAR-100", "—", ndev["n_dev"], "koşum",
    "sonuclar/muhur/n_dev.json", "n_dev", "val", "protokol")
rec("PROT-N_dev_gpusa", "geliştirme GPU-sa (B2 eşit bütçe)", "protokol", "CIFAR-100", "—", ndev["gpu_sa"], "GPU-sa",
    "sonuclar/muhur/n_dev.json", "gpu_sa", "val", "protokol")
for i, p in enumerate(muhur["b2_plan"]):
    g = {52.42: "T_94", 26.21: "½T_94", 104.84: "2T_94"}[p["G"]]
    rec(f"PROT-B2pay-{G_AD[g]}", f"B2 bütçe payı N_B2 ({g})", "B2", "CIFAR-100", g, p["n_b2"], "değerlendirme",
        "sonuclar/muhur/MUHUR.json", f"b2_plan[{i}].n_b2", "val", "protokol", deneme_hedef=p["deneme"],
        gpu_sa_hedef=p["gpu_sa_hedef"])

# ───────────────────────── 1. kol başına test doğrulukları ─────────────────────────
lb = oku_csv("sonuclar/leaderboard.csv")
lb_satir = {r["varyant"]: i + 2 for i, r in enumerate(lb)}
ikincil = oku_json("sonuclar/k5/ikincil.json")
kollar = {k["varyant"]: (i, k) for i, k in enumerate(ikincil["kollar"])}
flop = oku_csv("sonuclar/k6/flop_ozet.csv")
KOL_ID = {}
for j, f in enumerate(flop):
    v = f["varyant"]
    i, k = kollar[v]
    kol, veri, g = f["kol"], f["veri"], f["G_etiket"]
    kid = f"{kol}-{VERI_AD[veri]}-{G_AD[g]}"
    KOL_ID[v] = kid
    ortak = dict(n=k["n"], derle=f["derle"] == "True", varyant=v)
    rec(f"ACC-{kid}", "test_acc ortalaması (TTA dahil)", kol, VERI_AD[veri], g, k["ort"] * 100, "%",
        "sonuclar/k5/ikincil.json", f"kollar[{i}].ort (varyant {v}); = sonuclar/leaderboard.csv satır {lb_satir[v]} test_acc_ort",
        "test", "post-hoc-betimsel" if kol in ("B0_ab95", "B0_ab96") else "birincil-kol",
        ham_deger=k["ort"], donusum="×100", std=k["std"] * 100, **ortak)
    rec(f"ACCNOTTA-{kid}", "test_acc_notta ortalaması (TTA'sız)", kol, VERI_AD[veri], g, k["ort_notta"] * 100, "%",
        "sonuclar/k5/ikincil.json", f"kollar[{i}].ort_notta", "test", "ikincil-kesif", ham_deger=k["ort_notta"], donusum="×100", **ortak)
    rec(f"SURE-{kid}", "eğitim süresi medyanı (CUDA-event)", kol, VERI_AD[veri], g, k["egitim_sure_medyan"], "s",
        "sonuclar/k5/ikincil.json", f"kollar[{i}].egitim_sure_medyan", "test", "protokol",
        oran_T=k["egitim_sure_medyan"] / float(f["T_sn"]), **ortak)
    rec(f"ECE-{kid}", "test ECE ortalaması (15 kutu)", kol, VERI_AD[veri], g, k["ece_ort"] * 100, "%",
        "sonuclar/k5/ikincil.json", f"kollar[{i}].ece_ort", "test", "on-kayitli-ikincil", ham_deger=k["ece_ort"], donusum="×100", **ortak)
    # FLOP eş-paneli (G4)
    rec(f"FLOP-{kid}", "eğitim+TTA FLOP tahmini (matmul/conv)", kol, VERI_AD[veri], g, float(f["flop_tahmini_PFLOP"]), "PFLOP",
        "sonuclar/k6/flop_ozet.csv", f"satır {j + 2}, sütun flop_tahmini_PFLOP", "test", "on-kayitli-ikincil",
        flop_orani_R=fl(f["flop_orani_R"]), epoch=fl(f["epoch_ort"]), adim=fl(f["adim_ort"]), param_sayisi=int(f["param_sayisi"]), **ortak)

# ───────────────────────── 2. birincil aile H_P1–H_P9 ─────────────────────────
AILE_YON = {"H_P1": ("R − B2", "CIFAR-100", "T_94"), "H_P2": ("R − B0", "CIFAR-100", "T_94"), "H_P3": ("R − B1", "CIFAR-100", "T_94"),
            "H_P4": ("A(R, B2) log-T yamuk", "CIFAR-100", "G={½,1,2}T_94"),
            "H_P5": ("Λ_rel(½T) − Λ_rel(2T)", "CIFAR-100", "½T_94 vs 2T_94"),
            "H_P6": ("R − B0", "Tiny-ImageNet32", "T_94^tiny"), "H_P7": ("R − B0", "ImageNet32-100", "T_94^in32"),
            "H_P8": ("R − B2-aktarım", "Tiny-ImageNet32", "T_94^tiny"), "H_P9": ("R − B2-aktarım", "ImageNet32-100", "T_94^in32")}
for i, s in enumerate(aile["satirlar"]):
    yon, veri, g = AILE_YON[s["id"]]
    birim = "% puan" if s["olcek"] == "goreli" else "pp"
    rec(f"AILE-{s['id']}", "eşli ortalama fark (birincil, Holm-9)", yon, veri, g, s["ortalama_fark"] * 100, birim,
        "sonuclar/k5/aile.json", f"satirlar[{i}] (id {s['id']}); = sonuclar/k5/aile.csv satır {i + 2}", "test", "birincil",
        ham_deger=s["ortalama_fark"], donusum="×100", n=s["n"], ga_alt=s["ga_alt"] * 100, ga_ust=s["ga_ust"] * 100,
        std_fark=s["std_fark"] * 100, t=s["t"], df=s["df"], p_t=s["p_t"], p_holm=s["p_holm"], p_wilcoxon=s["p_wilcoxon"],
        d_z=s["d_z"], g_z=s["g_z"], delta=s["delta"] * 100, olcek=s["olcek"], karar=s["karar"], aciklama=s["aciklama"],
        seedler=f"{min(s['seedler'])}–{max(s['seedler'])}")
rec("AILE-dogrulanan_sayisi", "birincil ailede DOGRULANDI sayısı", "aile", "—", "—",
    sum(1 for s in aile["satirlar"] if s["karar"] == "DOGRULANDI"), "test", "sonuclar/k5/aile.json", "satirlar[*].karar", "test",
    "birincil", toplam=len(aile["satirlar"]))

# ───────────────────────── 3. ikincil / keşif + ablasyon ─────────────────────────
KESIF_AD = {"H_P5_pp": ("Λ(½T) − Λ(2T), Λ = acc_B2 − acc_B0", "CIFAR-100", "½T_94 vs 2T_94"),
            "R−B2@½T_94": ("R − B2", "CIFAR-100", "½T_94"), "R−B0@½T_94": ("R − B0", "CIFAR-100", "½T_94"),
            "R−B2@2T_94": ("R − B2", "CIFAR-100", "2T_94"), "R−B0@2T_94": ("R − B0", "CIFAR-100", "2T_94"),
            "R−B2hedef@Tiny": ("R − B2-hedef", "Tiny-ImageNet32", "T_94^tiny"),
            "B2hedef−B2akt@Tiny": ("B2-hedef − B2-aktarım", "Tiny-ImageNet32", "T_94^tiny"),
            "ablasyon_eksi_batch": ("R − R∖batch", "CIFAR-100", "T_94"), "ablasyon_eksi_headlr": ("R − R∖head-lr", "CIFAR-100", "T_94"),
            "ablasyon_eksi_lr": ("R − R∖lr", "CIFAR-100", "T_94")}
KESIF_ID = {"H_P5_pp": "KESIF-H_P5_pp", "R−B2@½T_94": "KESIF-R-B2-G05", "R−B0@½T_94": "KESIF-R-B0-G05", "R−B2@2T_94": "KESIF-R-B2-G2",
            "R−B0@2T_94": "KESIF-R-B0-G2", "R−B2hedef@Tiny": "KESIF-R-B2hedef-Tiny", "B2hedef−B2akt@Tiny": "KESIF-B2hedef-B2akt-Tiny",
            "ablasyon_eksi_batch": "ABL-batch", "ablasyon_eksi_headlr": "ABL-headlr", "ablasyon_eksi_lr": "ABL-lr"}
abl_satir = {r["geri_alinan_bilesen"]: i + 2 for i, r in enumerate(oku_csv("sonuclar/ablasyon.csv"))}
for i, s in enumerate(ikincil["kesif"]):
    yon, veri, g = KESIF_AD[s["id"]]
    kid = KESIF_ID[s["id"]]
    abl = kid.startswith("ABL")
    uyari = None
    if s["id"] == "ablasyon_eksi_lr":
        uyari = ("BEKLENTİ İHLALİ ALARMI (beklenti-ihlali.md: 'bileşen ablasyonu sonucu değiştirmiyor'): R∖lr farkı sıfırla uyumlu. "
                 "Mekanizma bağlantısı DENETLENDİ: runs/20261026-000714_R_FINAL_cifar100_g1_eksi_lr_s1000/meta.json hyp_etkin lr = 11.5 "
                 "(R: 23.0), batch 512, head_lr_mult 10 — sürücü gerçekten değişti; seed değerleri R'den farklı (bit-aynı değil). "
                 "Okuma: global-lr sürücüsü T_94'te (R tabanında) etkisiz — bulgu; H08 val kartı (+0.54 pp, B0 tabanında) ile etkileşim farkı.")
    rec(kid, "eşli ortalama fark (ikincil/keşif, Holm dışı)", yon, veri, g, s["ortalama_fark"] * 100, "pp",
        "sonuclar/k5/ikincil.json", f"kesif[{i}] (id {s['id']}); = sonuclar/leaderboard_karsilastirma.csv"
        + (f"; = sonuclar/ablasyon.csv satır {abl_satir[s['id'].split('_')[-1]]}" if abl else ""), "test",
        "ikincil-kesif (ablasyon)" if abl else "ikincil-kesif", ham_deger=s["ortalama_fark"], donusum="×100", n=s["n"],
        ga_alt=s["ga_alt"] * 100, ga_ust=s["ga_ust"] * 100, std_fark=s["std_fark"] * 100, t=s["t"], df=s["df"], p_t=s["p_t"],
        p_wilcoxon=s["p_wilcoxon"], d_z=s["d_z"], karar=s["karar"], aciklama=s["aciklama"], uyari=uyari,
        seedler=f"{min(s['seedler'])}–{max(s['seedler'])}" if s.get("seedler") else None)

# ───────────────────────── 4. post-hoc eşdeğerlik okuması (yalnız GA'dan; yeni test YOK) ─────────────────────────
DELTA_PP = aile["delta"] * 100
for kaynak_id, etik in [("AILE-H_P1", "H_P1"), ("AILE-H_P9", "H_P9"), ("KESIF-R-B2-G2", "R−B2@2T_94 (ek)")]:
    k = next(r for r in KAYIT if r["id"] == kaynak_id)
    icinde = (k["ga_alt"] > -DELTA_PP) and (k["ga_ust"] < DELTA_PP)
    rec(f"ESD-{kaynak_id.split('-', 1)[1]}", "eşdeğerlik okuması: max(|GA_alt|, |GA_üst|) (GA ⊂ (−δ, +δ) ise < δ)", k["yontem"],
        k["veri_seti"], k["butce"], max(abs(k["ga_alt"]), abs(k["ga_ust"])), "pp", k["kaynak_dosya"], k["kaynak_konum"], "test",
        "post-hoc-betimsel", n=k["n"], ga_alt=k["ga_alt"], ga_ust=k["ga_ust"], delta=DELTA_PP, ga_delta_icinde=icinde,
        turetim=f"{kaynak_id} GA'sından; yeni test yok; yalnız betimsel ('pratik eşdeğer' okuması; TOST değil)",
        kaynak_idler=[kaynak_id])

# ───────────────────────── 5. post-hoc betimsel eşli karşılaştırmalar (tablo renk dayanağı + Λ) ─────────────────────────
def seed_deger(varyant, alan="test_acc"):
    return {int(r["seed"]): float(r[alan]) for r in uzun if r["varyant"] == varyant}


def eslesik(a_v, b_v, pid, yon, veri, g, seed_sinir=None, etiket="post-hoc-betimsel", not_=None):
    a, b = seed_deger(a_v), seed_deger(b_v)
    if seed_sinir:
        a = {s: v for s, v in a.items() if seed_sinir[0] <= s <= seed_sinir[1]}
        b = {s: v for s, v in b.items() if seed_sinir[0] <= s <= seed_sinir[1]}
    seedler, d, esm = ist.eslestir(a, b)
    t = ist.eslestirilmis_t(d)
    ga = ist.bootstrap_ga(d)
    rec(pid, "eşli ortalama fark (post-hoc betimsel; Holm dışı, karar yok)", yon, veri, g, t["ortalama"] * 100, "pp",
        "sonuclar/k6/k5_uzun.csv", f"varyant {a_v} − {b_v}, sütun test_acc, seed {seedler[0]}–{seedler[-1]}", "test", etiket,
        n=t["n"], ga_alt=ga["alt"] * 100, ga_ust=ga["ust"] * 100, p_t=t["p"], std_fark=t["std"] * 100,
        turetim="istatistik.eslestir + eslestirilmis_t + bootstrap_ga (B=10000, seed 20261013) — ön-kayıtlı araçlar", not_=not_)


# kendi istatistik yolumuzun doğrulaması: H_P1'i yeniden üret, aile.json ile karşılaştır
_a, _b = seed_deger("R_FINAL_cifar100_g1"), seed_deger("B2_FINAL_cifar100_g1")
_s, _d, _ = ist.eslestir(_a, _b)
_ga = ist.bootstrap_ga(_d)
_h1 = [s for s in aile["satirlar"] if s["id"] == "H_P1"][0]
assert abs(_d.mean() - _h1["ortalama_fark"]) < 1e-9 and abs(_ga["alt"] - _h1["ga_alt"]) < 1e-9, "H_P1 yeniden üretilemedi"

for a_v, b_v, pid, yon, veri, g in [
    ("B2_FINAL_cifar100_g05", "B0_FINAL_cifar100_g05", "PH-B2-B0-G05", "B2 − B0", "CIFAR-100", "½T_94"),
    ("B2_FINAL_cifar100_g1", "B0_FINAL_cifar100_g1", "PH-B2-B0-G1", "B2 − B0", "CIFAR-100", "T_94"),
    ("B2_FINAL_cifar100_g2", "B0_FINAL_cifar100_g2", "PH-B2-B0-G2", "B2 − B0", "CIFAR-100", "2T_94"),
    ("B1_FINAL_cifar100_g1", "B0_FINAL_cifar100_g1", "PH-B1-B0-G1", "B1 − B0", "CIFAR-100", "T_94"),
    ("B2_akt_FINAL_tiny_T94h", "B0_FINAL_tiny_T94h", "PH-B2akt-B0-Tiny", "B2-aktarım − B0", "Tiny-ImageNet32", "T_94^tiny"),
    ("B2_akt_tinyimagenet32_T107.063_5d90b5153ea6", "B0_FINAL_tiny_T94h", "PH-B2hedef-B0-Tiny", "B2-hedef − B0", "Tiny-ImageNet32", "T_94^tiny"),
    ("B2_akt_FINAL_in32_T94h", "B0_FINAL_in32_T94h", "PH-B2akt-B0-IN32", "B2-aktarım − B0", "ImageNet32-100", "T_94^in32"),
]:
    eslesik(a_v, b_v, pid, yon, veri, g, not_="Tablo 1 renk kodunun dayanağı (B0 referans); makalede bulgu olarak değil, tablo okuma anahtarı olarak")

# Λ_rel ve Λ (pp) bütçe başına — H_P5 betimsel bileşenleri
girdi = oku_json("sonuclar/k5/aile_girdi.json")
h5 = [h for h in girdi["hipotezler"] if h["id"] == "H_P5"][0]
for anahtar, g, gid in [("a", "½T_94", "G05"), ("b", "2T_94", "G2")]:
    v = np.array(list(h5[anahtar].values()), dtype=float)
    t = ist.eslestirilmis_t(v)
    rec(f"PH-LAMBDArel-{gid}", "Λ_rel = (err_B0 − err_B2)/err_B0, seed ortalaması (H_P5 bileşeni)", "B2 vs B0", "CIFAR-100", g,
        t["ortalama"] * 100, "%", "sonuclar/k5/aile_girdi.json", f"hipotezler[H_P5].{anahtar} (r_s, {len(v)} seed)", "test",
        "post-hoc-betimsel", n=t["n"], std=t["std"] * 100,
        turetim="seed başına r_s'nin aritmetik ortalaması (kol ortalamalarından değil)")
b0, b2 = seed_deger("B0_FINAL_cifar100_g1"), seed_deger("B2_FINAL_cifar100_g1")
ortak = sorted(set(b0) & set(b2))
r_t = np.array([((1 - b0[s]) - (1 - b2[s])) / (1 - b0[s]) for s in ortak])
rec("PH-LAMBDArel-G1", "Λ_rel @T_94, seed ortalaması (H_P5 testinin parçası DEĞİL)", "B2 vs B0", "CIFAR-100", "T_94", r_t.mean() * 100,
    "%", "sonuclar/k6/k5_uzun.csv", f"B0_FINAL_cifar100_g1 / B2_FINAL_cifar100_g1 test_acc, seed {ortak[0]}–{ortak[-1]}", "test",
    "post-hoc-betimsel", n=len(ortak), std=float(r_t.std(ddof=1)) * 100, turetim="r_s = (err_B0 − err_B2)/err_B0, seed ortalaması")

# ───────────────────────── 6. hata kırılımı (G1) ─────────────────────────
kf = oku_csv("sonuclar/k6/test_kirilim_kol_fark.csv")
MET_YON = {"acc": "yuksek", "coarse_acc": "yuksek", "super_ici_hata": "dusuk", "super_arasi_hata": "dusuk", "test_nll": "dusuk",
           "test_ece": "dusuk"}
for j, r in enumerate(kf):
    olc = 1.0 if r["birim"] == "nat" else 100.0
    birim = "nat" if r["birim"] == "nat" else "pp"
    kid = f"KIR-{VERI_AD[r['veri']]}-{G_AD[r['G_etiket']]}-{r['karsilastirma'].replace('−', '-')}-{r['metrik']}"
    etik = "on-kayitli-ikincil" if r["metrik"] in ("coarse_acc", "super_ici_hata", "super_arasi_hata", "test_ece", "test_nll") \
        else "post-hoc-betimsel"
    rec(kid, f"eşli fark: {r['metrik']}", r["karsilastirma"], VERI_AD[r["veri"]], r["G_etiket"], float(r["ort_fark"]) * olc, birim,
        "sonuclar/k6/test_kirilim_kol_fark.csv", f"satır {j + 2}", "test", etik, ham_deger=float(r["ort_fark"]),
        donusum=f"×{olc:g}", n=int(r["n"]), ga_alt=float(r["ga_alt"]) * olc, ga_ust=float(r["ga_ust"]) * olc,
        p_t=fl(r["p_t_betimsel"]), seed_pozitif=int(r["seed_pozitif"]), seed_negatif=int(r["seed_negatif"]), yon=MET_YON[r["metrik"]])
kk = oku_csv("sonuclar/k6/test_kirilim_kol.csv")
for j, r in enumerate(kk):
    for alan, birim, olc in [("coarse_acc_ort", "%", 100), ("super_ici_hata_ort", "%", 100), ("super_arasi_hata_ort", "%", 100),
                             ("test_nll_ort", "nat", 1), ("test_ece_ort", "%", 100), ("super_ici_pay_ort", "%", 100)]:
        v = fl(r[alan])
        if v is None:
            continue
        rec(f"KIRKOL-{VERI_AD[r['veri']]}-{G_AD[r['G_etiket']]}-{r['kol']}-{alan}", alan, r["kol"], VERI_AD[r["veri"]], r["G_etiket"],
            v * olc, birim, "sonuclar/k6/test_kirilim_kol.csv", f"satır {j + 2}, sütun {alan}", "test", "on-kayitli-ikincil",
            n=int(r["n"]), ham_deger=v, donusum=f"×{olc:g}")
so = oku_csv("sonuclar/k6/test_kirilim_sinif_ozet.csv")
for j, r in enumerate(so):
    base = f"SINIF-{VERI_AD[r['veri']]}-{G_AD[r['G_etiket']]}-{r['karsilastirma'].replace('−', '-')}"
    for alan in ["n_a_buyuk", "n_a_kucuk", "n_sinif_ga_pozitif", "n_sinif_ga_negatif"]:
        rec(f"{base}-{alan}", f"sınıf sayımı: {alan}", r["karsilastirma"], VERI_AD[r["veri"]], r["G_etiket"], int(r[alan]), "sınıf",
            "sonuclar/k6/test_kirilim_sinif_ozet.csv", f"satır {j + 2}, sütun {alan}", "test", "post-hoc-betimsel",
            n_sinif=int(r["n_sinif"]), not_="sınıf başına GA düzeltmesiz; yalnız dağılım betimi")
sf = oku_csv("sonuclar/k6/test_kirilim_superclass_fark.csv")
for g in ["½T_94", "T_94", "2T_94"]:
    for kar in ["R−B2", "R−B0"]:
        satirlar = [r for r in sf if r["G_etiket"] == g and r["karsilastirma"] == kar and r["metrik"] == "fine_acc"]
        if not satirlar:
            continue
        assert len(satirlar) == 20
        for alan, deg in [("n_pozitif", sum(1 for r in satirlar if float(r["ort_fark_pp"]) > 0)),
                          ("n_ga_pozitif", sum(1 for r in satirlar if float(r["ga_alt_pp"]) > 0)),
                          ("n_ga_negatif", sum(1 for r in satirlar if float(r["ga_ust_pp"]) < 0))]:
            rec(f"SUPER-{G_AD[g]}-{kar.replace('−', '-')}-{alan}", f"süper-sınıf sayımı (fine_acc): {alan}", kar, "CIFAR-100", g, deg,
                "süper-sınıf", "sonuclar/k6/test_kirilim_superclass_fark.csv",
                f"G_etiket={g}, karsilastirma={kar}, metrik=fine_acc (20 satır) — sayım", "test", "on-kayitli-ikincil",
                n_superclass=20, not_="süper-sınıf başına GA düzeltmesiz; betimsel sayım")

# ───────────────────────── 7. yakın-kopya duyarlılığı (G2) ─────────────────────────
yk = oku_csv("sonuclar/k6/yakin_kopya.csv")
for j, r in enumerate(yk):
    rec(f"YK-{r['alt_kume']}-{r['hipotez']}", "eşli fark, yakın-kopyalar çıkarılmış test alt kümesi", r["aciklama"], "CIFAR-100",
        "T_94" if r["hipotez"] != "H_P4" else "G={½,1,2}T_94", float(r["alt_kume_fark_pp"]), "pp", "sonuclar/k6/yakin_kopya.csv",
        f"satır {j + 2}, sütun alt_kume_fark_pp", "test", "on-kayitli-ikincil" if r["birincil_tanim"] == "True" else "post-hoc-betimsel",
        n=int(r["n_seed"]), ga_alt=float(r["alt_kume_ga_alt_pp"]), ga_ust=float(r["alt_kume_ga_ust_pp"]),
        p_t=fl(r["alt_kume_p_t_betimsel"]), tam_kume_fark=float(r["tam_kume_fark_pp"]), degisim=float(r["degisim_pp"]),
        n_cikarilan=int(r["n_cikarilan"]), n_kalan=int(r["n_kalan"]), tanim=r["tanim"])
yko = oku_csv("sonuclar/k6/yakin_kopya_kol.csv")
for j, r in enumerate(yko):
    if r["alt_kume"] != "birlesik_onkayit":
        continue
    for alan in ["acc_kalan_ort", "acc_cikarilan_ort"]:
        rec(f"YKKOL-{r['kol']}-{G_AD[r['G_etiket']]}-{alan}", alan, r["kol"], "CIFAR-100", r["G_etiket"], float(r[alan]) * 100, "%",
            "sonuclar/k6/yakin_kopya_kol.csv", f"satır {j + 2}, sütun {alan}", "test", "on-kayitli-ikincil", n=int(r["n_seed"]),
            ham_deger=float(r[alan]), donusum="×100", n_cikarilan=int(r["n_cikarilan"]))

# ───────────────────────── 8. K4 kart kararları (val; G5) ─────────────────────────
kart = oku_csv("sonuclar/k6/kart_kararlari.csv")
for j, r in enumerate(kart):
    if fl(r["d_ort"]) is None:
        rec(f"KART-{r['kart']}-durum", "kart durumu (sayısal sonuç yok)", r["bilesen"], "CIFAR-100", "T_94", r["kart_karari"], "",
            "sonuclar/k6/kart_kararlari.csv", f"satır {j + 2}; karar satırı {r['karar_satiri']}", "val", "K4-val-kart")
        continue
    olcek = r["olcek"]
    birim = "r (göreli)" if olcek == "goreli_r" else "pp"
    seviye = r["seviye"].replace(" ", "")
    kid = f"KART-{r['kart']}-{r['rol'].split(' ')[0]}-{seviye}-{r['karsilastirma'].replace(' ', '').replace('−', '-') if r['kart'] == 'H11' else olcek}"
    k_i = 2
    while kid in IDS:
        kid = f"{kid}#{k_i}"
        k_i += 1
    rec(kid, f"val Δ ({olcek})", r["bilesen"], "CIFAR-100", "T_94" if r["kart"] != "H11" else r["seviye"], float(r["d_ort"]), birim,
        "sonuclar/k6/kart_kararlari.csv", f"satır {j + 2} (köken {r['kaynak']})", "val",
        "K4-val-kart (karar ölçüsü)" if r["karar_olcusu"] == "True" else "K4-val-kart (tarama/betimsel)",
        kart=r["kart"], tur=r["tur"], rol=r["rol"], seviye=r["seviye"], karsilastirma=r["karsilastirma"], olcek=olcek,
        n=int(r["n"]), seedler=r["seedler"], std_fark=fl(r["d_std"]), ga_alt=fl(r["ga_alt"]), ga_ust=fl(r["ga_ust"]),
        ga_yontemi=r["ga_yontemi"], p_t=fl(r["p_iki"]), p_holm_tur=fl(r["p_holm_tur"]), p_holm_K4=fl(r["p_holm_K4"]),
        goreli_d=fl(r["goreli_d"]), err_B0_ref=fl(r["err_B0_ref"]), karar_olcusu=r["karar_olcusu"] == "True",
        kart_karari=r["kart_karari"], karar_satiri=r["karar_satiri"], turetilmis=r["turetilmis"] == "True")

# ───────────────────────── 9. replikasyon + K3 val bağlamı + literatür ─────────────────────────
rec("REP-rep94-ort", "airbench94 replikasyonu test_acc ortalaması", "airbench94 (rep94)", "CIFAR-10", "9.9 epoch", 93.99, "%",
    "sonuclar/replikasyon_rep94.md", "tablo satırı 'Bizim baseline (rep94_c10)': 0.9399 ± 0.00139, n=27", "test", "replikasyon",
    ham_deger=0.9399, donusum="×100", std=0.139, n=27, karar="YEŞİL", tolerans=0.26, kabul_alt=93.75, kabul_ust=94.27)
rec("REP-rep94muon-ort", "airbench94_muon replikasyonu test_acc ortalaması", "airbench94_muon (rep94muon)", "CIFAR-10", "≈8 epoch",
    94.01, "%", "sonuclar/replikasyon_rep94muon.md", "tablo satırı 'Bizim baseline (rep94muon_c10)': 0.9401 ± 0.00118, n=12", "test",
    "replikasyon", ham_deger=0.9401, donusum="×100", std=0.118, n=12, karar="YEŞİL", tolerans=0.26, derle=True,
    kabul_alt=93.75, kabul_ust=94.27)
ko = oku_csv("sonuclar/hata-analizi/kol_ozet.csv")
for j, r in enumerate(ko):
    veri = "CIFAR-10" if r["veri"].startswith("cifar10_") else "CIFAR-100"
    bol = "test" if veri == "CIFAR-10" else "val"
    rec(f"K3-{veri}-{r['kol']}", "acc ortalaması (K3; CIFAR-100 val ya da CIFAR-10 test)", r["kol"], veri, f"{r['epoch_hyp']} epoch",
        float(r["acc_ort"]) * 100, "%", "sonuclar/hata-analizi/kol_ozet.csv", f"satır {j + 2}, sütun acc_ort", bol,
        "replikasyon" if veri == "CIFAR-10" else "K3-val-betimsel", n=int(r["n"]), std=float(r["acc_std"]) * 100,
        ham_deger=float(r["acc_ort"]), donusum="×100", sure_medyan=fl(r["sure_medyan_sn"]), ece=fl(r["ece_ort"]) * 100)
LIT = [("LIT-airbench94-C10", "airbench94 CIFAR-10 test doğruluğu (TTA; n=10 000 koşu)", "airbench94", "CIFAR-10", 94.01, "%",
        "jordan_2024_airbench", "arXiv:2404.00498v2, Tablo 4; std 0.128 pt", {"std": 0.128}),
       ("LIT-airbench94muon-C10", "airbench94_muon CIFAR-10 test doğruluğu (docstring, n=200)", "airbench94_muon", "CIFAR-10", 94.01, "%",
        "jordan_2025_airbenchrepo", "airbench94_muon.py docstring @4c1b6d1e (std yok)", {}),
       ("LIT-airbench96-C100-nocutout", "airbench96 CIFAR-100, yeniden ayarsız, flip, cutout yok", "airbench96", "CIFAR-100", 79.27, "%",
        "jordan_2024_airbench", "arXiv:2404.00498v2, Ek B Tablo 5 (makale sürümü, 40 epoch; legacy 37-epoch port ile aynı değil)", {}),
       ("LIT-airbench96-C100-cutout", "airbench96 CIFAR-100, yeniden ayarsız, flip + cutout", "airbench96", "CIFAR-100", 79.76, "%",
        "jordan_2024_airbench", "arXiv:2404.00498v2, Ek B Tablo 5", {}),
       ("LIT-resnet18-C100", "ResNet-18 CIFAR-100+ test doğruluğu (200 epoch, 50k eğitim)", "ResNet-18", "CIFAR-100", 77.54, "%",
        "devries_2017_cutout", "arXiv:1708.04552, Tablo 1, C100+ (5 koşu), ± 0.31", {"std": 0.31})]
for lid, met, yon, veri, d, b, atif, yer, ek in LIT:
    rec(lid, met, yon, veri, "—", d, b, "notlar/literatur-cipa.md", yer, "test", "literatur", kaynak="literatur", atif=atif,
        not_="Aynı koşulda üretilmedi; yalnız bağlam/replikasyon çıpası — kendi ölçümlerimizle sayısal karşılaştırma tablosuna konmaz "
             "(Tablo 4 replikasyon kapısı istisnası)", **ek)

# ───────────────────────── 10. B2 donmuş konfig vs R (G6) ─────────────────────────
konf = oku_csv("sonuclar/k6/b2_vs_r_konfig.csv")
KONF_SUT = ["B0_c100", "R_c100", "B2_c100", "R_tiny", "B2_aktarim_tiny", "B2_hedef_tiny", "R_in32", "B2_aktarim_in32",
            "oran_B2_c100_over_R_c100"]
for j, r in enumerate(konf):
    if r["tur"] in ("not", "kaynak"):
        continue
    if r["tur"] == "B2 arama özeti":
        continue
    for s in KONF_SUT:
        v = r[s]
        if v == "":
            continue
        deg = fl(v) if fl(v) is not None else v
        rec(f"KONF-{r['parametre']}-{s}", f"yapılandırma: {r['parametre']} ({r['tur']})", s, s.split("_")[-1], "—", deg, "",
            "sonuclar/k6/b2_vs_r_konfig.csv", f"satır {j + 2}, sütun {s}", "—", "post-hoc-betimsel",
            not_="K5'te fiilen koşan hyp_etkin (runs/*_s1000|s2000/meta.json)")
for cal, g in [("c100_T94", "T_94"), ("c100_T94x05", "½T_94"), ("c100_T94x2", "2T_94"), ("tiny_T94", "T_94^tiny")]:
    d = oku_json(f"sonuclar/b2/{cal}/dondurulmus.json")
    bu = d["butce"]
    veri = "Tiny-ImageNet32" if cal.startswith("tiny") else "CIFAR-100"
    kol = "B2-hedef" if cal.startswith("tiny") else "B2"
    for alan in ["n_b2_verilen", "n_b2_gerceklesen", "deneme_hedef", "deneme_tamam", "degerlendirme_arama", "degerlendirme_dogrulama",
                 "elenen_butce_yetersiz_veya_bellek"]:
        rec(f"B2B-{cal}-{alan}", f"B2 arama bütçesi: {alan}", kol, veri, g, bu[alan], "", f"sonuclar/b2/{cal}/dondurulmus.json",
            f"butce.{alan}", "val", "protokol", azaltilmis=bu["azaltilmis"], bitis=bu["arama_bitis_gerekcesi"], konfig=d["konfig_ozet"])
    gpu = (bu["duvar_sn_arama_toplam"] + bu["degerlendirme_dogrulama"] * bu["duvar_sn_degerlendirme_ort"]) / 3600
    rec(f"B2B-{cal}-gpusa", "B2 arama GPU-sa (türetilmiş: duvar_sn_arama_toplam + doğrulama×ort)/3600", kol, veri, g, gpu, "GPU-sa",
        f"sonuclar/b2/{cal}/dondurulmus.json", "butce.duvar_sn_arama_toplam, degerlendirme_dogrulama, duvar_sn_degerlendirme_ort", "val",
        "protokol", turetim="manifest §B2 formülü")
    if d.get("yedi_ort") is not None:
        rec(f"B2B-{cal}-yedi_ort", "B2 donmuş konfig 7-seed val ortalaması", kol, veri, g, d["yedi_ort"] * 100, "%",
            f"sonuclar/b2/{cal}/dondurulmus.json", "yedi_ort", "val", "protokol", ham_deger=d["yedi_ort"], donusum="×100",
            konfig=d["konfig_ozet"])

# ───────────────────────── 11. deney kaydı (G7) ─────────────────────────
dk = oku_csv("sonuclar/k6/deney_kaydi.csv")
for j, r in enumerate(dk):
    if r["kaynak"] not in ("faz toplamı", "yukarıdaki satırların toplamı"):
        continue
    ad = r["faz"].replace(" [faz toplamı]", "")
    kid = "TOPLAM" if r["faz"] == "TOPLAM" else ad.split(" (")[0].replace(" ", "_")
    for alan, birim in [("kosum_dizini", "koşum"), ("rc_degil0", "koşum"), ("gpu_sa", "GPU-sa")]:
        rec(f"KAYIT-{kid}-{alan}", f"deney kaydı: {alan}", ad, "—", "—", fl(r[alan]) if alan == "gpu_sa" else int(r[alan]), birim,
            "sonuclar/k6/deney_kaydi.csv", f"satır {j + 2}, sütun {alan}", "—", "deney-kaydi",
            ilk=r["ilk_baslangic"] or None, son=r["son_bitis"] or None)
    if r["faz"] == "TOPLAM":
        rec("KAYIT-zaman_araligi", "deney kaydı zaman aralığı", "hepsi", "—", "—", f"{r['ilk_baslangic']} → {r['son_bitis']}", "",
            "sonuclar/k6/deney_kaydi.csv", f"satır {j + 2}", "—", "deney-kaydi")

# ───────────────────────── 12. protokol sabitleri (şef ek görevi, 2026-10-27; etiket "protokol") ─────────────────────────
import re  # noqa: E402


def satir_oku(rel, no):
    return (WS / rel).read_text(encoding="utf-8").splitlines()[no - 1]


def satirdan(rel, no, desen, tur=float):
    """Belirtilen satırda deseni arar; bulunamazsa DUR (kaynak kaydıysa sayı uydurulmaz)."""
    m = re.search(desen, satir_oku(rel, no))
    if not m:
        raise SystemExit(f"PROT kaynağı bulunamadı: {rel}:{no} /{desen}/")
    return tur(m.group(1))


def prot(id_, ad, deger, birim, dosya, konum, bolum="—", **ek):
    rec(f"PROT-{id_}", ad, "protokol", ek.pop("veri", "—"), ek.pop("butce", "—"), deger, birim, dosya, konum, bolum, "protokol", **ek)


# (a) veri bölmeleri — data/data_manifest.md özet tablosu (satır 14–17)
DM = "data/data_manifest.md"
for no, anahtar, vad in [(14, "cifar100", "CIFAR-100"), (15, "cifar10", "CIFAR-10"), (16, "tinyimagenet32", "Tiny-ImageNet32"),
                         (17, "imagenet32_100", "ImageNet32-100")]:
    s = satir_oku(DM, no)
    h = [x.strip() for x in s.strip().strip("|").split("|")]
    assert h[0] == anahtar, (no, h[0])
    K_, ntr, nsp, nval, ntest = int(h[1]), int(h[2]), int(h[3]), int(h[4].split()[0]), int(h[5])
    ncmin, ncmed, ncmax = (int(x) for x in h[6].split("/"))
    for alan, d, b in [("K", K_, "sınıf"), ("train_resmi", ntr, "görüntü"), ("train_split", nsp, "görüntü"), ("val", nval, "görüntü"),
                       ("test", ntest, "görüntü"), ("nc_min", ncmin, "görüntü/sınıf"), ("nc_medyan", ncmed, "görüntü/sınıf"),
                       ("nc_maks", ncmax, "görüntü/sınıf")]:
        prot(f"veri-{vad}-{alan}", f"veri bölmesi: {alan}", d, b, DM, f"satır {no} (özet tablosu, {anahtar})", veri=vad,
             not_=("CIFAR-10 val/split yalnız sözleşme/kalibrasyon için; replikasyon tam 50k → resmî 10k test (data_manifest §2)"
                   if vad == "CIFAR-10" else ("test = resmî val (kilitli); n_c manifest train'inde (split öncesi)" if vad != "CIFAR-100"
                                              else "n_c resmî train'de (split öncesi; train_split 450/sınıf)")))
prot("veri-split_seed", "val bölmesi seed'i (katmanlı)", 20261012, "", DM, "§1 Split satırı (seed 20261012)", veri="CIFAR-100")
assert "seed 20261012" in (WS / DM).read_text(encoding="utf-8")

# (b) bütçe tavanı, ECE bayrağı, §10-26 sapmaları
tavan = satirdan("konu.md", 51, r"genel tavan ~75 → ~(\d+) GPU-sa")
prot("butce_tavan_gpusa", "toplam GPU-saat tavanı (kullanıcı kararı 2026-10-19, yaklaşık)", tavan, "GPU-sa", "konu.md", "satır 51",
     not_="'~80' yaklaşık tavan; gerçekleşen KAYIT-TOPLAM-gpu_sa")
ece = satirdan("hipotezler/ON-KAYIT-TASLAK.md", 394, r"ECE artışı > (\d+\.\d+)")
prot("ECE_bayrak_esigi", "kalibrasyon bayrak eşiği: ECE artışı >", ece * 100, "pp", "hipotezler/ON-KAYIT-TASLAK.md", "satır 394",
     ham_deger=ece, donusum="×100")
OK = "hipotezler/ON-KAYIT-TASLAK.md"
oklines = (WS / OK).read_text(encoding="utf-8").splitlines()
assert oklines[548].startswith("26. **MÜHÜR SONRASI SAPMALAR")
alt = []
for l in oklines[549:]:
    m = re.match(r"^\s+([a-z])\. \*\*", l)
    if m:
        alt.append(m.group(1))
    elif re.match(r"^\d+\. ", l) or l.startswith("#"):
        break
prot("sapma_10_26_sayisi", "mühür sonrası sapma sayısı §10-26 (" + "–".join([alt[0], alt[-1]]) + ")", len(alt), "sapma", OK,
     f"satır 549–{549 + len(alt)} (alt maddeler {', '.join(alt)})", not_="hepsi araç/sıra köprüsü; hiçbir test/hedef doğruluğu görülmeden")

# (c) güç kuralı ve seed sayıları
IS = "scripts/istatistik.py"
sat250 = satir_oku(IS, 250)
assert "m=9, guc=0.80, n_min=25" in sat250
prot("guc_n_min", "güç kuralı alt sınırı n_min", 25, "seed", IS, "satır 250 (seed_sayisi varsayılanı)")
prot("guc_hedef", "güç kuralı hedef t-gücü", 0.80, "", IS, "satır 250")
prot("alfa_Holm_en_siki", "α_H = 0.05/9 (Holm'un en sıkı basamağı)", 0.05 / 9, "", IS, "satır 250–252 (alfa/m, m = 9)")
L354 = 354
prot("s_yildiz", "havuzlanmış hücre std s*", satirdan(OK, L354, r"s\* = ([\d.]+) pp"), "pp", OK, f"satır {L354} (mühür değeri)")
prot("sigma_d_hat", "σ̂_d (eşli fark std tahmini)", satirdan(OK, L354, r"σ̂_d = ([\d.]+) pp"), "pp", OK, f"satır {L354}")
prot("n_hat", "formül seed sayısı n̂", satirdan(OK, L354, r"n̂ = (\d+) →", int), "seed", OK, f"satır {L354}")
prot("n_kesin", "kesin K5 seed sayısı n (n̂ ≤ 40 → 40)", satirdan(OK, L354, r"\*\*Kesin n = (\d+)\*\*", int), "seed", OK, f"satır {L354}")
prot("t_gucu_n40", "t-testi gücü (n = 40, σ_d 0.468, fark 0.3 pp)", satirdan(OK, L354, r"t-gücü ([\d.]+)"), "", OK, f"satır {L354}")
prot("birlesik_guc_delta", "birleşik 'Doğrulandı' gücü, gerçek fark = δ", satirdan(OK, L354, r"birleşik \"Doğrulandı\" gücü ([\d.]+)"), "",
     OK, f"satır {L354}")
prot("birlesik_MDE80", "%80 birleşik MDE (n = 40)", satirdan(OK, L354, r"birleşik %80 MDE ([\d.]+) pp"), "pp", OK, f"satır {L354}")
prot("sd_d_rel", "H_P5 sd(d_rel) (n_uç denetimi)", satirdan(OK, 358, r"sd\(d_rel\) ([\d.]+)"), "", OK, "satır 358")
prot("n_uc_formul", "H_P5 n_uç formülü (→ 69)", satirdan(OK, 358, r"→ n_uç = (\d+) \(aşağı çekilmez\)", int), "seed", OK, "satır 358")
prot("MDE_HP4_birlesik", "H_P4 birleşik MDE", satirdan(OK, 365, r"birleşik MDE ([\d.]+) pp"), "pp", OK, "satır 365")
prot("MDE_rel_HP5_n69", "H_P5 %80 birleşik MDE_rel (n = 69)", satirdan(OK, 374, r"%80 birleşik MDE_rel ≈ ([\d.]+)"), "", OK, "satır 374",
     not_="göreli ölçek (kesir); δ_rel = 0.00983")
prot("t_gucu_HP5_n69", "H_P5 t-gücü n = 69", satirdan(OK, 372, r"t-gücü n=69'da ([\d.]+)"), "", OK, "satır 372")

# (d) kural sabitleri — scripts/r_hyp_uret.py:56-67 (+ airbench94 reçete epoch)
RH = "scripts/r_hyp_uret.py"
prot("kural_a_m", "head lr çarpanı üssü a_m (m = (K/10)^a_m)", satirdan(RH, 59, r"A_M = ([\d.]+)"), "", RH, "satır 59")
prot("kural_m_kararli", "kararlılık sınırı m_kararlı (m·lr/11.5 ≤ 40)", satirdan(RH, 60, r"M_KARARLI = ([\d.]+)"), "", RH, "satır 60")
prot("kural_lr_src", "kaynak global lr η_src (airbench94)", satirdan(RH, 58, r"LR_SRC, B_SRC, W_SRC, M_SRC = ([\d.]+),"), "", RH, "satır 58")
prot("kural_B_src", "kaynak batch B_src", satirdan(RH, 58, r"= [\d.]+, (\d+),", int), "", RH, "satır 58")
assert "math.log10(23.0 / 11.5)" in satir_oku(RH, 61)
import math as _m  # noqa: E402
prot("kural_a_lr", "global lr üssü a_η = log10(23/11.5)", _m.log10(23.0 / 11.5), "", RH, "satır 61 (ifade log10(23.0/11.5))")
assert "math.sqrt(10.0 * 100.0)" in satir_oku(RH, 63)
prot("kural_K_b", "batch eşiği K_b = √(10·100)", _m.sqrt(10.0 * 100.0), "sınıf", RH, "satır 63 (ifade sqrt(10·100))")
prot("kural_B_kucuk", "kural batch'i (K ≥ K_b)", satirdan(RH, 64, r"B_KUCUK = (\d+)", int), "", RH, "satır 64")
prot("recete_epoch", "airbench94 reçete epoch'u (B0 @T_94)", satirdan("varyantlar/ortak/airbench94.py", 44, r"'train_epochs': ([\d.]+)"), "epoch",
     "varyantlar/ortak/airbench94.py", "satır 44")

# (e) kalibrasyon ve bellek-uygunluk
KJ = "sonuclar/kalibrasyon/butce_kalibrasyon.json"
kal = oku_json(KJ)
prot("kal_olcum_sayisi", "bütçe kalibrasyonu ölçüm sayısı", len(kal["olcumler"]), "ölçüm", KJ, "len(olcumler)")
prot("kal_bagil_rms", "kalibrasyon bağıl RMS artık", kal["artik"]["bagil_rms"] * 100, "%", KJ, "artik.bagil_rms",
     ham_deger=kal["artik"]["bagil_rms"], donusum="×100")
prot("kal_bagil_maks", "kalibrasyon bağıl maks artık", kal["artik"]["bagil_maks"] * 100, "%", KJ, "artik.bagil_maks",
     ham_deger=kal["artik"]["bagil_maks"], donusum="×100")
prot("kal_serbestlik", "kalibrasyon serbestlik derecesi", kal["artik"]["serbestlik"], "", KJ, "artik.serbestlik")
prot("kal_maks_sure", "kalibrasyon filtresi maks süre", kal["filtre"]["maks_sure_sn"], "s", KJ, "filtre.maks_sure_sn")
prot("kal_sha256", "kalibrasyon dosyası sha256 (mühür)", muhur["kalibrasyon_sha256"], "", "sonuclar/muhur/MUHUR.json", "kalibrasyon_sha256")
BD = "scripts/butce_doldurucu.py"
prot("uygun_tek_cift", "bellek-uygunluk (a) tek/çift epoch oranı eşiği >", satirdan(BD, 271, r'"tek_cift_oran": ([\d.]+)'), "", BD, "satır 271")
prot("uygun_ornek_basi", "bellek-uygunluk (b) örnek-başı adım süresi katı >", satirdan(BD, 272, r'"ornek_basi_kat": ([\d.]+)'), "×", BD, "satır 272")
prot("uygun_ayrilan", "bellek-uygunluk (c) ayrılan tepe bellek oranı ≥", satirdan(BD, 273, r'"ayrilan_oran": ([\d.]+)'), "× kart", BD, "satır 273")
prot("sure_bandi", "süre geçerlilik bandı ±", satirdan(BD, 68, r"TOLERANS = ([\d.]+)") * 100, "%", BD, "satır 68")

# (f) TPE (B2) ayarları
BT = "scripts/b2_tpe.py"
prot("tpe_n_startup", "TPE n_startup_trials", satirdan(BT, 86, r"N_STARTUP = (\d+)", int), "deneme", BT, "satır 86")
prot("tpe_tohum", "TPE tohumu", satirdan(BT, 87, r"TPE_TOHUM = (\d+)", int), "", BT, "satır 87")
prot("tpe_arama_seed_sayisi", "deneme başına seed (3000, 3001)", len(re.findall(r"\d+", satir_oku(BT, 82).split("#")[0].split("=")[1])),
     "seed", BT, "satır 82")
prot("tpe_dogrulama_seed_sayisi", "doğrulama taze seed (3100–3104)", len(re.findall(r"\d+", satir_oku(BT, 83).split("#")[0].split("=")[1])),
     "seed", BT, "satır 83")
prot("tpe_dogrulama_konfig", "doğrulanan en iyi konfig sayısı", satirdan(BT, 84, r"N_DOGRULAMA_KONFIG = (\d+)", int), "konfig", BT, "satır 84")
uzay = oku_json("sonuclar/muhur/b2_uzay_c100.json")
prot("tpe_uzay_boyutu", "B2 arama uzayı boyutu", len(uzay["uzay"]), "parametre", "sonuclar/muhur/b2_uzay_c100.json", "len(uzay)")
prot("tpe_head_lr_ust", "B2 head_lr_mult üst sınırı u", uzay["uzay_parametreleri"]["head_lr_ust"], "", "sonuclar/muhur/b2_uzay_c100.json",
     "uzay_parametreleri.head_lr_ust")
assert "multivariate=True" in satir_oku(BT, 654)

# (g) mühür ve test kilidi
prot("muhur_zaman", "mühür zamanı", muhur["zaman"], "", "sonuclar/muhur/MUHUR.json", "zaman")
prot("muhur_on_kayit_sha256", "mühürlü ON-KAYIT sha256", muhur["on_kayit_sha256"], "", "sonuclar/muhur/MUHUR.json", "on_kayit_sha256")
prot("muhur_aday", "mühürlenen kural adayı", muhur["aday"], "", "sonuclar/muhur/MUHUR.json", "aday")
kilit = json.loads((WS / "sonuclar/TEST_KILIDI_ACIK").read_text(encoding="utf-8"))
prot("test_kilidi_acilis", "test kilidi açılış zamanı (bir kez)", kilit["zaman"], "", "sonuclar/TEST_KILIDI_ACIK", "zaman",
     secenek=kilit["secenek"])

# (h) K5 kısmi maruziyet kayıtları (orkestrasyon_durumu.md; hiçbiri karar etkilemedi)
OD = "orkestrasyon_durumu.md"
l455, l456, l457 = satir_oku(OD, 455), satir_oku(OD, 456), satir_oku(OD, 457)
assert "10-26 00:02" in l455 and "2 K5 koşumunun test_nll/test_ece" in l455 and "B0 g1 s1000, B2 g1 s1000" in l455
assert "10-26 00:08" in l456 and "kollar_farkli" in l456 and "R_FINAL_cifar100_g1, B2_FINAL_cifar100_g1" in l456
assert "10-26 00:09" in l457 and "3 ablasyon koşumunun" in l457 and "test_acc_notta" in l457
prot("maruziyet_nll_ece_kosum", "K5 kısmi maruziyet: test_nll/test_ece'si ekrana düşen koşum", 2, "koşum", OD,
     "satır 455 (10-26 00:02; B0 g1 s1000, B2 g1 s1000)", bolum="test", karar_etkisi="yok")
prot("maruziyet_kapi_esitlik", "K5 aşama-2 kapısı 'kollar_farkli' tetiklemesi (R/B2 g1 s1000 test_acc eşitliği; teşhis)", 1, "olay", OD,
     "satır 456 (10-26 00:08)", bolum="test", karar_etkisi="yok")
prot("maruziyet_ablasyon_notta", "K5 kısmi maruziyet: TTA'sız test doğruluğu ekrana düşen ablasyon koşumu", 3, "koşum", OD,
     "satır 457 (10-26 00:09; R−headlr/−batch/−lr s1000)", bolum="test", karar_etkisi="yok")
prot("maruziyet_karar_etkisi", "maruziyetlerden etkilenen karar/kol/kural sayısı", 0, "", OD, "satır 455–457 ('Hiçbir karar etkilenmez')",
     bolum="test")
assert "Hiçbir karar etkilenmez" in l455 and "Hiçbir karar" in l457

# ───────────────────────── 13. mekanizma (post-hoc, train/val; ön-kayıtlı öngörüler ONCEDEN.md) ─────────────────────────
MEK_ET = "post-hoc mekanizma (train/val; ön-kayıtlı öngörüler ONCEDEN.md)"
MK = "sonuclar/mekanizma/"
if (WS / MK / "ongoru.csv").exists():
    ong = oku_csv(MK + "ongoru.csv")
    for j, r in enumerate(ong):
        rid = f"MEK-{r['id']}-{'recete' if r['rejim'] == 'recete' else 'esitadim'}"
        payda_sifir = r["id"] == "P2t-tiny"   # P2-DENETIM.md §3: payda ≈ 0.0033 → −333 anlamsız; SAYI KAYDEDİLMEZ
        dv = fl(r["deger"])
        if payda_sifir:
            deger, ek_not = r["durum"], ("Sayı KAYDEDİLMEDİ: formülün paydası (B0 toplam hareket log-açığı) ≈ 0.0033 → değer büyüklük olarak anlamsız "
                                         "(P2-DENETIM.md §3); yalnız ön-kayıtlı durum raporlanır")
        elif dv is None:
            deger, ek_not = r["deger"], "değer dizisi (c10 / c100 / tiny), kaynakta metin"
        else:
            deger, ek_not = dv, None
        rec(rid, f"ön-kayıtlı mekanizma öngörüsü: {r['aciklama']}", "B0/RC", "CIFAR-10/100, Tiny-ImageNet32", r["rejim"], deger,
            "" if not isinstance(deger, float) else "oran/fark", MK + "ongoru.csv", f"satır {j + 2} (id {r['id']}, rejim {r['rejim']})",
            "train/val", MEK_ET, ongoru_durumu=r["durum"], esik=r["esik"], not_=ek_not,
            uyari=("P2 YANLIŞLANDI yönü: RC head rel_dw B0'dan BÜYÜK (aşırı atış); ölçüm hatası değil (P2-DENETIM.md §1–2)"
                   if r["id"].startswith("P2") else None))
    P2 = MK + "p2_denetim.csv"
    pd_ = oku_csv(P2)
    pdx = {(r["bolum"], r["varyant"], r["olcut"]): (i + 2, float(r["deger"])) for i, r in enumerate(pd_)}

    def pdv(bolum, var, olc):
        return pdx[(bolum, var, olc)]

    def mek(id_, ad, deger, birim, konum, veri="—", **ek):
        rec(f"MEK-{id_}", ad, ek.pop("yontem", "B0/RC"), veri, ek.pop("butce", "reçete 9.9 ep"), deger, birim, P2 if "dosya" not in ek
            else ek.pop("dosya"), konum, "train/val", MEK_ET, **ek)

    # adım-1 doğrulaması (aynı init + batch; ||Δw||_RC/||Δw||_B0 ≈ m)
    for vk, m in [("c100", 10), ("tiny", 20)]:
        vals = [pdv("adim1", f"RC/B0_{vk}_s{s}", "head_dw_orani") for s in (100, 101, 102)]
        mek(f"adim1-{vk}-head_dw_orani", f"adım-1 head ||Δw|| oranı RC/B0 (m = {m}), 3 seed ortalaması", sum(v for _, v in vals) / 3, "×",
            f"satır {', '.join(str(i) for i, _ in vals)}", veri=vk, seed_degerleri=[round(v, 3) for _, v in vals],
            turetim="3 seed aritmetik ortalaması")
    # koşum ortalamaları ve türetilmiş oranlar
    for v in ["MEK_B0_c10", "MEK_B0_c100", "MEK_RC_c100", "MEK_B0_tiny", "MEK_RC_tiny"]:
        for o in ["head_rel_dw", "head_lr_g_bolu_w", "head_satir_norm", "head_g_norm"]:
            i, d = pdv("kosum_ort", v, o)
            mek(f"kosum-{v[4:]}-{o}", f"koşum ortalaması {o} (adım>1, 3 seed)", d, "", f"satır {i}", veri=v[4:], yontem=v[4:6])
    rd = lambda v, o: pdv("kosum_ort", v, o)  # noqa: E731
    for a_, b_, ad in [("MEK_B0_c100", "MEK_B0_c10", "c100/c10"), ("MEK_B0_tiny", "MEK_B0_c10", "tiny/c10")]:
        (ia, va), (ib, vb) = rd(a_, "head_lr_g_bolu_w"), rd(b_, "head_lr_g_bolu_w")
        mek(f"oran-saf_gradyan-{ad.replace('/', '_')}", f"B0 head saf gradyan terimi lr·||g||/||w|| oranı {ad}", va / vb, "×",
            f"satır {ia} / {ib}", yontem="B0", turetim="koşum ortalamaları oranı (P2-DENETIM.md §2)")
    for k_ in ["c100", "tiny"]:
        (ia, va), (ib, vb) = rd(f"MEK_RC_{k_}", "head_rel_dw"), rd(f"MEK_B0_{k_}", "head_rel_dw")
        mek(f"oran-RC_B0-rel_dw-{k_}", f"RC/B0 head rel_dw oranı ({k_})", va / vb, "×", f"satır {ia} / {ib}", veri=k_,
            turetim="koşum ortalamaları oranı")
        (ia, va), (ib, vb) = rd(f"MEK_RC_{k_}", "head_satir_norm"), rd(f"MEK_B0_{k_}", "head_satir_norm")
        mek(f"oran-RC_B0-head_norm_kosum-{k_}", f"RC/B0 head satır normu oranı, koşum ortalaması ({k_})", va / vb, "×",
            f"satır {ia} / {ib}", veri=k_, turetim="koşum ortalamaları oranı")
        (ia, va), (ib, vb) = pdv("son", f"MEK_RC_{k_}", "head_satir_norm_son"), pdv("son", f"MEK_B0_{k_}", "head_satir_norm_son")
        mek(f"oran-RC_B0-head_norm_son-{k_}", f"RC/B0 head satır normu oranı, son model ({k_})", va / vb, "×", f"satır {ia} / {ib}",
            veri=k_, turetim="son-model değerleri oranı")
        (ia, va), (ib, vb) = rd(f"MEK_RC_{k_}", "head_rel_dw"), rd("MEK_B0_c10", "head_rel_dw")
        mek(f"oran-RC_B0c10-rel_dw-{k_}", f"RC_{k_} head rel_dw / B0_c10 (K=10 düzeyini aşma katı)", va / vb, "×", f"satır {ia} / {ib}",
            veri=k_, turetim="koşum ortalamaları oranı")
    # son-model uyum ölçütleri (3 seed ortalaması)
    for v in ["MEK_B0_c10", "MEK_B0_c100", "MEK_RC_c100", "MEK_B0_tiny", "MEK_RC_tiny"]:
        for o, b in [("egitim_alt_notta_p_dogru_ort", ""), ("val_notta_p_dogru_ort", ""), ("val_notta_marj_ort", "logit"),
                     ("val_notta_marj_ls_orani", ""), ("egitim_alt_notta_marj_ls_orani", ""), ("head_norm_buyume", "×"),
                     ("head_toplam_rel_hareket", "")]:
            i, d = pdv("son", v, o)
            mek(f"son-{v[4:]}-{o}", f"son model {o} (3 seed ort.)", d, b, f"satır {i}", veri=v[4:], yontem=v[4:6])
    # P1e gövde/head ||g||/||w|| oranları (ongoru satırlarına bağlı betimsel kopya, okunurluk için)
    for oid, ad in [("P1e", "head ||g||/||w|| c100/c10"), ("P1e-govde", "gövde ||g||/||w|| c100/c10")]:
        j = next(i for i, r in enumerate(ong) if r["id"] == oid and r["rejim"] == "recete")
        mek(f"betimsel-{oid}", f"B0 {ad} oranı", float(ong[j]["deger"]), "×", f"satır {j + 2}", dosya=MK + "ongoru.csv", yontem="B0")

# ───────────────────────── 14. Faz 5 revizyon 1 — hakem maddeleri B1, B5, Ö5, Ö6, Ö7, Ö11, Ö15 ─────────────────────────
# B5: H05b m = 80 ıraksaması ve reçete lr çizelgesi, H11 seed sayısı
l506 = satir_oku(OK, 506)
assert "H05b m = 80 ön-uçuşta ıraksadı" in l506 and "rc=95" in l506 and "val 0.011" in l506
rec("KART-H05b-onucus-m=80-durum", "H05b m = 80 seviyesi ön-uçuşta ıraksadı (seviye düştü)", "son-katman lr çarpanı m = 80", "CIFAR-100",
    "T_94", "IRAKSADI", "", OK, "satır 506 (§10 sapma, H05b a.)", "val", "K4-val-kart (ön-uçuş)",
    m=80, seedler="900, 901", rc=95, val_acc_adim129=satirdan(OK, 506, r"adım 129'da val (\d+\.\d+)"),
    not_="Ön-uçuşta genel beklenti kapısıyla kesildi; karar etkisi yok (max D̄ m = 20'de)")
# B2 (hakem tur 1): K4 tur-1 ön-uçuşunda H05 "görülmemiş kazanç" kapısı (val; test değeri DEĞİL)
BI = "sonuclar/beklenti-ihlali.md"
b4, b5 = satir_oku(BI, 4), satir_oku(BI, 5)
assert "H05_hl10" in b4 and "B0_ab94" in b4 and "kart tavanı" in b4 and "KUYRUK-DURDU (rc=3)" in b5
mh = re.search(r"val (\d\.\d+) / (\d\.\d+) \(s(\d+)/(\d+)\) vs B0_ab94 (\d\.\d+) / (\d\.\d+) → Δ̄ \+(\d+\.\d+) pp > kart tavanı \+(\d+\.\d+) pp", b4)
if not mh:
    raise SystemExit(f"INCELE kaynağı bulunamadı: {BI}:4")
h_a, h_b, b_a, b_b = (float(mh.group(i)) for i in (1, 2, 5, 6))
dbar_kaynak, tavan = float(mh.group(7)), float(mh.group(8))
dbar_ham = ((h_a - b_a) + (h_b - b_b)) / 2
assert abs(dbar_ham * 100 - dbar_kaynak) < 0.005, (dbar_ham, dbar_kaynak)
assert "Karar (şef)" in satir_oku(BI, 17) and "k4-h05-kontrol" in satir_oku(BI, 19)
rec("INCELE-H05-onucus", "K4 tur-1 ön-uçuş H05 (m = 10) val kazancı Δ̄ vs B0_ab94 — 'görülmemiş kazanç' kapısı tetiklendi",
    "son-katman lr çarpanı m = 10 (H05_hl10)", "CIFAR-100", "T_94", dbar_kaynak, "pp", BI, "satır 4–5 (bulgu); satır 17–21 (karar)",
    "val", "K4-val-kart (ön-uçuş)", ham_deger=round(dbar_ham, 6), donusum="Δ̄ = ort(H05 − B0) × 100, seed başına eşleştirilmiş",
    n=2, seedler=f"{mh.group(3)}, {mh.group(4)}", H05_val=f"{h_a:.4f} / {h_b:.4f}", B0_val=f"{b_a:.4f} / {b_b:.4f}",
    tavan_pp=tavan, rc=3, kapi="K4 val kapısı (ön-uçuş beklenti kuralı); test kümesi değeri DEĞİL",
    karar="Hata/sızıntı bulunmadı; tavan kaynaksız sezgiseldi; k4-tur1-v2'de yalnız H05 tavan kuralları durdurucu değil (İNCELE); "
          "karar 5-seed tarama + 15-seed doğrulama kart kuralı ve K5 test kilidiyle",
    karar_etkisi="yok (kapı yalnız kuyruğu durdurdu; kart kararı ayrı kuralla)",
    uyari="Beklenti ihlali alarmı (görülmemiş-kazanç tavanı) — denetlendi: veri/split, bütçe, varyant sha, metrik hesabı aynı (beklenti-ihlali.md:11-15); "
          "GPU m = 1 kontrolü ebeveynle birebir (orkestrasyon_durumu.md:347)")
rec("INCELE-H05-onucus-tavan", "H05 kartı 'görülmemiş kazanç' tavanı (ön-uçuş durdurucu; kaynaksız sezgisel üst sınır)", "protokol", "CIFAR-100",
    "T_94", tavan, "pp", BI, "satır 4–5", "val", "protokol",
    not_="Manipülasyon kütüphanesi A1 tipik üst sınır 1.0 pp × 2; CIFAR-100 head-lr için literatür değeri yok (kaynak satır 5)")
o347 = satir_oku(OD, 347)
assert "k4-h05-kontrol" in o347 and "BİREBİR" in o347
mk = re.search(r"BİREBİR \((\d\.\d+)/(\d\.\d+)/(\d\.\d+)\)", o347)
if not mk:
    raise SystemExit(f"INCELE kaynağı bulunamadı: {OD}:347")
assert abs(float(mk.group(1)) - b_a) < 1e-9  # ebeveyn s900 val ile aynı
rec("INCELE-H05-kontrol-m1", "k4-h05-kontrol: GPU'da m = 1 (H05 varyantı, s900) val doğruluğu — ebeveynle birebir", "H05 varyantı m = 1",
    "CIFAR-100", "T_94", round(float(mk.group(1)) * 100, 2), "%", OD, "satır 346–347 (2026-10-19 12:39)", "val", "K4-val-kart (ön-uçuş)",
    ham_deger=float(mk.group(1)), donusum="×100", val_acc_ttasiz=float(mk.group(2)), val_nll=float(mk.group(3)), n=1, seedler="900",
    kosul="|acc − 0.6920| ≤ 0.006 (beklenti-ihlali.md:19)", kapi="K4 val kapısı denetimi; test kümesi değeri DEĞİL")
AB = "varyantlar/ortak/airbench94.py"
prot("recete_lr_isinma", "reçete lr ısınma payı (toplam adımın)", satirdan(AB, 381, r"total_train_steps \* (\d+\.\d+)") * 100, "%", AB,
     "satır 381", ham_deger=satirdan(AB, 381, r"total_train_steps \* (\d+\.\d+)"))
prot("recete_lr_bas", "reçete ısınma başlangıç lr katı", satirdan(AB, 385, r"return (\d+\.\d+) \* \(1 - frac\)"), "× tepe lr", AB, "satır 385")
prot("recete_lr_son", "reçete lineer iniş son lr katı", satirdan(AB, 388, r"\+ (\d+\.\d+) \* frac"), "× tepe lr", AB, "satır 388")
prot("H11_seed_n", "H11 birleşim kartı taze seed sayısı (300–314)", satirdan(OK, 243, r"\((\d+) taze seed, 300–314", int), "seed", OK, "satır 243")

# B1: B2 arama deneme sayıları, TPE başlangıç evresi, sıcak başlangıç
nst = next(k for k in KAYIT if k["id"] == "PROT-tpe_n_startup")["deger"]
assert "Deneme 0 = B0 reçetesi (enqueue_trial)" in satir_oku(BT, 6) and "--ek-baslangic" in satir_oku(BT, 29)
for cal, g in [("c100_T94x05", "½T_94"), ("c100_T94", "T_94"), ("c100_T94x2", "2T_94")]:
    d = oku_json(f"sonuclar/b2/{cal}/dondurulmus.json")
    tamam = d["butce"]["deneme_tamam"]
    ekb = (d.get("ayarlar") or {}).get("ek_baslangic")
    sabit = 2 if ekb else 1
    rec(f"B2B-{cal}-tpe_model_deneme", "TPE modelinin güdümlediği deneme sayısı = max(0, deneme_tamam − n_startup)", "B2", "CIFAR-100", g,
        max(0, tamam - nst), "deneme", f"sonuclar/b2/{cal}/dondurulmus.json", f"butce.deneme_tamam ({tamam}) − PROT-tpe_n_startup ({nst})",
        "val", "protokol", tpe_model_devrede=tamam > nst, kaynak_idler=[f"B2B-{cal}-deneme_tamam", "PROT-tpe_n_startup"],
        turetim="Optuna TPESampler(n_startup_trials=20): ilk 20 tamamlanan deneme (sıraya alınan sabit başlangıçlar dahil) model kullanmaz")
    rec(f"B2B-{cal}-sabit_baslangic", "sıraya alınmış sabit başlangıç denemesi sayısı (B0 reçetesi [+ T_94 donmuşu])", "B2", "CIFAR-100", g,
        sabit, "deneme", f"sonuclar/b2/{cal}/dondurulmus.json", "ayarlar.ek_baslangic" + (" (dolu)" if ekb else " (yok)") + "; b2_tpe.py:6, :29",
        "val", "protokol")
    rec(f"B2B-{cal}-rastgele_baslangic", "başlangıç evresindeki rastgele örnek sayısı = min(deneme, n_startup) − sabit", "B2", "CIFAR-100", g,
        min(tamam, nst) - sabit, "deneme", f"sonuclar/b2/{cal}/dondurulmus.json", "butce.deneme_tamam, ayarlar.ek_baslangic", "val", "protokol",
        turetim="türetilmiş")
    if ekb:
        esit = all(abs(float(ekb[p]) - float(d["params"][p])) < 1e-12 if not isinstance(ekb[p], str) else ekb[p] == d["params"][p]
                   for p in ekb)
        den = oku_csv(f"sonuclar/b2/{cal}/denemeler.csv")
        kaz = [r["k"] for r in den if r["konfig_ozet"] == d["konfig_ozet"]]
        rec(f"B2B-{cal}-donmus_eq_ek_baslangic", "donmuş konfig parametreleri = sıcak başlangıç (T_94 donmuşu) parametreleri", "B2",
            "CIFAR-100", g, esit, "", f"sonuclar/b2/{cal}/dondurulmus.json", "params vs ayarlar.ek_baslangic (15 parametre)", "val", "protokol",
            kazanan_deneme_k=kaz, not_=f"donmuş konfig denemeler.csv'de k = {', '.join(kaz)} (sıcak başlangıç denemesi); epoch Φ_T ile farklı")

# Ö15: gerçekleşen epoch (metrics.json 'epoch' = ornek_gecis/n_egitim; flop_ozet.csv epoch_ort) + Smith 2018 literatür
for j, f in enumerate(flop):
    kid = KOL_ID[f["varyant"]]
    rec(f"EPOCH-{kid}", "gerçekleşen eğitim epoch'u (örnek geçişi / n_eğitim), seed ortalaması", f["kol"], VERI_AD[f["veri"]], f["G_etiket"],
        float(f["epoch_ort"]), "epoch", "sonuclar/k6/flop_ozet.csv", f"satır {j + 2}, sütun epoch_ort", "test", "protokol",
        adim=float(f["adim_ort"]), not_="hyp epoch'u (Φ_T) KONF-train_epochs@* kayıtlarında; B0 ½T/2T'de batch 1024 drop_last farkı")
CA = "notes/citation-audit.md (makale WS)"
for lid, d_, ad in [("LIT-smith2018-C100-min_epoch", 25, "Smith 2018 CIFAR-100 ResNet-56 en kısa koşu (1cycle)"),
                    ("LIT-smith2018-C100-max_epoch", 400, "Smith 2018 CIFAR-100 ResNet-56 en uzun koşu (step)")]:
    rec(lid, ad, "ResNet-56 (Smith 2018)", "CIFAR-100", "—", d_, "epoch", CA, "satır 35 ve 82 (arXiv:1803.09820 §5.4, Tablo 2; "
        "1cycle 25/50/100, step 100/200/400 epoch)", "test", "literatur", kaynak="literatur", atif="smith_2018_disciplined",
        not_="Aynı koşulda üretilmedi; yalnız bağlam (bütçe karşıtlığı)")

# Ö7: H_P5 MDE_rel n = 40 (diğer güç kayıtları bölüm 12'de)
prot("MDE_rel_HP5_n40", "H_P5 %80 birleşik MDE_rel (n = 40)", satirdan(OK, 374, r"\(n=40'ta (\d+\.\d+)\)"), "", OK, "satır 374")

# Ö11: bozunum tabanı karşılaştırması (yaklaşık, türetilmiş; P2-DENETIM.md §2)
if (WS / MK / "p2_denetim.csv").exists():
    for v in ["MEK_B0_c10", "MEK_B0_c100"]:
        for t in ["0.5", "0.75", "0.99"]:
            (i1, h), (i2, b) = pdv("yorunge", v, f"head_rel_dw_t{t}"), pdv("yorunge", v, f"bozunum_tabani_t{t}")
            mek(f"yaklasik-{v[4:]}-t{t}-rel_dw_vs_bozunum", f"head rel_dw ölçülen / bozunum tabanı tahmini @t/T={t} (yaklaşık, türetilmiş)",
                h / b, "×", f"satır {i1} / {i2}", veri=v[4:], yontem=v[4:6], olculen=h, bozunum_tahmini=b,
                not_="bozunum tabanı türetilmiş yaklaşık üst-yaklaşım (yön tutarlılığı varsayımı; vektörel ayrıştırma yok) — P2-DENETIM.md §2")
        (i1, gtr), (i2, rdw) = rd(v, "head_lr_g_bolu_w"), rd(v, "head_rel_dw")
        mek(f"yaklasik-{v[4:]}-gradyan_terimi_payi", "skaler oran lr·||g||/||w|| ÷ rel_dw (koşum ort.; yaklaşık, vektör toplamı değil)",
            gtr / rdw, "", f"satır {i1} / {i2}", veri=v[4:], yontem=v[4:6], not_="skaler okuma; gerçek pay belirsiz (vektör toplamı)")
        i3, bt = rd(v, "bozunum_tabani_tahmini")
        mek(f"yaklasik-{v[4:]}-bozunum_tabani_kosum", "bozunum tabanı tahmini, koşum ortalaması (yaklaşık)", bt, "", f"satır {i3}",
            veri=v[4:], yontem=v[4:6])

# Ö5: kol başına etkin mimari hücre (genişlik × batch) — k5_uzun.csv (koşan yapılandırma)
for v in sorted({r["varyant"] for r in uzun}):
    w = {r["genislik_carpani"] for r in uzun if r["varyant"] == v}
    b = {r["batch_size"] for r in uzun if r["varyant"] == v}
    assert len(w) == 1 and len(b) == 1, v
    w0, b0_ = w.pop(), b.pop()
    if w0 == "" or b0_ == "":
        print(f"HUCRE atlandı (alan boş; airbench dışı mimari?): {v} genislik='{w0}' batch='{b0_}'")
        continue
    wi, bi = float(w0), int(float(b0_))
    satir_no = next(i + 2 for i, r in enumerate(uzun) if r["varyant"] == v)
    rec(f"HUCRE-{KOL_ID[v]}", "etkin mimari hücre (genişlik çarpanı × batch)", KOL_ID[v].split("-")[0], KOL_ID[v].split("-", 1)[1].rsplit("-", 1)[0],
        KOL_ID[v].rsplit("-", 1)[1], f"{wi:g}×{bi}", "", "sonuclar/k6/k5_uzun.csv", f"varyant {v} (ilk satır {satir_no}), sütun genislik_carpani, batch_size",
        "test", "protokol", genislik=wi, batch=bi,
        not_=("bellek geri çekilmesi: istenen 1×512 uygun değil → 0.75×512 (ön-kayıtlı geri_cekil)" if "in32" in v and wi == 0.75 else None))

# Ö6: batch'in donanım-verimi payı (kalibrasyon t_adım; K4 H09 kartı)
ta = {(a["genislik_carpani"], a["batch_size"]): (i, a["t_adim_sn"]) for i, a in enumerate(kal["adim"])}
(i512, t512), (i1024, t1024) = ta[(1.0, 512)], ta[(1.0, 1024)]
prot("kal_t_adim_w1_B512", "kalibre adım süresi w = 1, B = 512", t512, "s/adım", KJ, f"adim[{i512}].t_adim_sn")
prot("kal_t_adim_w1_B1024", "kalibre adım süresi w = 1, B = 1024", t1024, "s/adım", KJ, f"adim[{i1024}].t_adim_sn")
rec("DER-batch_ornek_basi_sure_orani", "örnek başına adım süresi oranı (B 512 / B 1024), w = 1", "donanım", "CIFAR-100", "—",
    (t512 / 512) / (t1024 / 1024), "×", KJ, f"adim[{i512}], adim[{i1024}]", "—", "post-hoc-betimsel",
    kaynak_idler=["PROT-kal_t_adim_w1_B512", "PROT-kal_t_adim_w1_B1024"], turetim="(t512/512)/(t1024/1024); < 1 ⇒ küçük batch örnek başına daha hızlı")
eR, eB0 = (next(k for k in KAYIT if k["id"] == x)["deger"] for x in ("EPOCH-R-CIFAR-100-G1", "EPOCH-B0-CIFAR-100-G1"))
rec("DER-epoch_orani_R_B0_T94", "gerçekleşen epoch oranı R / B0 @T_94 (aynı süre)", "R vs B0", "CIFAR-100", "T_94", eR / eB0, "×",
    "sonuclar/k6/flop_ozet.csv", "epoch_ort (R_FINAL_cifar100_g1, B0_FINAL_cifar100_g1)", "test", "post-hoc-betimsel",
    kaynak_idler=["EPOCH-R-CIFAR-100-G1", "EPOCH-B0-CIFAR-100-G1"])
H = {k["id"]: k for k in KAYIT if k["id"].startswith("KART-H09")}
dT_alt, dE = H["KART-H09-alt-b512_T94-mutlak_pp"]["deger"], H["KART-H09-ablasyon-b512_ep9p9-mutlak_pp"]["deger"]
dT20 = H["KART-H09-karar-b512_T94-mutlak_pp"]["deger"]
rec("DER-H09-donanim_payi-seed200_214", "batch kazancının sabit-epoch'ta açıklanmayan payı (aynı seed 200–214; betimsel)", "H09 batch 512",
    "CIFAR-100", "T_94", (dT_alt - dE) / dT_alt * 100, "%", "sonuclar/k6/kart_kararlari.csv", "H09 alt küme 200–214 (+%.3f) ve ablasyon 9.9 ep (+%.3f)"
    % (dT_alt, dE), "val", "post-hoc-betimsel", kaynak_idler=["KART-H09-alt-b512_T94-mutlak_pp", "KART-H09-ablasyon-b512_ep9p9-mutlak_pp"],
    turetim="(Δ_T94 − Δ_9.9ep)/Δ_T94; iki kol aynı B0 seed bloğuna karşı ama kendi aralarında eşli test yok — GA yok",
    not_="'donanım verimi payı' yorumu yaklaşık: sabit süredeki ek epoch (DER-epoch_orani_R_B0_T94) dışında etkileşim de içerebilir")
rec("DER-H09-donanim_payi-hakem", "aynı pay, hakemin hesabı (n = 20 karar satırı vs n = 15 ablasyon; farklı seed kümeleri)", "H09 batch 512",
    "CIFAR-100", "T_94", (dT20 - dE) / dT20 * 100, "%", "sonuclar/k6/kart_kararlari.csv", "H09 karar (n=20, +%.3f) ve ablasyon (n=15, +%.3f)"
    % (dT20, dE), "val", "post-hoc-betimsel", kaynak_idler=["KART-H09-karar-b512_T94-mutlak_pp", "KART-H09-ablasyon-b512_ep9p9-mutlak_pp"],
    turetim="(Δ_T94,n20 − Δ_9.9ep)/Δ_T94,n20", not_="seed kümeleri farklı (100–104 ∪ 200–214 vs 200–214); seed200_214 sürümü tercih edilir")

# ───────────────────────── 15. EK ön-kayıt: ImageNet32 K-taraması @ n_c = 500 (Holm-6; tahlil 2026-10-29 12:01, BİR KEZ) ─────────────────────────
# Kaynak: hipotezler/EK-ONKAYIT-IN32-200.md (mühürlü; sonuclar/muhur/EK-MUHUR-IN32.json). Resmî çıktı YALNIZ sonuclar/ek_in32/aile.json
# (+ tahlil-ek-in32.md); koşum dosyalarından doğruluk OKUNMAZ, test yeniden hesaplanmaz. Süre geçerliliği: sonuclar/ek_sure_ozet.json
# (scripts/ek_sure_ozet.py, mühür dışı) + runs/ek_zincir.log. GPU-sa: makale WS evidence/turetilmis/ek_deney_kaydi.csv
# (evidence/scripts/ek_deney_kaydi.py; k6_deney_kaydi.py yöntemi) — bu bölümden ÖNCE koşulmuş olmalı.
EKA = "sonuclar/ek_in32/aile.json"
EKMD = "sonuclar/ek_in32/tahlil-ek-in32.md"
EKON = "hipotezler/EK-ONKAYIT-IN32-200.md"
eka = oku_json(EKA)
EKV = {"imagenet32_50": ("in32_50", "ImageNet32-50@500", 50), "imagenet32_100_n500": ("in32_100n500", "ImageNet32-100@500", 100),
       "imagenet32_200": ("in32_200", "ImageNet32-200@500", 200)}
EKKARS = {"B0": ("R − B0", "R-B0"), "B2_akt": ("R − B2-aktarım", "R-B2akt")}
md_sat = {m.group(1): i + 1 for i, l in enumerate((WS / EKMD).read_text(encoding="utf-8").splitlines())
          for m in [re.match(r"^\| (H_E\d) \|", l)] if m}
# (a) protokol: T_94^h (B0 2000–2004 medyanı), δ, n, aile büyüklüğü, süre kuralı
uo = oku_json("kuyruk/ek_uretim_ozeti.json")
for i, gx in enumerate(uo["gecmis"]):
    if "T94_hedef" not in gx:
        continue
    kisa, vad, K_ = EKV[gx["veri"]]
    rec(f"EK-PROT-T94-{kisa}", f"T_94^h ({vad}; B0 2000–2004 FİNAL test koşumları, sure_gecerli = 1 medyan eğitim süresi)", "protokol", vad,
        f"T_94^{kisa}", gx["T94_hedef"]["T"], "s", "kuyruk/ek_uretim_ozeti.json", f"gecmis[{i}].T94_hedef.T (veri {gx['veri']})", "test",
        "protokol", K=K_, n_c=500, tanim=gx["T94_hedef"].get("tanim"))
dl = {s["delta"] for s in eka["birincil"]}
assert len(dl) == 1, dl
EK_DELTA = dl.pop() * 100
rec("EK-PROT-delta", "pratik marj δ (EK Holm-6)", "protokol", "—", "—", EK_DELTA, "pp", EKA, "birincil[*].delta (6 satırda aynı)", "—",
    "protokol", ham_deger=EK_DELTA / 100, donusum="×100")
nl = {s["n"] for s in eka["birincil"]}
assert len(nl) == 1, nl
rec("EK-PROT-n", "EK seed sayısı n (her H_E, seed-eşli)", "protokol", "—", "—", nl.pop(), "seed", EKA, "birincil[*].n", "test", "protokol",
    seedler=f"{min(eka['birincil'][0]['seedler'])}–{max(eka['birincil'][0]['seedler'])}")
rec("EK-PROT-aile_buyuklugu", "EK Holm ailesindeki test sayısı (ayrı aile; ana Holm-9 kararları değişmez)", "protokol", "—", "—",
    len(eka["birincil"]), "test", EKA, "len(birincil)", "test", "protokol")
s104, s146 = satir_oku(EKON, 104), satir_oku(EKON, 146)
if "doğruluk orijinalden" not in s104 or "süre tekrarı" not in s146:
    raise SystemExit(f"EK süre kuralı kaynağı bulunamadı: {EKON}:104/146")
rec("EK-PROT-sure_kurali", "EK süre kuralı: ±%5 bant / termal ihlalinde aynı seed+ayarla BİR süre tekrarı; doğruluk HER ZAMAN orijinal koşumdan, "
    "süre tekrarı doğruluk için kullanılmaz", "protokol", "—", "—", "bant ihlali → 1 süre tekrarı; doğruluk orijinalden", "", EKON,
    "satır 104 (§4) ve 146 (§8)", "—", "protokol")
bt151 = satirdan(EKON, 151, r"≈ ([\d.]+) GPU-sa\*\*")
rec("EK-PROT-butce_tahmini", "EK ön-kayıtlı GPU-sa bütçe tahmini (duvar; kalibrasyon + 3 final kuyruğu + tekrar payı); aşım kolları KESMEZ (§8)",
    "protokol", "—", "—", bt151, "GPU-sa", EKON, "satır 151 (§8 Bütçe tahmini)", "—", "protokol",
    not_="aynı satır: '~80 tavanının aşımı kullanıcı talimatına dayanır; makalede beyan' (satır 152)")
# (b) birincil Holm-6: H_E1–H_E6
for i, s in enumerate(eka["birincil"]):
    m = re.match(r"^R − (B0|B2_akt) \((imagenet32_\w+), test, (T_94\^\S+)\)$", s["aciklama"])
    if not m:
        raise SystemExit(f"EK şema: açıklama çözülemedi: {s['aciklama']}")
    yon, _ = EKKARS[m.group(1)]
    kisa, vad, K_ = EKV[m.group(2)]
    ga_a, ga_u = s["ga_alt"] * 100, s["ga_ust"] * 100
    icinde = (ga_a > -EK_DELTA) and (ga_u < EK_DELTA)
    if icinde != bool(s["esdegerlik_betimsel"]):
        raise SystemExit(f"EK {s['id']}: esdegerlik_betimsel bayrağı GA ile uyuşmuyor")
    rec(f"EK-AILE-{s['id']}", "eşli ortalama fark (EK birincil, Holm-6)", yon, vad, m.group(3), s["ortalama_fark"] * 100, "pp", EKA,
        f"birincil[{i}] (id {s['id']}); = {EKMD} satır {md_sat[s['id']]}", "test", "ek-birincil",
        ham_deger=s["ortalama_fark"], donusum="×100", n=s["n"], ga_alt=ga_a, ga_ust=ga_u, std_fark=s["std_fark"] * 100, t=s["t"],
        df=s["df"], p_t=s["p_t"], p_holm=s["p_holm"], p_wilcoxon=s["p_wilcoxon"], wilcoxon_yontem=s.get("wilcoxon_yontem"),
        W_arti=s.get("W_arti"), d_z=s["d_z"], g_z=s["g_z"], delta=s["delta"] * 100, olcek=s["olcek"], karar=s["karar"],
        esdegerlik_betimsel=bool(s["esdegerlik_betimsel"]), K=K_, n_c=500, aciklama=s["aciklama"],
        seedler=f"{min(s['seedler'])}–{max(s['seedler'])}",
        eslesmeyen=(None if not (s["eslesmeyen"]["yalniz_a"] or s["eslesmeyen"]["yalniz_b"]) else s["eslesmeyen"]),
        not_=("K = 200'de Ş1 m-koruması bağlar (m = 16.23): H_E1/H_E2 kuralın korumalı hâlini sınar, a_m'yi değil (figure-plan F6, hakem F.10)"
              if K_ == 200 else None))
    if icinde:
        rec(f"EK-ESD-{s['id']}", "eşdeğerlik okuması: max(|GA_alt|, |GA_üst|) (GA ⊂ (−δ, +δ) ise < δ)", yon, vad, m.group(3),
            max(abs(ga_a), abs(ga_u)), "pp", EKA, f"birincil[{i}] (id {s['id']}).esdegerlik_betimsel = true", "test", "post-hoc-betimsel",
            n=s["n"], ga_alt=ga_a, ga_ust=ga_u, delta=EK_DELTA, ga_delta_icinde=True, kaynak_idler=[f"EK-AILE-{s['id']}"],
            turetim=f"EK-AILE-{s['id']} GA'sından; EK §6 'pratik eşdeğer (betimsel)' okuması; karar değil, TOST değil")
rec("EK-AILE-dogrulanan_sayisi", "EK Holm-6 ailesinde DOGRULANDI sayısı", "aile", "—", "—",
    sum(1 for s in eka["birincil"] if s["karar"] == "DOGRULANDI"), "test", EKA, "birincil[*].karar", "test", "ek-birincil",
    toplam=len(eka["birincil"]))
# (c) betimsel (Holm dışı, post-hoc): K tablosu, log K eğimi, n_c etkisi, Tiny-dışı alt grup
bt = eka["betimsel"]
KTV = {"in32_50": "ImageNet32-50@500", "in32_100n500": "ImageNet32-100@500", "in32_200": "ImageNet32-200@500"}
HE_ID = {("in32_200", "B0"): "H_E1", ("in32_200", "B2_akt"): "H_E2", ("in32_50", "B0"): "H_E3", ("in32_50", "B2_akt"): "H_E4",
         ("in32_100n500", "B0"): "H_E5", ("in32_100n500", "B2_akt"): "H_E6"}
EKK = {k["id"]: k for k in KAYIT if k["id"].startswith("EK-AILE-H_E")}
for v, d in bt["K_tablosu"].items():
    for kars in ("B0", "B2_akt"):
        yon, kk = EKKARS[kars]
        val = d[f"R-{kars}_pp"]
        kid = f"EK-AILE-{HE_ID[(v, kars)]}"
        assert abs(val - EKK[kid]["deger"]) < 1e-9, (v, kars)
        rec(f"EK-KTAB-{v}-{kk}", "K tablosu: seed-ortalama eşli fark (betimsel kopya; = EK birincil satırı)", yon, KTV[v], f"T_94^{v}", val, "pp",
            EKA, f"betimsel.K_tablosu.{v}.R-{kars}_pp", "test", "post-hoc-betimsel", K=d["K"], n_c=d["n_c"], kaynak_idler=[kid])
for kars, d in bt["K_egilimi"].items():
    yon = EKKARS[kars[2:]][0]
    rec(f"EK-KEGIM-{EKKARS[kars[2:]][1]}", "log K'ye karşı OLS eğimi (doğal log, np.log; K ∈ {50, 100, 200} @ n_c 500)", yon,
        "ImageNet32 (K-taraması)", "T_94^h", d["egim_pp_log_K"], "pp / ln K", EKA, f"betimsel.K_egilimi.{kars}.egim_pp_log_K", "test",
        "post-hoc-betimsel", nokta=d["nokta"], not_=d["not"] + "; doğal log: scripts/ek_tahlil_in32.py:113 (x = np.log(K))")
for kars, d in bt["n_c_etkisi"].items():
    yon, kk = EKKARS[kars[2:]]
    ana = next(k for k in KAYIT if k["id"] == ("AILE-H_P7" if kars == "R-B0" else "AILE-H_P9"))
    assert abs(d["n_c_1217_pp_K5"] - ana["deger"]) < 1e-9, kars
    rec(f"EK-NC-{kk}-n500", "n_c etkisi: IN32-100 @ n_c = 500 (EK)", yon, "ImageNet32-100@500", "T_94^in32_100n500", d["n_c_500_pp"], "pp",
        EKA, f"betimsel.n_c_etkisi.{kars}.n_c_500_pp", "test", "post-hoc-betimsel", n_c=500,
        kaynak_idler=[f"EK-AILE-{HE_ID[('in32_100n500', kars[2:])]}"], not_=d["not"])
    rec(f"EK-NC-{kk}-n1217", "n_c etkisi: ana K5 IN32-100 @ n_c ≈ 1217 (ayrı Holm-9 ailesi)", yon, "ImageNet32-100", "T_94^in32",
        d["n_c_1217_pp_K5"], "pp", EKA, f"betimsel.n_c_etkisi.{kars}.n_c_1217_pp_K5 (= sonuclar/k5/aile.json {ana['id'][5:]})", "test",
        "post-hoc-betimsel", n_c="≈1217", kaynak_idler=[ana["id"]], not_=d["not"])
for v, d in bt["tiny_disi"].items():
    ort = {}
    for kol, x in d["kollar"].items():
        ort[kol] = x["ort"] * 100
        rec(f"EK-TINYDISI-{v}-{kol.replace('_', '')}", "Tiny-ortak sınıflar çıkarılmış sınıf-başı test doğruluğu ortalaması (seed ortalaması)",
            kol.replace("B2_akt", "B2-aktarım"), KTV[v], f"T_94^{v}", x["ort"] * 100, "%", EKA, f"betimsel.tiny_disi.{v}.kollar.{kol}.ort",
            "test", "post-hoc-betimsel", ham_deger=x["ort"], donusum="×100", n=x["n"], tiny_ortak_sinif_n=d["tiny_ortak_sinif_n"])
    for kars in ("B0", "B2_akt"):
        yon, kk = EKKARS[kars]
        rec(f"EK-TINYDISI-{v}-fark-{kk}", "Tiny-dışı alt grupta ortalamalar farkı (türetilmiş; GA/test yok)", yon, KTV[v], f"T_94^{v}",
            ort["R"] - ort[kars], "pp", EKA, f"betimsel.tiny_disi.{v}.kollar.{{R,{kars}}}.ort", "test", "post-hoc-betimsel",
            n=d["kollar"]["R"]["n"], tiny_ortak_sinif_n=d["tiny_ortak_sinif_n"],
            kaynak_idler=[f"EK-TINYDISI-{v}-R", f"EK-TINYDISI-{v}-{kars.replace('_', '')}"],
            turetim="ort_R − ort_karşıt (×100); iki kol aynı 40 seed → ortalamalar farkı = eşli farkların ortalaması; dağılım/GA aile.json'da yok")
# (d) süre geçerliliği (sonuclar/ek_sure_ozet.json; scripts/ek_sure_ozet.py, mühür dışı, değer basmaz)
so = oku_json("sonuclar/ek_sure_ozet.json")
SO_ALAN = {"kosum": "koşum (.done'lu, denetle)", "temiz": "temiz (süre bandı + termal geçerli)",
           "sure_tekrar_bant_ici": "süre tekrarı bant içi", "sure_tekrar_yine_disi": "süre tekrarı da bant dışı",
           "teknik_ariza_yerine_gecen": "teknik arıza, yerine-geçen rc = 0 koşumu var", "cozulmedi": "çözülmemiş sorun", "eksik": "eksik satır"}
for kuy, d in so["ozet"].items():
    for alan, ad in SO_ALAN.items():
        rec(f"EK-SURE-{kuy}-{alan}", f"EK süre geçerliliği: {ad}", kuy, "—", "—", d[alan], "koşum", "sonuclar/ek_sure_ozet.json",
            f"ozet.{kuy}.{alan}", "test", "deney-kaydi")
rec("EK-SURE-cozulmedi_toplam", "EK süre-özeti: çözülmemiş sorun (doğruluk İHLAL, eksik satır, tekrarsız süre sorunu dahil)", "6 EK kuyruğu",
    "—", "—", len(so["cozulmedi"]), "koşum", "sonuclar/ek_sure_ozet.json", "len(cozulmedi)", "test", "deney-kaydi")
OD = "orkestrasyon_durumu.md"
od575 = satir_oku(OD, 575)
if "doğruluk İHLAL 0" not in od575:
    raise SystemExit(f"EK kaynağı bulunamadı: {OD}:575")
rec("EK-SURE-dogruluk_ihlal", "EK doğruluk denetimi (denetle --dogruluk: sonlu, şans-üstü, tavan 0.816) İHLAL sayısı", "6 EK kuyruğu", "—", "—",
    0, "koşum", "sonuclar/ek_sure_ozet.json", f"cozulmedi = [] (ek_sure_ozet.py docstring (c): İHLAL → ÇÖZÜLMEDİ); {OD}:575 'doğruluk İHLAL 0'",
    "test", "deney-kaydi", kaynak_idler=["EK-SURE-cozulmedi_toplam"])
ZL = "runs/ek_zincir.log"
for no, kid, vad in [(80, "in32_200", "ImageNet32-200@500"), (51, "in32_50", "ImageNet32-50@500")]:
    l = satir_oku(ZL, no)
    mm = re.search(r"n=(\d+) medyan ([\d.]+) s / T ([\d.]+) = ([\d.]+)", l)
    if not mm:
        raise SystemExit(f"EK kaynağı bulunamadı: {ZL}:{no}")
    rec(f"EK-SURE-tekrar_medyan-{kid}", "süre tekrarı kuyruğu medyan eğitim süresi", f"ek-{kid.replace('_', '-')}-suretekrar", vad,
        f"T_94^{kid}", float(mm.group(2)), "s", ZL, f"satır {no}", "test", "deney-kaydi", n=int(mm.group(1)), T=float(mm.group(3)),
        oran_T=float(mm.group(4)))
l47 = satir_oku(ZL, 47)
mb = re.search(r"∉ \[([\d.]+), ([\d.]+)\]", l47)
if not mb:
    raise SystemExit(f"EK kaynağı bulunamadı: {ZL}:47")
rec("EK-SURE-bant-in32_200", "IN32-200 süre bandı (T_94^in32_200 ± %5)", "protokol", "ImageNet32-200@500", "T_94^in32_200",
    f"[{mb.group(1)}, {mb.group(2)}]", "s", ZL, "satır 47 (SURETEKRAR-URET ek-in32-200)", "test", "protokol",
    bant_alt=float(mb.group(1)), bant_ust=float(mb.group(2)))
AR = "runs/20261028-141637_R_FINAL_in32_200_T94h_s2009/.done"
ar = oku_json(AR)
rec("EK-SURE-ariza-R_s2009", "IN32-200 R s2009 teknik arıza (takılma, metrik yok); aynı satır/seed yeniden koşuldu "
    "(yerine-geçen runs/20261028-185058_R_FINAL_in32_200_T94h_s2009)", "R", "ImageNet32-200@500", "T_94^in32_200", ar["rc"], "rc", AR,
    "anahtar rc (sure_sn, metrics_var)", "test", "deney-kaydi", sure_sn=ar["sure_sn"], metrics_var=ar["metrics_var"])
# (e) GPU-sa (makale WS evidence/turetilmis/ek_deney_kaydi.csv; deney WS runs/*/config.json + .done; doğruluk okunmaz)
EKDK = MWS / "evidence" / "turetilmis" / "ek_deney_kaydi.csv"
if not EKDK.exists():
    raise SystemExit("evidence/turetilmis/ek_deney_kaydi.csv yok — önce evidence/scripts/ek_deney_kaydi.py koşulmalı")
EKDK_ID = {"EK kalibrasyon (val, doğruluk gizli)": "kal", "EK T_94^h B0 (test, seed 2000–2004)": "b0",
           "EK final (test; R/B2-akt 2000–2039, B0 2005–2039)": "final", "EK süre tekrarı (doğruluk kullanılmaz)": "suretekrar",
           "EK hız sondası (val, mühür dışı)": "sonda", "EK TOPLAM": "TOPLAM", "K6 deney kaydı kuyrukları (yeniden toplam)": "K6",
           "PROJE TOPLAMI (runs/ hepsi)": "PROJE"}
for j, r in enumerate(csv.DictReader(open(EKDK, encoding="utf-8")), start=2):
    if r["satir_turu"] == "kuyruk":
        continue
    kid = EKDK_ID.get(r["kategori"]) or ("disi-" + r["kuyruk"].strip("()"))
    for alan, birim in [("kosum_dizini", "koşum"), ("rc_degil0", "koşum"), ("done_yok", "koşum"), ("gpu_sa", "GPU-sa"),
                        ("gpu_sa_rc_degil0", "GPU-sa")]:
        rec(f"EK-KAYIT-{kid}-{alan}", f"deney kaydı: {alan}" + (" (rc≠0 koşumların duvar süresi)" if alan == "gpu_sa_rc_degil0" else ""),
            f"{r['kategori']} — {r['kuyruk']}", "—", "—", float(r[alan]) if "gpu_sa" in alan else int(r[alan]), birim,
            "evidence/turetilmis/ek_deney_kaydi.csv (makale WS)", f"satır {j}, sütun {alan}", "—", "deney-kaydi",
            ilk=r["ilk_baslangic"] or None, son=r["son_bitis"] or None,
            turetim="Σ runs/*/.done:sure_sn / 3600 (duvar; ısınma + değerlendirme dahil) — evidence/scripts/ek_deney_kaydi.py, "
                    "deney WS scripts/k6_deney_kaydi.py yöntemi",
            not_=("hız sondaları 04:02 ve 04:17'de iki zincirden EŞZAMANLI koştu (2 × rc=98, 900 s zaman aşımı): duvar toplamı o pencerede "
                  "örtüşür (deney WS orkestrasyon_durumu.md:567)" if kid in ("sonda", "TOPLAM", "PROJE") and alan.startswith("gpu_sa") else None))

# ───────────────────────── 16. Faz 5 tur 2 revizyonu — hakem T2-B2, T2-B3, T2-Ö2, T2-Ö3, T2-Ö6, T2-Ö7, T2-Ö8 ─────────────────────────
# Kaynaklar YALNIZ zaten üretilmiş çıktılar (yeni koşum yok, test yeniden hesaplanmaz, tahlil betiği koşulmaz):
#   runs/*/config.json (kuyruk, varyant, seed, baslangic) + runs/*/.done (rc; metrics.{egitim_sure_sn, sure_gecerli, adim, epoch, epoch_hyp,
#   flop_tahmini, n_egitim}) + runs/*/meta.json (hyp_etkin) — DOĞRULUK ALANLARI OKUNMAZ; sonuclar/r_hyp/ek/*.json; data manifestleri;
#   orkestrasyon_durumu.md; sonuclar/{k5,ek_in32}/aile.json p_t listeleri (Holm-15 yalnız p listesi üzerinde aritmetik).
T2 = "tur2"
EKKOL = {"R": ("R", "R_FINAL_in32_{k}_T94h", "R"), "B2akt": ("B2-aktarım", "B2_akt_FINAL_in32_{k}_T94h", "B2_aktarim"),
         "B0": ("B0", "B0_FINAL_in32_{k}_T94h", "B0")}
EKKUME = [("in32_50", "50"), ("in32_100n500", "100n500"), ("in32_200", "200")]
EKVAD = {"in32_50": "ImageNet32-50@500", "in32_100n500": "ImageNet32-100@500", "in32_200": "ImageNet32-200@500"}
EK_TUR = []
for d in sorted((WS / "runs").iterdir()):
    cj = d / "config.json"
    if not d.is_dir() or not cj.exists():
        continue
    c = json.loads(cj.read_text(encoding="utf-8"))
    k = c.get("kuyruk") or ""
    if not re.match(r"^ek-in32-(50|100n500|200)(-b0)?$", k):
        continue
    dn = d / ".done"
    j = json.loads(dn.read_text(encoding="utf-8")) if dn.exists() else None
    m = (j or {}).get("metrics") or {}
    EK_TUR.append({"run": d.name, "kuyruk": k, "varyant": c["varyant"], "seed": int(c["seed"]), "bas": c.get("baslangic"),
                   "rc": None if j is None else j.get("rc"), "sure": m.get("egitim_sure_sn"), "sg": m.get("sure_gecerli"),
                   "adim": m.get("adim"), "epoch": m.get("epoch"), "epoch_hyp": m.get("epoch_hyp"), "flop": m.get("flop_tahmini"),
                   "n_egitim": m.get("n_egitim")})
RUNS_KAYNAK = "runs/*/config.json (kuyruk, varyant, seed) + runs/*/.done (rc, metrics)"
KREC = {r["id"]: r for r in KAYIT}


def ek_kol(kisa, kk, kol):
    v = EKKOL[kol][1].format(k=kk)
    kuy = f"ek-in32-{kk}"
    s = [r for r in EK_TUR if r["varyant"] == v and r["rc"] == 0 and r["kuyruk"] in (kuy, kuy + "-b0")]
    assert sorted(r["seed"] for r in s) == list(range(2000, 2040)), (kisa, kol, len(s))
    return v, kuy, s


# (a) T2-B3: doğruluğu üreten orijinal koşumların kol medyan süreleri (süre tekrarları HARİÇ; B0 = -b0 kuyruğu 2000–2004 + ana 2005–2039)
ar_bitis = oku_json(AR)["bitis"]   # IN32-200 R s2009 takılmasının öldürülme anı (14:27:56) — süre profili sınırı (orkestrasyon_durumu.md:553)
od553 = satir_oku(OD, 553)
if not ("13:15–14:28 22 koşum medyan 123.51" in od553 and "93 koşum medyan 126.94" in od553 and "R 127.0 / B2 127.5 / B0 126.2" in od553):
    raise SystemExit(f"T2 kaynağı bulunamadı: {OD}:553")
import statistics as _st  # noqa: E402
for kisa, kk in EKKUME:
    T = KREC[f"EK-PROT-T94-{kisa}"]["deger"]
    alt_b, ust_b = T * 0.95, T * 1.05
    for kol in ("R", "B2akt", "B0"):
        v, kuy, s = ek_kol(kisa, kk, kol)
        su = [r["sure"] for r in s]
        med = _st.median(su)
        disi = sum(1 for x in su if not (alt_b <= x <= ust_b))
        ek = {}
        if kol == "B0":
            ana = [r["sure"] for r in s if r["kuyruk"] == kuy]
            ek.update(medyan_ana_kuyruk=_st.median(ana), n_ana_kuyruk=len(ana))
        if kisa == "in32_200":
            on = [r["sure"] for r in s if r["kuyruk"] == kuy and r["bas"] < ar_bitis]
            so_ = [r["sure"] for r in s if r["kuyruk"] == kuy and r["bas"] >= ar_bitis]
            ek.update(medyan_takilma_oncesi=_st.median(on), n_takilma_oncesi=len(on), medyan_takilma_sonrasi=_st.median(so_),
                      n_takilma_sonrasi=len(so_), takilma_siniri=ar_bitis)
        rec(f"EK-SURE-kol_medyan-{kisa}-{kol}", "doğruluğu üreten orijinal koşumların medyan eğitim süresi (CUDA-event; süre tekrarları hariç)",
            EKKOL[kol][0], EKVAD[kisa], f"T_94^{kisa}", med, "s", RUNS_KAYNAK,
            f"metrics.egitim_sure_sn; config.kuyruk ∈ {{{kuy}, {kuy}-b0}}, varyant {v}, .done rc = 0, seed 2000–2039", "test", "deney-kaydi",
            n=len(su), T=T, oran_T=med / T, bant_alt=alt_b, bant_ust=ust_b, bant_icinde=alt_b <= med <= ust_b, ilk_olcum_bant_disi=disi,
            kaynak_idler=[f"EK-PROT-T94-{kisa}"],
            uyari=(None if alt_b <= med <= ust_b else
                   "Kol medyanı ±%5 bandının ÜSTÜNDE: 'kol medyanı bant içinde' koşulu doğruluğun alındığı orijinal koşumlarda sağlanmadı "
                   "(yük/firmware kaynaklı yavaşlama; termal geçerli). Adım sayısı Φ_T ile koşumdan önce sabit, kollar serpiştirilmiş → "
                   "FLOP ve doğruluk karşılaştırması etkilenmez; bant yalnız süre tekrarında sağlandı (EK-SURE-tekrar_medyan-in32_200)."),
            not_=("hakemin '127.0 / 127.5 / 126.2' değerleri takılma (14:28) SONRASI 31'er koşumun kol medyanıdır (orkestrasyon_durumu.md:553; "
                  "medyan_takilma_sonrasi alanı); tam kol medyanı bu kaydın değeridir" if kisa == "in32_200" else None), **ek)
    # kuyruk düzeyi: ilk ölçümde bant dışı (doğrudan sayım) = ek_sure_ozet.json (tekrar_bant_ici + yine_disi)
    kuy = f"ek-in32-{kk}"
    sel = [r for r in EK_TUR if r["kuyruk"] == kuy and r["rc"] == 0]
    disi = sum(1 for r in sel if not (alt_b <= r["sure"] <= ust_b))
    oz = so["ozet"][kuy]
    assert disi == oz["sure_tekrar_bant_ici"] + oz["sure_tekrar_yine_disi"], (kuy, disi)
    gecerli = oz["kosum"] - oz["teknik_ariza_yerine_gecen"]
    assert gecerli == len(sel) == 115, (kuy, gecerli, len(sel))
    rec(f"EK-SURE-ilk_olcum_bant_disi-{kuy}", "ilk ölçümde ±%5 bandı dışında kalan final koşum (yeniden ölçüldü)", kuy, EKVAD[kisa],
        f"T_94^{kisa}", disi, "koşum", "sonuclar/ek_sure_ozet.json", f"ozet.{kuy}.sure_tekrar_bant_ici + sure_tekrar_yine_disi "
        f"(= runs/*/.done egitim_sure_sn doğrudan sayımı ∉ [{alt_b:.3f}, {ust_b:.3f}])", "test", "deney-kaydi", toplam=gecerli,
        kaynak_idler=[f"EK-SURE-{kuy}-sure_tekrar_bant_ici", f"EK-SURE-{kuy}-sure_tekrar_yine_disi"])
    rec(f"EK-SURE-ilk_olcum_bant_ici_orani-{kuy}", "ilk ölçümde bant içi final koşum oranı = temiz / (koşum − yerine-geçenli teknik arıza)", kuy,
        EKVAD[kisa], f"T_94^{kisa}", oz["temiz"] / gecerli * 100, "%", "sonuclar/ek_sure_ozet.json",
        f"ozet.{kuy}.temiz / (kosum − teknik_ariza_yerine_gecen) = {oz['temiz']}/{gecerli}", "test", "deney-kaydi",
        pay=oz["temiz"], payda=gecerli, kaynak_idler=[f"EK-SURE-{kuy}-temiz", f"EK-SURE-{kuy}-kosum", f"EK-SURE-{kuy}-teknik_ariza_yerine_gecen"],
        turetim="temiz/(kosum − teknik_ariza_yerine_gecen) × 100")
    sg = [r for r in EK_TUR if r["kuyruk"] in (kuy, kuy + "-b0") and r["rc"] == 0]
    rec(f"EK-SURE-sure_gecerli_orani-{kisa}", "EK §6 ikincil: sure_gecerli = 1 (termal + GPU tekil) olan final koşum oranı", "3 kol", EKVAD[kisa],
        f"T_94^{kisa}", sum(1 for r in sg if r["sg"] == 1) / len(sg) * 100, "%", RUNS_KAYNAK,
        f"metrics.sure_gecerli; config.kuyruk ∈ {{{kuy}, {kuy}-b0}}, rc = 0", "test", "deney-kaydi", n=len(sg),
        not_="sure_gecerli termal/GPU-tekillik bayrağıdır; ±%5 süre bandından ayrıdır (bant: EK-SURE-ilk_olcum_bant_disi-*)")
rec("EK-SURE-iki_kez_bant_disi_toplam", "süre ölçümü iki kez bant dışı kalan EK final koşumu (doğruluk orijinal koşumdan)", "EK final", "—", "—",
    so["ozet"]["ek-in32-50"]["sure_tekrar_yine_disi"] + so["ozet"]["ek-in32-200"]["sure_tekrar_yine_disi"], "koşum", "sonuclar/ek_sure_ozet.json",
    "ozet.ek-in32-50.sure_tekrar_yine_disi + ozet.ek-in32-200.sure_tekrar_yine_disi", "test", "deney-kaydi",
    IN32_50=so["ozet"]["ek-in32-50"]["sure_tekrar_yine_disi"], IN32_200=so["ozet"]["ek-in32-200"]["sure_tekrar_yine_disi"],
    kaynak_idler=["EK-SURE-ek-in32-50-sure_tekrar_yine_disi", "EK-SURE-ek-in32-200-sure_tekrar_yine_disi"])
rec("EK-SURE-donem_medyan-in32_200", "IN32-200 final kuyruğu medyan eğitim süresi, takılma (14:28) öncesi / sonrası — üç kol birlikte",
    "ek-in32-200", "ImageNet32-200@500", "T_94^in32_200",
    _st.median([r["sure"] for r in EK_TUR if r["kuyruk"] == "ek-in32-200" and r["rc"] == 0 and r["bas"] >= ar_bitis]), "s", RUNS_KAYNAK,
    f"config.kuyruk = ek-in32-200, rc = 0, baslangic ≥ {ar_bitis} (sonrası); = {OD}:553", "test", "deney-kaydi",
    medyan_oncesi=_st.median([r["sure"] for r in EK_TUR if r["kuyruk"] == "ek-in32-200" and r["rc"] == 0 and r["bas"] < ar_bitis]),
    n_oncesi=sum(1 for r in EK_TUR if r["kuyruk"] == "ek-in32-200" and r["rc"] == 0 and r["bas"] < ar_bitis),
    n_sonrasi=sum(1 for r in EK_TUR if r["kuyruk"] == "ek-in32-200" and r["rc"] == 0 and r["bas"] >= ar_bitis),
    not_="neden (orkestrasyon_durumu.md:547, 553–554, 556): takılma + nvlddmkm 153 sonrası, masaüstü yükü (Spotify/WhatsApp dGPU), "
         "yeniden başlatma sonrası firmware kısıtı (Kernel-Processor-Power 37); termal NORMAL")
# arızalar: IN32-100@500 oturum kapanması; IN32-200 R s2009 takılmasının yerine-geçen koşumu
od540, od542 = satir_oku(OD, 540), satir_oku(OD, 542)
if not ("03:16:34" in od540 and "kuyruk 56/115" in od540 and "R s2020 yarıda" in od540 and "aynı satır/seed ile yeniden koşum (EK §8)" in od540
        and "59 satır = 20 R + 20 B2akt + 19 B0" in od542):
    raise SystemExit(f"T2 kaynağı bulunamadı: {OD}:540/542")
k100 = [r for r in EK_TUR if r["kuyruk"] == "ek-in32-100n500"]
kesinti = "2026-10-28T03:16:34"
on_k = sum(1 for r in k100 if r["rc"] == 0 and r["bas"] < kesinti)
son_k = sum(1 for r in k100 if r["rc"] == 0 and r["bas"] >= kesinti)
kesik = [r["run"] for r in k100 if r["rc"] is None]
devam_n = len((WS / "kuyruk/ek-in32-100n500-devam.jsonl").read_text(encoding="utf-8").strip().splitlines())
assert (on_k, son_k, len(kesik), devam_n) == (56, 59, 1, 59), (on_k, son_k, kesik, devam_n)
rec("EK-ARIZA-in32_100n500-oturum", "IN32-100@500 final kuyruğu: Windows oturum kapanması + uyku (03:16:34) kuyruğu kesti — kesintiden önce biten koşum",
    "ek-in32-100n500", "ImageNet32-100@500", "T_94^in32_100n500", on_k, "koşum", OD,
    "satır 540 (kesinti, 56/115) ve 542 (devam: 59 satır, aynı seed/satır); runs/*/config.json + .done ile doğrulandı", "test", "deney-kaydi",
    toplam_satir=115, kesik_dizin=kesik, kesik_dizin_not=".done/metrics yok → hiçbir sayımda yok; doğruluk üretilmedi/okunmadı",
    devam_satir=devam_n, devam_kayit="kuyruk/ek-in32-100n500-devam.jsonl (orijinal kuyruk adı ve komutla, scripts/ek_devam_kos.py, mühür dışı)",
    devam_sonrasi_rc0=son_k, karar_etkisi="yok (teknik arıza; EK §8 aynı satır/seed yeniden)")
yer = "runs/20261028-185058_R_FINAL_in32_200_T94h_s2009/.done"
yj = oku_json(yer)
assert yj["rc"] == 0 and "127.69" in od553
rec("EK-ARIZA-in32_200-R_s2009-yerine", "IN32-200 R s2009 takılmasının (rc = 95) yerine-geçen koşumu: eğitim süresi", "R", "ImageNet32-200@500",
    "T_94^in32_200", yj["metrics"]["egitim_sure_sn"], "s", yer, "metrics.egitim_sure_sn (rc 0)", "test", "deney-kaydi",
    kaynak_idler=["EK-SURE-ariza-R_s2009"], takilma=f"{OD}:547 (14:17:45'te adım 585'te takıldı; 600 s ilerleme yok kuralı)",
    not_="bant üstü (> 125.764 s) → 71'lik süre tekrarı kuyruğuna girdi")

# (b) T2-Ö2: gerçekleşen optimizasyon adım sayısı (EK) + CIFAR-100 ½T/T/2T (flop_ozet.csv adim_ort)
for kisa, kk in EKKUME:
    for kol in ("R", "B2akt", "B0"):
        v, kuy, s = ek_kol(kisa, kk, kol)
        ad, ep, eh, ne = ({r[a] for r in s} for a in ("adim", "epoch", "epoch_hyp", "n_egitim"))
        assert len(ad) == 1 and len(ep) == 1 and len(eh) == 1 and len(ne) == 1, (kisa, kol, ad, ep)
        rec(f"EK-ADIM-{kisa}-{kol}", "gerçekleşen optimizasyon adım sayısı (40 koşumda sabit)", EKKOL[kol][0], EKVAD[kisa], f"T_94^{kisa}",
            ad.pop(), "adım", RUNS_KAYNAK, f"metrics.adim; config.kuyruk ∈ {{{kuy}, {kuy}-b0}}, varyant {v}, rc = 0 (40 koşum)", "test",
            "on-kayitli-ikincil", epoch=ep.pop(), epoch_hyp=eh.pop(), n_egitim=ne.pop(), n=len(s),
            not_="EK §6 ikincil 'epoch/adım'; epoch = örnek geçişi / n_eğitim")
for j, f in enumerate(flop):
    if f["veri"] != "cifar100" or f["kol"] not in ("R", "B2", "B0") or f["G_etiket"] not in ("½T_94", "T_94", "2T_94"):
        continue
    gid = G_AD[f["G_etiket"]]
    rec(f"EK-ADIM-c100_{gid}-{f['kol']}", "gerçekleşen optimizasyon adım sayısı (CIFAR-100; kıyas için)", f["kol"], "CIFAR-100", f["G_etiket"],
        int(float(f["adim_ort"])), "adım", "sonuclar/k6/flop_ozet.csv", f"satır {j + 2}, sütun adim_ort", "test", "protokol",
        epoch=float(f["epoch_ort"]), kaynak_idler=[f"EPOCH-{KOL_ID[f['varyant']]}"])
KREC = {r["id"]: r for r in KAYIT}
for a, b in [("EK-ADIM-in32_50-R", "EK-ADIM-c100_G05-R"), ("EK-ADIM-in32_100n500-R", "EK-ADIM-c100_G1-R"), ("EK-ADIM-in32_200-R", "EK-ADIM-c100_G2-R")]:
    rec(f"DER-adim_orani-{a[8:]}-vs-{b[8:]}", "adım sayısı oranı (EK kümesi R / CIFAR-100 R)", "R", f"{KREC[a]['veri_seti']} vs CIFAR-100",
        f"{KREC[a]['butce']} vs {KREC[b]['butce']}", KREC[a]["deger"] / KREC[b]["deger"], "×", "evidence.json (türetilmiş)", f"{a} / {b}", "test",
        "post-hoc-betimsel", kaynak_idler=[a, b], turetim=f"{KREC[a]['deger']} / {KREC[b]['deger']}")

# (c) T2-Ö3: EK konfigürasyonları (meta.json hyp_etkin; 40 koşumda tekil), R kural çıktıları (r_hyp/ek), hücreler, geri çekilme, FLOP
b2d = oku_json("sonuclar/b2/c100_T94/dondurulmus.json")["params"]
s76 = satir_oku(EKON, 76)
assert "1×1024 | 1×1024 | 1×1024" in s76
geri_n = 0
for kisa, kk in EKKUME:
    rp_yol = f"sonuclar/r_hyp/ek/R_in32_{kk}_params.json"
    rp = oku_json(rp_yol)
    for kol in ("R", "B2akt", "B0"):
        v, kuy, s = ek_kol(kisa, kk, kol)
        he = set()
        for r in s:
            mt = json.loads((WS / "runs" / r["run"] / "meta.json").read_text(encoding="utf-8"))["hyp_etkin"]
            he.add(json.dumps(mt, sort_keys=True))
        assert len(he) == 1, (kisa, kol, len(he))
        h = json.loads(he.pop())
        o, wd = h["opt"], h["net"]["widths"]
        g = wd["block2"] / 256.0
        assert abs(wd["block1"] - 64 * g) < 1e-9 and abs(wd["block3"] - 256 * g) < 1e-9
        kad = EKKOL[kol][2]
        konum = f"meta.json hyp_etkin (40 koşumda tekil; varyant {v})"
        par = [("lr", o["lr"]), ("batch_size", o["batch_size"]), ("genislik_carpani", g), ("train_epochs", o["train_epochs"]),
               ("momentum", o["momentum"]), ("weight_decay", o["weight_decay"]), ("label_smoothing", o["label_smoothing"])]
        if o.get("head_lr_mult") is not None:
            par += [("head_lr_mult", o["head_lr_mult"]), ("head_lr_mutlak", o["lr"] * o["head_lr_mult"])]
        for p_, dv in par:
            rec(f"KONF-{p_}-{kad}_in32_{kk}", f"yapılandırma: {p_} (EK, fiilen koşan)", kad, EKVAD[kisa], f"T_94^{kisa}", dv, "",
                "runs/*/meta.json", konum + ("; head_lr_mutlak = lr × head_lr_mult" if p_ == "head_lr_mutlak" else ""), "test", "protokol",
                n=len(s))
        if kol == "R":
            ps = rp["psi"]
            assert abs(ps["lr"] - o["lr"]) < 1e-9 and abs(ps["m"] - o["head_lr_mult"]) < 1e-9 and ps["batch_size"] == o["batch_size"]
            assert abs(ps["head_lr_mutlak"] - o["lr"] * o["head_lr_mult"]) < 1e-6
            for p_, dv in [("m_literal", ps["m_literal"]), ("koruma_bagladi", ps["koruma_bagladi"]),
                           ("geri_cekilme", "yok" if rp["uygunluk"]["geri_cekilme"] is None else json.dumps(rp["uygunluk"]["geri_cekilme"]))]:
                rec(f"KONF-{p_}-R_in32_{kk}", f"R kural çıktısı: {p_} (Ψ_K; Ş1 koruması / bellek geri çekilmesi)", "R", EKVAD[kisa],
                    f"T_94^{kisa}", dv, "", rp_yol, {"m_literal": "psi.m_literal", "koruma_bagladi": "psi.koruma_bagladi",
                                                      "geri_cekilme": "uygunluk.geri_cekilme"}[p_], "—", "protokol")
            ist_h = (rp["uygunluk"]["istenen"]["genislik_carpani"], rp["uygunluk"]["istenen"]["batch_size"])
        elif kol == "B2akt":
            ist_h = (b2d["genislik_carpani"], b2d["batch_size"])
        else:
            ist_h = (1.0, 1024)
        geri = (g, o["batch_size"]) != ist_h
        geri_n += int(geri)
        rec(f"HUCRE-{kad}-{EKVAD[kisa]}-Th", "etkin mimari hücre (genişlik çarpanı × batch)", kad, EKVAD[kisa], f"T_94^{kisa}",
            f"{g:g}×{o['batch_size']}", "", "runs/*/meta.json", konum + " (net.widths.block2/256, opt.batch_size)", "test", "protokol",
            genislik=g, batch=o["batch_size"], istenen=f"{ist_h[0]:g}×{ist_h[1]}", geri_cekilme=geri,
            istenen_kaynak={"R": f"{rp_yol}:uygunluk.istenen", "B2akt": "sonuclar/b2/c100_T94/dondurulmus.json:params",
                            "B0": f"{EKON}:76 (B0 1×1024)"}[kol])
        fl_ = [r["flop"] for r in s]
        rec(f"EK-FLOP-{kisa}-{kol}", "eğitim+TTA FLOP tahmini, koşum ortalaması (matmul/conv)", EKKOL[kol][0], EKVAD[kisa], f"T_94^{kisa}",
            sum(fl_) / len(fl_) / 1e15, "PFLOP", RUNS_KAYNAK, f"metrics.flop_tahmini; varyant {v}, rc = 0 (40 koşum)", "test",
            "on-kayitli-ikincil", n=len(fl_), flop_std=float(np.std(fl_)), not_="EK §6 ikincil 'süre/FLOP eşleşmesi'; k6_flop_ozet.py ile aynı alan")
    KREC = {r["id"]: r for r in KAYIT}
    fR = KREC[f"EK-FLOP-{kisa}-R"]["deger"]
    for kol in ("B2akt", "B0"):
        rec(f"EK-FLOP-oran_R_{kol}-{kisa}", f"FLOP oranı R / {EKKOL[kol][0]}", f"R / {EKKOL[kol][0]}", EKVAD[kisa], f"T_94^{kisa}",
            fR / KREC[f"EK-FLOP-{kisa}-{kol}"]["deger"], "×", "evidence.json (türetilmiş)", f"EK-FLOP-{kisa}-R / EK-FLOP-{kisa}-{kol}", "test",
            "on-kayitli-ikincil", kaynak_idler=[f"EK-FLOP-{kisa}-R", f"EK-FLOP-{kisa}-{kol}"])
rec("EK-GERI_CEKILME-sayisi", "EK §6 ikincil: bellek geri çekilmesi olan kol × küme hücresi (istenen ≠ etkin)", "3 kol × 3 küme", "ImageNet32 (K-taraması)",
    "T_94^h", geri_n, "hücre", "runs/*/meta.json + sonuclar/r_hyp/ek/*.json", "HUCRE-*-ImageNet32-*@500-Th.geri_cekilme", "test", "protokol",
    toplam=9, not_="ana IN32-100'de (n_c ≈ 1217) R ve B2-aktarım 0.75×512'ye çekilmişti (HUCRE-R-ImageNet32-100-Th); EK'te istenen hücreler uygun")
rec("EK-KEGIM-log_tabani", "EK-KEGIM-* eğimlerinin log tabanı: doğal logaritma (ln; np.log)", "protokol", "ImageNet32 (K-taraması)", "—", "ln", "",
    "scripts/ek_tahlil_in32.py", "satır 113 (x = np.log([K_DEGER[k] for k in VERI]))", "—", "protokol", kaynak_idler=["EK-KEGIM-R-B0", "EK-KEGIM-R-B2akt"],
    not_="birim pp / ln K: K iki katına çıkınca beklenen değişim = eğim × ln 2")
assert "x = np.log([K_DEGER[k] for k in VERI])" in satir_oku("scripts/ek_tahlil_in32.py", 113)

# (d) T2-Ö6 / T2-K7: eğitim–test çakışması ve küme boyutları
EKDM = "data/EK-data_manifest-in32.md"
for no, kisa, anahtar in [(11, "in32_50", "imagenet32_50"), (12, "in32_100n500", "imagenet32_100_n500"), (13, "in32_200", "imagenet32_200")]:
    h = [x.strip() for x in satir_oku(EKDM, no).strip().strip("|").split("|")]
    assert h[0] == anahtar, (no, h[0])
    K_, ntr_t, ntr_pt, nsp, nval, ntest, ncs, cmc, tiny = int(h[1]), int(h[2]), int(h[3]), int(h[4]), int(h[5]), int(h[6]), float(h[7]), int(h[8]), int(h[9])
    for alan, dv, b in [("K", K_, "sınıf"), ("train_split", nsp, "görüntü"), ("val", nval, "görüntü"), ("test", ntest, "görüntü"),
                        ("nc_split", ncs, "görüntü/sınıf"), ("val_sinif_basi", nval / K_, "görüntü/sınıf"), ("test_sinif_basi", ntest / K_, "görüntü/sınıf"),
                        ("tiny_ortak_sinif", tiny, "sınıf"), ("cmc100_ortak_sinif", cmc, "sınıf")]:
        prot(f"veri-EK-{kisa}-{alan}", f"EK veri bölmesi: {alan}", dv, b, EKDM, f"satır {no} (özet tablosu, {anahtar})", veri=EKVAD[kisa],
             not_=("türetilmiş: sütun / K" if alan.endswith("sinif_basi") else None))
l15, l30 = satir_oku(EKDM, 15), satir_oku(EKON, 30)
assert "bayt-özdeş mi: True" in l15 and "sınıf başına 550'lik seed'li alt kümesidir" in l30
prot("veri-EK-in32_100n500-test_ana_ile_ayni", "IN32-100@500 test kümesi = ana IN32-100 test kümesi (bayt-özdeş test.pt)", True, "", EKDM, "satır 15",
     veri="ImageNet32-100@500", not_=f"eğitim kümesi ana IN32-100 eğitim havuzunun sınıf başına 550'lik seed'li alt kümesi ({EKON}:30)")
DMM = "data/data_manifest.md"
SIZ = [("in32_50", EKDM, 51, 52, "ek"), ("in32_100n500", EKDM, 63, 64, "ek"), ("in32_200", EKDM, 75, 76, "ek"),
       ("Tiny-ImageNet32", DMM, 68, 69, "ana"), ("ImageNet32-100", DMM, 81, 82, "ana"), ("CIFAR-100", DMM, 45, 46, "ana")]
for vk, dosya, lb, ld, tur in SIZ:
    sb, sd = satir_oku(dosya, lb), satir_oku(dosya, ld)
    if tur == "ek":
        mb_ = re.search(r"bayt-özdeş train∩test: (\d+) test örneği", sb)
        md_ = re.search(r"dHash-64 test→train: .*?<= 4: (\d+)", sd)
        mo_ = re.search(r"birincil ≤4 oranı ([\d.]+)", sd)
        ntest = KREC.get(f"PROT-veri-EK-{vk}-test") or next(r for r in KAYIT if r["id"] == f"PROT-veri-EK-{vk}-test")
        ntest = ntest["deger"]
        vad = EKVAD[vk]
    else:
        mb_ = re.search(r"train∩test bayt-özdeş \(32×32×3 sha256\): \*\*(\d+)\*\* test örneği", sb)
        md_ = re.search(r"test→train en yakın: .*?<= 4: (\d+)", sd)
        mo_ = None
        ntest = next(r for r in KAYIT if r["id"] == f"PROT-veri-{vk}-test")["deger"]
        vad = vk
    if not (mb_ and md_):
        raise SystemExit(f"VERI-sizinti kaynağı bulunamadı: {dosya}:{lb}/{ld}")
    bo, dh = int(mb_.group(1)), int(md_.group(1))
    oran = dh / ntest
    if mo_:
        assert abs(float(mo_.group(1)) - round(oran, 4)) < 1e-9, (vk, oran, mo_.group(1))
    rec(f"VERI-sizinti-{vk}-bayt_ozdes", "eğitim–test bayt-özdeş çakışma (32×32×3 sha256; test örneği sayısı)", "veri denetimi", vad, "—", bo, "görüntü",
        dosya, f"satır {lb}", "test", "protokol", n_test=ntest, oran=bo / ntest * 100)
    rec(f"VERI-sizinti-{vk}-dhash4", "eğitim–test yakın kopya: dHash-64 Hamming ≤ 4 (test→train en yakın; test örneği sayısı)", "veri denetimi", vad,
        "—", dh, "görüntü", dosya, f"satır {ld}", "test", "protokol", n_test=ntest,
        not_="dHash 32×32'de kaba gösterge (CIFAR-100'de ciFAIR'e göre kesinlik ≈ 0.37; data_manifest.md:111) — betimsel")
    rec(f"VERI-sizinti-{vk}-dhash4_oran", "eğitim–test yakın kopya oranı: dHash ≤ 4 / test boyutu", "veri denetimi", vad, "—", oran * 100, "%",
        dosya, f"satır {ld}" + (" (birincil ≤4 oranı)" if mo_ else "; payda PROT-veri-*-test"), "test", "protokol", n_test=ntest,
        kaynak_idler=[f"VERI-sizinti-{vk}-dhash4"], turetim="dhash4 / n_test × 100")
s66 = satir_oku(DMM, 66)
mt_ = re.search(r"train_split (\d+) \((\d+)/sınıf\)", s66)
if not mt_:
    raise SystemExit(f"PROT kaynağı bulunamadı: {DMM}:66")
prot("veri-Tiny-ImageNet32-nc_split", "Tiny-ImageNet32 eğitim bölmesinde sınıf başına görüntü (n_c, split sonrası)", int(mt_.group(2)), "görüntü/sınıf",
     DMM, "satır 66", veri="Tiny-ImageNet32", train_split=int(mt_.group(1)),
     not_="PROT-veri-Tiny-ImageNet32-nc_* (500) resmî train'dedir (split öncesi); eğitimde kullanılan n_c = 450")
_sp = next(r for r in KAYIT if r["id"] == "PROT-veri-ImageNet32-100-train_split")["deger"]
prot("veri-ImageNet32-100-nc_split_ort", "ImageNet32-100 eğitim bölmesinde ortalama sınıf başına görüntü (≈ n_c)", _sp / 100, "görüntü/sınıf", DMM,
     "satır 17 (train_split / K)", veri="ImageNet32-100", kaynak_idler=["PROT-veri-ImageNet32-100-train_split", "PROT-veri-ImageNet32-100-K"],
     turetim="train_split / K (sınıflar dengesiz: min 754, maks 1300 resmî train'de)")

# (e) T2-Ö7: birleşik Holm-15 duyarlılığı (ana 9 + EK 6 ham p_t; aynı karar kuralı istatistik.karar; yalnız p listesi aritmetiği)
p15 = {s["id"]: s for s in aile["satirlar"]}
p15.update({s["id"]: s for s in eka["birincil"]})
assert len(p15) == 15
h15 = ist.holm({i: s["p_t"] for i, s in p15.items()})
degisen = []
for i, s in p15.items():
    k15 = ist.karar(s["ortalama_fark"], h15[i]["p_holm"], s["ga_alt"], s["delta"])
    if k15 != s["karar"]:
        degisen.append(i)
    ana_mi = i.startswith("H_P")
    rec(f"EK-HOLM15-{i}", "birleşik Holm-15 düzeltilmiş p (ana Holm-9 + EK Holm-6 ham p_t; duyarlılık)", "aile", "—", "—", h15[i]["p_holm"], "",
        "sonuclar/k5/aile.json" if ana_mi else EKA, f"{'satirlar' if ana_mi else 'birincil'}[id {i}].p_t → istatistik.holm (15 test)", "test",
        "post-hoc-betimsel", p_t=s["p_t"], p_holm_orijinal=s["p_holm"], aile_orijinal="Holm-9" if ana_mi else "Holm-6",
        karar_orijinal=s["karar"], karar_holm15=k15, karar_degisti=k15 != s["karar"],
        kaynak_idler=[f"AILE-{i}" if ana_mi else f"EK-AILE-{i}"],
        turetim="istatistik.holm (adım-aşağı) 15 ham p_t üzerinde; istatistik.karar(ort, p_holm15, GA alt, δ_test) — test verisine dokunulmadı")
rec("EK-HOLM15-karar_degisen_sayisi", "birleşik Holm-15'te kararı değişen test sayısı", "aile", "—", "—", len(degisen), "test", "sonuclar/k5/aile.json + " + EKA,
    "15 satır (EK-HOLM15-H_*)", "test", "post-hoc-betimsel", degisen=degisen,
    dogrulanan_holm15=sum(1 for r in KAYIT if r["id"].startswith("EK-HOLM15-H_") and r["karar_holm15"] == "DOGRULANDI"),
    en_buyuk_p_holm15_dogrulanan=max(r["deger"] for r in KAYIT if r["id"].startswith("EK-HOLM15-H_") and r["karar_holm15"] == "DOGRULANDI"))

# (f) T2-Ö8 / T2-B2: EK mühür kimliği, ilk koşum, beyanlar, tasarım evrimi, sınıf permütasyon seed'i
EKM = "sonuclar/muhur/EK-MUHUR-IN32.json"
ekm = oku_json(EKM)
i_on = next(i for i, x in enumerate(ekm["dosyalar"]) if x["yol"] == EKON)
assert ekm["durum"] == "MUHURLENDI" and ekm["on_kayit"] == EKON
prot("ek_muhur_sha256", "EK ön-kayıt (EK-ONKAYIT-IN32-200.md) mühürlü sha256", ekm["dosyalar"][i_on]["sha256"], "", EKM, f"dosyalar[{i_on}].sha256",
     dosya_sayisi=len(ekm["dosyalar"]))
prot("ek_muhur_zaman", "EK mühür zamanı", ekm["zaman"], "", EKM, "zaman")
ilk = KREC["EK-KAYIT-kal-kosum_dizini"]["ilk"]
prot("ek_ilk_kosum", "ilk EK koşumunun başlangıcı (ek-in32-50-kal)", ilk, "", "evidence/turetilmis/ek_deney_kaydi.csv (makale WS)",
     "satır 5, sütun ilk_baslangic (= EK-KAYIT-kal-kosum_dizini.ilk)", kaynak_idler=["EK-KAYIT-kal-kosum_dizini"])
prot("ek_muhur_ilk_kosum_farki", "EK mühür → ilk EK koşumu arası", (datetime.fromisoformat(ilk) - datetime.fromisoformat(ekm["zaman"])).total_seconds(), "s",
     EKM, "zaman; ek_deney_kaydi.csv ilk_baslangic", kaynak_idler=["PROT-ek_muhur_zaman", "PROT-ek_ilk_kosum"], turetim="ilk − zaman")
assert "TASLAK, MÜHÜRSÜZ" in satir_oku(EKON, 1)
prot("ek_onkayit_baslik", "EK ön-kayıt dosyasının başlık satırı mühürden önce yazıldığı hâliyle 'TASLAK, MÜHÜRSÜZ' der (dosya mühürlüdür; değiştirilmez)",
     "TASLAK, MÜHÜRSÜZ (başlık) / MUHURLENDI (EK-MUHUR-IN32.json)", "", EKON, "satır 1; sonuclar/muhur/EK-MUHUR-IN32.json:durum",
     not_="ek materyalde mühür dosyasıyla birlikte okunmalı (hakem T2-Ö8)")
l19, l24, l26 = satir_oku(EKON, 19), satir_oku(EKON, 24), satir_oku(EKON, 26)
assert "ana mühürden (2026-10-25T08:07:10) SONRA" in l19 and "K5 test sonuçları" in satir_oku(EKON, 19) + satir_oku(EKON, 20)
assert "Bilinen sonuçların tasarıma etkisi" in l24 and "n_c = 450" in l26 and "beyan edilir" in satir_oku(EKON, 27)
prot("ek_zamanlama_beyani", "EK ön-kayıt ana mühürden ve K5 test sonuçlarından SONRA, ilk EK koşumundan ÖNCE yazıldı/mühürlendi",
     "ana mühür sonrası + K5 test sonrası; ilk EK koşumundan önce mühür", "", EKON, "satır 19–23 (§0 Zamanlama)",
     kaynak_idler=["PROT-ek_muhur_zaman", "PROT-ek_ilk_kosum"])
prot("ek_bilinen_sonuclar_beyani", "EK §0 zorunlu beyan: n_c = 500'ün Tiny'nin n_c = 450'sine yakın olduğu ve R'nin K5'te Tiny'de güçlü, IN32-100'de "
     "(n_c ≈ 1217) zayıf çıktığı yazım sırasında biliniyordu; n_c doğruluktan değil 6 GB bellek kuralından mekanik çıktı",
     "beyan (metin)", "", EKON, "satır 24–27 (§0); bellek kuralı satır 54–57 (§1.2)",
     kaynak_idler=["PROT-veri-Tiny-ImageNet32-nc_split", "PROT-veri-ImageNet32-100-nc_split_ort"])
assert "≤ **0.85·kart**" in satir_oku(EKON, 56) and "500 → 0.81 ✓" in satir_oku(EKON, 56)
o525, o526, o531, o528 = satir_oku(OD, 525), satir_oku(OD, 526), satir_oku(OD, 531), satir_oku(OD, 528)
assert "Holm-2" in o525 and "Holm-4" in o526 and "n_c ≈ 1281" in o526 and "Holm-6" in o531 and "n_c = 500" in o531 and "GERÇEK SAAT" in o528
prot("ek_tasarim_evrimi", "EK tasarım evrimi (hepsi K5 test sonrası, EK mühründen önce): tek hedef IN32-200, Holm-2 → IN32-50/100/200 K-taraması "
     "n_c ≈ 1281, Holm-4 → şef kararı (C) sabit n_c = 500, Holm-6", "Holm-2 → Holm-4 → Holm-6", "", OD,
     "satır 525 (Holm-2), 526 (Holm-4, n_c ≈ 1281), 531 (karar C, n_c = 500, Holm-6); satır 528: 525–527 saat damgaları tahminiydi (gerçek ≈ 13:00–13:38)",
     kaynak_idler=["PROT-ek_muhur_zaman"])
prot("ek_sinif_perm_seed", "EK sınıf seçimi permütasyon seed'i (numpy default_rng(·).permutation(900), CMC-100 dışı havuz)",
     satirdan(EKON, 38, r"default_rng\((\d+)\)\.permutation\(900\)", int), "", EKON, "satır 38 (§1.1); = data/EK-data_manifest-in32.md:45",
     not_="IN32-200 = havuz[perm[:200]], IN32-50 = havuz[perm[200:250]]; aynı seed alt-örnekleme SeedSequence'inde (spawn_key = K)")

# ───────────────────────── yaz ─────────────────────────
meta = {
    "donanim": "NVIDIA RTX 4050 Laptop 6141 MB, sürücü 617.42, turbo kapalı/Dengeli güç; torch 2.11.0+cu128, Python 3.11.17, cuDNN 91900",
    "tarih": "K3 2026-10-18 → K5 final 2026-10-27; test kilidi açılışı 2026-10-25T22:32:06+03:00 (bir kez); EK ön-kayıt (IN32 K-taraması) "
              "mühür 2026-10-27 20:44 → koşumlar 10-27 20:45–10-29 11:58 → EK tahlil 2026-10-29 12:01 (bir kez)",
    "tekrar_sayisi": "n = 40 (CIFAR-100 1000–1039; hedef 2000–2039; EK hedefler 2000–2039); H_P5 kolları n_uç = 69; ablasyon n = 10; betimsel n = 5",
    "kosul": "eşit süre bütçesi (CUDA-event, ±%5 bant, termal geçerlilik); val/test ayrımı; mühürlü ön-kayıt (sha 137b949c…), tek Holm ailesi (9); "
             "EK: ayrı mühürlü ön-kayıt (hipotezler/EK-ONKAYIT-IN32-200.md), ayrı tek Holm ailesi (6), n_c = 500",
    "deney_ws": str(WS),
    "uretici": "evidence/scripts/build_evidence.py",
    "uretim_zamani": datetime.now().isoformat(timespec="seconds"),
    "birim_notu": "deger makale birimindedir (% ya da pp); ham_deger kaynaktaki kesirdir (donusum alanı). GA'lar bootstrap %95 (B=10 000, seed 20261013) "
                  "aksi belirtilmedikçe; K4 kartlarında t-%95.",
    "etiketler": {"birincil": "ön-kayıtlı Holm-9 aile", "birincil-kol": "birincil testlere giren kol ortalaması",
                  "ikincil-kesif": "ön-kayıtlı ikincil/keşif, Holm dışı, karar yok", "on-kayitli-ikincil": "ON-KAYIT §6 planlı, K5 sonrası hesaplandı",
                  "post-hoc-betimsel": "plan dışı betimsel; karar yok", "K4-val-kart": "CIFAR-100 val, mühür öncesi", "literatur": "literatür; aynı koşul değil",
                  "ek-birincil": "EK ön-kayıt Holm-6 aile (H_E1–H_E6; ana Holm-9 kararlarını değiştirmez)"},
}
cikti = {"deney_meta": meta, "kayitlar": KAYIT}
yol = MWS / "evidence" / "evidence.json"
eski = None
if yol.exists():  # 'terk' işaretlerini koru
    try:
        eski = json.loads(yol.read_text(encoding="utf-8"))
    except Exception:
        eski = None
if eski:
    terk = {k["id"]: k for k in eski.get("kayitlar", []) if k.get("durum") == "terk"}
    for k in KAYIT:
        if k["id"] in terk:
            k["durum"] = "terk"
            k["paradigma"] = terk[k["id"]].get("paradigma")
yol.write_text(json.dumps(cikti, ensure_ascii=False, indent=1), encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=None)
a = ap.parse_args()
if a.cache:
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    (Path(a.cache) / "evidence_base.json").write_text(json.dumps(cikti, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(KAYIT)} kayıt → {yol}")

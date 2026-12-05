# -*- coding: utf-8 -*-
"""
k6_kart_kararlari.py — G5 (makale için sonradan eklendi — deney-gelistirici, 2026-10-27).

K4 tek-değişkenli kartlarının (CIFAR-100 VAL; test değil) ve H11 birleşim kartının kararlarını TEK makine-okur tabloda toplar.
Yalnız mevcut tahlil CSV'lerinden AKTARIR (sonuclar/tahlil-tur1, tahlil-tur2-3, tahlil-tur4) ve kart dosyalarının "- Karar:" satırını
okur (hipotezler/Hxx.md). Yeni istatistik yalnız iki yerde TÜRETİLİR ve öyle işaretlenir: H03b r̄ ve H07b ē_TTA'nın t-GA'sı, kartın kendi
seed-başı CSV'sinden (istatistik.eslestirilmis_t + t_ppf).

ON-KAYIT §6 ZORUNLU göreli sütun: goreli_d = Δ / err̄_B0, err̄_B0 = B0_ab94 200–214 ortalama val hatası (tahlil-tur1/h03_egri.csv:
B0_ab94 err_ort). Kaynak CSV'de r_goreli varsa ikisi karşılaştırılır (goreli_kaynak_uyumu).

Çıktı: sonuclar/k6/kart_kararlari.csv
Kullanım:  source env/env.sh && CUDA_VISIBLE_DEVICES= "$PY" scripts/k6_kart_kararlari.py
"""
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k6_ortak as O  # noqa: E402

I = O.I
S = O.WS / "sonuclar"
SUTUN = ["kart", "bilesen", "tur", "rol", "seviye", "kol", "karsilastirma", "olcek", "seedler", "n", "d_ort", "d_std", "ga_alt", "ga_ust",
         "ga_yontemi", "p_iki", "p_holm_tur", "p_holm_K4", "p_holm_ailesi", "goreli_d", "goreli_kaynak", "goreli_kaynak_uyumu",
         "err_B0_ref", "karar_olcusu", "kart_karari", "karar_satiri", "turetilmis", "kaynak"]


def oku(yol):
    return list(csv.DictReader(open(S / yol, encoding="utf-8")))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def karar_satiri(kart):
    yol = O.WS / "hipotezler" / f"{kart}.md"
    satirlar = yol.read_text(encoding="utf-8").splitlines()
    bulunan = [(i + 1, s) for i, s in enumerate(satirlar) if s.startswith("- Karar:") and "TUT / ÖLDÜR / İNCELE" not in s]
    if not bulunan:
        return None, None
    no, s = bulunan[-1]
    m = re.search(r"\*\*(.+?)\*\*", s)
    return (m.group(1) if m else s[8:60].strip()), f"hipotezler/{kart}.md:{no}"


def ga_parse(s):
    m = re.findall(r"[-+−]?\d+\.?\d*", (s or "").replace("−", "-"))
    return (float(m[0]), float(m[1])) if len(m) >= 2 else (None, None)


def main():
    h03 = oku("tahlil-tur1/h03_egri.csv")
    err_ref = next(float(r["err_ort"]) for r in h03 if r["kol"] == "B0_ab94")
    holm1 = {r["test"]: r for r in oku("tahlil-tur1/holm_tur1.csv")}
    holm23 = {r["test"]: r for r in oku("tahlil-tur2-3/holm_tur23.csv")}

    def holm(tur_anahtar, k4_anahtar):
        t = holm1.get(tur_anahtar) or holm23.get(tur_anahtar)
        p_tur = f(t.get("p_holm_6") or t.get("p_holm_tur23")) if t else None
        k = holm23.get(k4_anahtar)
        return p_tur, (f(k["p_holm_K4"]) if k else None)

    rows = []

    def ekle(kart, **kw):
        kk, ks = karar_satiri(kart)
        r = {"kart": kart, "kart_karari": kk, "karar_satiri": ks, "err_B0_ref": err_ref, "turetilmis": False, "karar_olcusu": False}
        r.update(kw)
        if r.get("olcek") in ("mutlak_pp", "sinir_fazlasi_e_pp", "tta_e_pp", "vs_m10_pp") and r.get("d_ort") is not None:
            r["goreli_d"] = r["d_ort"] / 100.0 / err_ref
            if r.get("goreli_kaynak") is not None:
                r["goreli_kaynak_uyumu"] = abs(r["goreli_d"] - r["goreli_kaynak"]) < 1e-4
        if r.get("p_holm_tur") is not None or r.get("p_holm_K4") is not None:
            r.setdefault("p_holm_ailesi", "tur: tahlil-tur1 holm (6 test) / tahlil-tur2-3 holm (5 test); K4: holm_tur23 p_holm_K4 (11 test)")
        rows.append(r)

    # ── tur 1: leaderboard_tur1 (H03 eğri, H05 doğrulama, H09) ──
    lb1 = oku("tahlil-tur1/leaderboard_tur1.csv")
    for i, r in enumerate(lb1, start=2):
        rol = r["rol"]
        if rol == "H03 eğri":
            ptur, pk4 = holm("H03 (mutlak, H0 Δ≤0.64)", "[tur1] H03 (mutlak, H0 Δ≤0.64)") if r["kol"] == "H03_ep2x" else (None, None)
            ekle("H03", bilesen="epoch (mutlak ölçek)", tur=1, rol="eğri" + (" (karar: 2×)" if r["kol"] == "H03_ep2x" else ""),
                 seviye=r["kol"].split("_ep")[1], kol=r["kol"], karsilastirma="vs B0_ab94 (200–214)", olcek="mutlak_pp", seedler=r["seedler"],
                 n=int(r["n"]), d_ort=f(r["d_ort_pp"]), d_std=f(r["d_std_pp"]), ga_alt=f(r["ga_alt_pp"]), ga_ust=f(r["ga_ust_pp"]),
                 ga_yontemi="t %95 (kaynak CSV)", p_iki=f(r["p_iki"]), p_holm_tur=ptur, p_holm_K4=pk4, goreli_kaynak=f(r["r_goreli"]),
                 karar_olcusu=r["kol"] == "H03_ep2x", kaynak=f"sonuclar/tahlil-tur1/leaderboard_tur1.csv:{i}")
        elif rol == "H05 doğrulama":
            ptur, pk4 = holm("H05 doğrulama (n=15, iki yönlü)", "[tur1] H05 doğrulama (n=15, iki yönlü)")
            ekle("H05", bilesen="son-katman lr çarpanı m", tur=1, rol="doğrulama", seviye="m=10", kol=r["kol"],
                 karsilastirma="vs B0_ab94 (200–214)", olcek="mutlak_pp", seedler=r["seedler"], n=int(r["n"]), d_ort=f(r["d_ort_pp"]),
                 d_std=f(r["d_std_pp"]), ga_alt=f(r["ga_alt_pp"]), ga_ust=f(r["ga_ust_pp"]), ga_yontemi="t %95 (kaynak CSV)",
                 p_iki=f(r["p_iki"]), p_holm_tur=ptur, p_holm_K4=pk4, goreli_kaynak=f(r["r_goreli"]), karar_olcusu=True,
                 kaynak=f"sonuclar/tahlil-tur1/leaderboard_tur1.csv:{i}")
        elif rol.startswith("H09"):
            if "ablasyon" in rol:
                ptur, pk4 = holm("H09 ablasyon (n=15, iki yönlü)", "[tur1] H09 ablasyon (n=15, iki yönlü)")
            elif "n=20" in rol:
                ptur, pk4 = holm("H09 (n=20, iki yönlü)", "[tur1] H09 (n=20, iki yönlü)")
            else:
                ptur, pk4 = None, None
            ekle("H09", bilesen="batch 1024→512", tur=1, rol=rol.replace("H09 ", ""), seviye=r["kol"].replace("H09_", ""), kol=r["kol"],
                 karsilastirma="vs B0_ab94", olcek="mutlak_pp", seedler=r["seedler"], n=int(r["n"]), d_ort=f(r["d_ort_pp"]),
                 d_std=f(r["d_std_pp"]), ga_alt=f(r["ga_alt_pp"]), ga_ust=f(r["ga_ust_pp"]), ga_yontemi="t %95 (kaynak CSV)",
                 p_iki=f(r["p_iki"]), p_holm_tur=ptur, p_holm_K4=pk4, goreli_kaynak=f(r["r_goreli"]),
                 karar_olcusu=("n=20" in rol or "ablasyon" in rol), kaynak=f"sonuclar/tahlil-tur1/leaderboard_tur1.csv:{i}")
    for i, r in enumerate(oku("tahlil-tur1/h05_tarama.csv"), start=2):
        ekle("H05", bilesen="son-katman lr çarpanı m", tur=1, rol="tarama", seviye=f"m={r['m']}", kol=r["kol"],
             karsilastirma="vs B0_ab94 (100–104)", olcek="mutlak_pp", seedler="100–104", n=int(r["n"]), d_ort=f(r["d_ort_pp"]),
             d_std=f(r["d_std_pp"]), ga_alt=f(r["ga_alt_pp"]), ga_ust=f(r["ga_ust_pp"]), ga_yontemi="t %95 (kaynak CSV)", p_iki=f(r["p_iki"]),
             kaynak=f"sonuclar/tahlil-tur1/h05_tarama.csv:{i}")
    # H03b (göreli) ve H07b (TTA) — seed-başı CSV'lerden türetilmiş özet
    for kart, yol, alan, olcek, olc, bil, ptest in (
            ("H03b", "tahlil-tur1/h03b_r_seed.csv", "r", "goreli_r", 1.0, "epoch (göreli ölçek; r = (err_B0 − err_2×)/err_B0)",
             "H03b (göreli, H0 r≤0.1068)"),
            ("H07b", "tahlil-tur1/h07b_etta_seed.csv", "e_tta", "tta_e_pp", 100.0, "TTA tahsisi (ē_TTA)", "H07b (TUT yönü, H0 ē≥−0.3)")):
        x = np.array([float(r[alan]) for r in oku(yol)]) * olc
        t = I.eslestirilmis_t(x)
        h = I.t_ppf(0.975, t["df"]) * t["se"]
        ptur, pk4 = holm(ptest, f"[tur1] {ptest}")
        ekle(kart, bilesen=bil, tur=1, rol="analiz kartı (ek koşumsuz)", seviye="2×" if kart == "H03b" else "tta 2 vs 0",
             kol="B0_ab94 / H03_ep2x" if kart == "H03b" else "B0_ab94", karsilastirma="tek-örneklem (seed-başı)", olcek=olcek,
             seedler="200–214", n=t["n"], d_ort=t["ortalama"], d_std=t["std"], ga_alt=t["ortalama"] - h, ga_ust=t["ortalama"] + h,
             ga_yontemi="t %95 (TÜRETİLMİŞ: istatistik.eslestirilmis_t)", p_iki=None, p_holm_tur=ptur, p_holm_K4=pk4, karar_olcusu=True,
             turetilmis=True, kaynak=f"sonuclar/{yol} (ortalama/GA türetilmiş); p: sonuclar/tahlil-tur1/holm_tur1.csv (tek yönlü H0)")
    # ── tur 2-3 ──
    for i, r in enumerate(oku("tahlil-tur2-3/h05b_tarama.csv"), start=2):
        lo, hi = ga_parse(r["D_ga"])
        ekle("H05b", bilesen="m > 10", tur=2, rol="tarama (karar: max D̄)", seviye=f"m={r['m']}", kol=r["kol"],
             karsilastirma="vs H05_hl10 (100–104)", olcek="vs_m10_pp", seedler="100–104", n=5, d_ort=f(r["D_ort_pp"]), d_std=f(r["D_std_pp"]),
             ga_alt=lo, ga_ust=hi, ga_yontemi="t %95 (kaynak CSV, 2 ondalık)", p_iki=f(r["D_p_iki"]), karar_olcusu=True,
             kaynak=f"sonuclar/tahlil-tur2-3/h05b_tarama.csv:{i}")
    for i, r in enumerate(oku("tahlil-tur2-3/h08_tarama.csv"), start=2):
        ekle("H08", bilesen="global lr", tur=2, rol="tarama", seviye=f"lr×{float(r['carpan']):.3g} ({r['lr']})", kol=r["kol"],
             karsilastirma="vs B0_ab94 (100–104)", olcek="mutlak_pp", seedler="100–104", n=5, d_ort=f(r["d_ort_pp"]), d_std=f(r["d_std_pp"]),
             ga_alt=f(r["ga_alt_pp"]), ga_ust=f(r["ga_ust_pp"]), ga_yontemi="t %95 (kaynak CSV)", p_iki=f(r["p_iki"]),
             kaynak=f"sonuclar/tahlil-tur2-3/h08_tarama.csv:{i}")
    for i, r in enumerate(oku("tahlil-tur2-3/h06_tarama.csv"), start=2):
        ekle("H06", bilesen="cutout", tur=3, rol="tarama (karar: max Δ̄_s)", seviye=f"s={r['s']}", kol=r["kol"],
             karsilastirma="vs B0_ab94 (100–104)", olcek="mutlak_pp", seedler="100–104", n=5, d_ort=f(r["d_ort_pp"]), d_std=f(r["d_std_pp"]),
             ga_alt=f(r["ga_alt_pp"]), ga_ust=f(r["ga_ust_pp"]), ga_yontemi="t %95 (kaynak CSV)", p_iki=f(r["p_iki"]), karar_olcusu=True,
             kaynak=f"sonuclar/tahlil-tur2-3/h06_tarama.csv:{i}")
    for i, r in enumerate(oku("tahlil-tur2-3/leaderboard_tur23.csv"), start=2):
        rol = r["rol"]
        if rol == "H08 doğrulama":
            kart, bil, sev, tk = "H08", "global lr", "lr×2 (23.0)", "H08 doğrulama lr×2 (n=15, iki y.)"
        elif rol == "H02 tarama" or rol == "H02 doğrulama":
            kart, bil, sev, tk = "H02", "label smoothing ε", "ε=" + r["kol"].split("ls")[1].replace("p", "."), "H02 doğrulama ε=0.1 (n=15, iki y.)"
        else:
            continue  # H05b/H06/H08 tarama ayrı CSV'lerden; H04 h04_ozet'ten
        dogr = "doğrulama" in rol
        ptur, pk4 = (f(holm23[tk]["p_holm_tur23"]), f(holm23[tk]["p_holm_K4"])) if dogr else (None, None)
        ekle(kart, bilesen=bil, tur=2, rol="doğrulama" if dogr else "tarama", seviye=sev, kol=r["kol"], karsilastirma=f"vs {r['karsi_kol']}",
             olcek="mutlak_pp", seedler=r["seedler"], n=int(r["n"]), d_ort=f(r["d_ort_pp"]), d_std=f(r["d_std_pp"]), ga_alt=f(r["ga_alt_pp"]),
             ga_ust=f(r["ga_ust_pp"]), ga_yontemi="t %95 (kaynak CSV)", p_iki=f(r["p_iki"]), p_holm_tur=ptur, p_holm_K4=pk4,
             goreli_kaynak=f(r["r_goreli"]), karar_olcusu=dogr, kaynak=f"sonuclar/tahlil-tur2-3/leaderboard_tur23.csv:{i}")
    for i, r in enumerate(oku("tahlil-tur2-3/h04_ozet.csv"), start=2):
        lo, hi = ga_parse(r["ham_ga"])
        ekle("H04", bilesen="genişlik w (9.9 sabit epoch)", tur=3, rol="ham (vs B0, eşit epoch)", seviye=f"w={r['w']}", kol=r["kol"],
             karsilastirma="vs B0_ab94 (200–214)", olcek="mutlak_pp", seedler="200–214", n=int(r["n"]), d_ort=f(r["ham_d_pp"]), ga_alt=lo,
             ga_ust=hi, ga_yontemi="t %95 (kaynak CSV, 2 ondalık)", p_iki=f(r["ham_p"]), kaynak=f"sonuclar/tahlil-tur2-3/h04_ozet.csv:{i}")
        tk = f"H04 e {r['kol']} (n=15, iki y.)"
        ekle("H04", bilesen="genişlik w (sınır fazlası e: H03 eğrisine göre)", tur=3, rol="karar (sınır fazlası e)", seviye=f"w={r['w']}",
             kol=r["kol"], karsilastirma="H03 süre–doğruluk eğrisi üstü", olcek="sinir_fazlasi_e_pp", seedler="200–214", n=int(r["n"]),
             d_ort=f(r["e_ort_pp"]), d_std=f(r["e_std_pp"]), ga_alt=f(r["e_ga_alt_pp"]), ga_ust=f(r["e_ga_ust_pp"]),
             ga_yontemi="t %95 (kaynak CSV)", p_iki=f(r["e_p_iki"]), p_holm_tur=f(holm23[tk]["p_holm_tur23"]),
             p_holm_K4=f(holm23[tk]["p_holm_K4"]), karar_olcusu=True, kaynak=f"sonuclar/tahlil-tur2-3/h04_ozet.csv:{i}")
    # ── tur 4: H11 birleşim ──
    for i, r in enumerate(oku("tahlil-tur4/eslesik_farklar.csv"), start=2):
        kritik = (r["cift"] == "B − C" and r["G"] in ("T_94", "Â (log-T yamuk)")) or (r["cift"] == "A − B" and r["G"] == "T_94")
        ekle("H11", bilesen="birleşim adayları C={H05} ⊂ B={H05,H09,H08} ⊂ A=B∪{H04}", tur=4, rol="birleşim (S0–S3)", seviye=r["G"],
             kol=r["cift"], karsilastirma=r["cift"], olcek="mutlak_pp", seedler="300–314", n=int(r["n"]), d_ort=f(r["D_ort_pp"]),
             d_std=f(r["D_std_pp"]), ga_alt=f(r["ga_alt_pp"]), ga_ust=f(r["ga_ust_pp"]), ga_yontemi="t %95 (kaynak CSV)", p_iki=f(r["p_iki"]),
             p_holm_tur=f(r["p_holm_9"]), p_holm_ailesi="tahlil-tur4 eslesik_farklar p_holm_9 (H11 ailesi, 9 test)", karar_olcusu=kritik,
             kaynak=f"sonuclar/tahlil-tur4/eslesik_farklar.csv:{i}")
    # ── sayısız kapanışlar ──
    ekle("H07", bilesen="TTA eşiği", tur=1, rol="koşulmadı", kaynak="hipotezler/H07.md")
    on = (O.WS / "hipotezler/ON-KAYIT-TASLAK.md").read_text(encoding="utf-8").splitlines()
    no = next(i + 1 for i, s in enumerate(on) if "H01" in s and "iptal" in s.lower())
    rows.append({"kart": "H01", "bilesen": "normalizasyon (kontrol kartı)", "rol": "iptal (koşulmadı)", "kart_karari": "İPTAL",
                 "karar_satiri": f"hipotezler/ON-KAYIT-TASLAK.md:{no}", "err_B0_ref": err_ref, "turetilmis": False, "karar_olcusu": False,
                 "kaynak": f"hipotezler/ON-KAYIT-TASLAK.md:{no}"})
    sira = ["H05", "H05b", "H09", "H08", "H04", "H02", "H06", "H03", "H03b", "H07b", "H07", "H01", "H11"]
    rows.sort(key=lambda r: (sira.index(r["kart"]), not r["karar_olcusu"]))
    uyum = [r for r in rows if r.get("goreli_kaynak_uyumu") is not None]
    bozuk = [r for r in uyum if not r["goreli_kaynak_uyumu"]]
    yol = O.yaz_csv("kart_kararlari.csv", rows, SUTUN)
    O.meta_kaydet("G5", __file__, [yol], {"kaynaklar": "sonuclar/tahlil-tur1/*, tahlil-tur2-3/*, tahlil-tur4/eslesik_farklar.csv, hipotezler/H*.md"},
                  {"etiket": "K4 kart kararları (CIFAR-100 VAL; mühür öncesi) — aktarım + 2 türetilmiş özet (H03b, H07b)",
                   "err_B0_ref": err_ref, "goreli_kaynak_karsilastirilan": len(uyum), "goreli_kaynak_uyumsuz": len(bozuk)})
    print(f"[G5] err̄_B0 = {err_ref}; göreli sütun kaynakla karşılaştırılan {len(uyum)} satır, uyumsuz {len(bozuk)}")
    for r in rows:
        if r["karar_olcusu"] or r["kart"] in ("H01", "H07"):
            print(f"  {r['kart']:<5} {str(r.get('seviye', '')):<18} Δ={r.get('d_ort')!s:<12.8} → {r['kart_karari']}")
    return 1 if bozuk else 0


if __name__ == "__main__":
    sys.exit(main())

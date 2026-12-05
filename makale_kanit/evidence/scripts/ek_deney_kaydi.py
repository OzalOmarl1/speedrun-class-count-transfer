# -*- coding: utf-8 -*-
r"""
ek_deney_kaydi.py — EK (ImageNet32 K-taraması, EK-ONKAYIT-IN32-200) koşumlarının GPU-sa yükü + güncel proje toplamı.

Yöntem deney WS `scripts/k6_deney_kaydi.py` ile AYNI (G7): her `runs/<run>/config.json:kuyruk` + `.done` (rc, sure_sn);
"GPU-sa" = Σ .done:sure_sn / 3600 (DUVAR süresi; ısınma + değerlendirme dahil; "GPU meşgul" değil). .done'u olmayan (kesik) koşumun
süresi sayılamaz (done_yok sütunu). Doğruluk alanı OKUNMAZ (yalnız rc, sure_sn, bitis, config.kuyruk, config.baslangic).
Deney WS SALT-OKUNUR; çıktı makale WS'ye yazılır:
  evidence/turetilmis/ek_deney_kaydi.csv   (kuyruk satırları + kategori toplamları + EK toplamı + K6 sonrası EK dışı + proje toplamı)
  evidence/turetilmis/ek_ariza_kosumlari.csv (EK'de rc≠0 ya da .done'suz koşumlar)
Çapraz denetim: K6 kuyruklarının (sonuclar/k6/deney_kaydi.csv) yeniden toplamı 2296 koşum / 76.66 GPU-sa olmalı (değilse rc=2).

Kullanım:  <venv python> -B evidence/scripts/ek_deney_kaydi.py
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
WS = Path(r"E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f")
MWS = Path(__file__).resolve().parents[2]
OUT = MWS / "evidence" / "turetilmis"
OUT.mkdir(parents=True, exist_ok=True)

KATEGORI = [  # (anahtar, ad, desen) — sıra = rapor sırası
    ("kal", "EK kalibrasyon (val, doğruluk gizli)", r"^ek-in32-.+-kal$"),
    ("b0", "EK T_94^h B0 (test, seed 2000–2004)", r"^ek-in32-.+-b0$"),
    ("final", "EK final (test; R/B2-akt 2000–2039, B0 2005–2039)", r"^ek-in32-(50|100n500|200)$"),
    ("suretekrar", "EK süre tekrarı (doğruluk kullanılmaz)", r"^ek-in32-.+-suretekrar$"),
    ("sonda", "EK hız sondası (val, mühür dışı)", r"^ek-hiz-sonda-.+$"),
]
SUTUN = ["satir_turu", "kategori", "kuyruk", "kosum_dizini", "rc0", "rc_degil0", "done_yok", "gpu_sa", "gpu_sa_rc_degil0",
         "ilk_baslangic", "son_bitis", "kaynak"]


def kategori(k):
    for a, ad, d in KATEGORI:
        if re.match(d, k):
            return a
    return None


def main():
    k6 = [r for r in csv.DictReader(open(WS / "sonuclar" / "k6" / "deney_kaydi.csv", encoding="utf-8"))]
    k6_kuyruk = {r["kuyruk"] for r in k6 if r["kuyruk"] and r["kuyruk"] != "(hepsi)"}
    agg, ariza = {}, []
    for d in sorted((WS / "runs").iterdir()):
        if not d.is_dir() or not (d / "config.json").exists():
            continue
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        k = c.get("kuyruk") or "(kuyruksuz)"
        a = agg.setdefault(k, {"kosum_dizini": 0, "rc0": 0, "rc_degil0": 0, "done_yok": 0, "sn": 0.0, "sn_x": 0.0, "ilk": None, "son": None})
        a["kosum_dizini"] += 1
        bas = c.get("baslangic")
        if bas and (a["ilk"] is None or bas < a["ilk"]):
            a["ilk"] = bas
        dn = d / ".done"
        if not dn.exists():
            a["done_yok"] += 1
            if k.startswith("ek-"):
                ariza.append({"kuyruk": k, "run": d.name, "rc": "", "sure_sn": "", "not": ".done yok (kesik koşum; süre sayılamaz)"})
            continue
        j = json.loads(dn.read_text(encoding="utf-8"))
        sn = float(j.get("sure_sn") or 0.0)
        a["sn"] += sn
        if j.get("rc") == 0:
            a["rc0"] += 1
        else:
            a["rc_degil0"] += 1
            a["sn_x"] += sn
            if k.startswith("ek-"):
                ariza.append({"kuyruk": k, "run": d.name, "rc": j.get("rc"), "sure_sn": sn, "not": "rc≠0"})
        b = j.get("bitis")
        if b and (a["son"] is None or b > a["son"]):
            a["son"] = b

    def satir(tur, kat, kuyruk, xs, kaynak):
        xs = list(xs)
        ilk = [x["ilk"] for x in xs if x["ilk"]]
        son = [x["son"] for x in xs if x["son"]]
        return {"satir_turu": tur, "kategori": kat, "kuyruk": kuyruk, "kosum_dizini": sum(x["kosum_dizini"] for x in xs),
                "rc0": sum(x["rc0"] for x in xs), "rc_degil0": sum(x["rc_degil0"] for x in xs), "done_yok": sum(x["done_yok"] for x in xs),
                "gpu_sa": round(sum(x["sn"] for x in xs) / 3600.0, 6), "gpu_sa_rc_degil0": round(sum(x["sn_x"] for x in xs) / 3600.0, 6),
                "ilk_baslangic": min(ilk) if ilk else "", "son_bitis": max(son) if son else "", "kaynak": kaynak}

    rows = []
    ek_k = [k for k in agg if k.startswith("ek-")]
    bilinmeyen = [k for k in ek_k if kategori(k) is None]
    if bilinmeyen:
        print(f"[ek-kayit] kategorisiz EK kuyruğu: {bilinmeyen}")
        return 2
    for a_, ad, _ in KATEGORI:
        ks = sorted((k for k in ek_k if kategori(k) == a_), key=lambda k: agg[k]["ilk"] or "")
        for k in ks:
            rows.append(satir("kuyruk", ad, k, [agg[k]], f"runs/*/config.json:kuyruk={k} + .done"))
        rows.append(satir("kategori", ad, "+".join(ks) if len(ks) <= 3 else f"{len(ks)} kuyruk ({ks[0]} … {ks[-1]})",
                          [agg[k] for k in ks], "yukarıdaki kuyruk satırlarının toplamı"))
    rows.append(satir("ek_toplam", "EK TOPLAM", f"{len(ek_k)} kuyruk (ek-*)", [agg[k] for k in ek_k], "EK kategori toplamları"))
    diger = [k for k in agg if k not in k6_kuyruk and not k.startswith("ek-")]
    for k in sorted(diger, key=lambda k: agg[k]["ilk"] or ""):
        rows.append(satir("k6_sonrasi_ek_disi", "K6 sonrası, EK dışı", k, [agg[k]], f"runs/*/config.json:kuyruk={k} + .done"))
    rk6 = satir("k6_yeniden", "K6 deney kaydı kuyrukları (yeniden toplam)", f"{len(k6_kuyruk)} kuyruk", [agg[k] for k in k6_kuyruk if k in agg],
                "sonuclar/k6/deney_kaydi.csv kuyrukları; runs/ yeniden toplandı")
    rows.append(rk6)
    rows.append(satir("proje_toplam", "PROJE TOPLAMI (runs/ hepsi)", f"{len(agg)} kuyruk", agg.values(), "runs/*/config.json + .done (hepsi)"))
    k6_top = next(r for r in k6 if r["faz"] == "TOPLAM")
    uyum = (rk6["kosum_dizini"] == int(k6_top["kosum_dizini"]) and abs(rk6["gpu_sa"] - float(k6_top["gpu_sa"])) < 1e-6)
    with open(OUT / "ek_deney_kaydi.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, SUTUN)
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "ek_ariza_kosumlari.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["kuyruk", "run", "rc", "sure_sn", "not"])
        w.writeheader()
        w.writerows(ariza)
    for i, r in enumerate(rows, start=2):
        if r["satir_turu"] != "kuyruk":
            print(f"satır {i:>2} {r['kategori']:<55} {r['kosum_dizini']:>5} koşum  rc≠0 {r['rc_degil0']}  .done yok {r['done_yok']}  "
                  f"{r['gpu_sa']:8.4f} GPU-sa (rc≠0 payı {r['gpu_sa_rc_degil0']:.4f})")
    print(f"[ek-kayit] K6 yeniden toplam = deney_kaydi.csv TOPLAM: {uyum}; arıza satırı {len(ariza)}")
    return 0 if uyum else 2


if __name__ == "__main__":
    sys.exit(main())

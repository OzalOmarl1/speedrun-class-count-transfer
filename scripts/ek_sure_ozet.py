# -*- coding: utf-8 -*-
"""
ek_sure_ozet.py — MÜHÜR DIŞI. EK kuyruklarının (6) süre geçerliliği özeti + ek_tahlil_in32.py ön koşulu ("denetle --dogruluk temiz").

denetle (k5_kuyruk_uret.denetle) süre tekrarlarını bilmez: bant dışı orijinal koşum, tekrarı yapılmış olsa da "sorunlu" görünür.
Bu betik her sorunu sınıflar (EK-ONKAYIT §8: bant ihlali → aynı seed/ayarla BİR süre tekrarı, doğruluk ORİJİNALDEN):
  (a) yalnız süre/sure_gecerli sorunu + <kuyruk>-suretekrar'da rc=0 tekrarı var → ÇÖZÜLDÜ (tekrar bant içi / yine bant dışı ayrı sayılır)
  (b) rc≠0 teknik arıza + aynı (varyant, seed) için rc=0 yerine-geçen koşum var → ÇÖZÜLDÜ
  (c) doğruluk denetimi İHLAL, eksik satır, tekrarsız süre sorunu, başka sorun → ÇÖZÜLMEDİ (rc=2; tahlil koşulmaz)
Hiçbir doğruluk değeri okunup BASILMAZ (yalnız denetle'nin İHLAL bayrağı sayılır).

  "$PY" scripts/ek_sure_ozet.py [--json sonuclar/ek_in32/sure_ozet.json]
rc: 0 temiz · 2 çözülmemiş sorun var
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import ek_veri_kayit as EK  # noqa: E402

K5 = EK.kaydet_k5()  # EK veri setlerini (ALT_SANS vb.) kaydeder; ek_k5_kuyruk_uret.py ile aynı yol

KUYRUKLAR = ["ek-in32-50-b0", "ek-in32-50", "ek-in32-100n500-b0", "ek-in32-100n500", "ek-in32-200-b0", "ek-in32-200"]
KD = WS / "kuyruk"


def sure_sorunu(s):
    return s.startswith(("süre ", "sure_gecerli"))


def tekrarlar(ad):
    """<ad>-suretekrar kuyruğundaki rc=0 koşumlar: (orijinal varyant, seed) → bant içi mi."""
    yol = KD / f"{ad}-suretekrar.jsonl"
    if not yol.exists():
        return {}
    r = K5.denetle(WS, f"{ad}-suretekrar", False, KD)
    out = {}
    for x in r["kosum"]:
        if x["rc"] != 0:
            continue
        v = str(x["varyant"]).removesuffix("_suretekrar")
        out[(v, str(x["seed"]))] = not x["sorun"]
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--json")
    a = p.parse_args()
    ozet, cozulmedi = {}, []
    for ad in KUYRUKLAR:
        r = K5.denetle(WS, ad, True, KD)
        tk = tekrarlar(ad)
        tamam = {(x["varyant"], str(x["seed"])) for x in r["kosum"] if x["rc"] == 0}
        say = {"kosum": len(r["kosum"]), "temiz": 0, "sure_tekrar_bant_ici": 0, "sure_tekrar_yine_disi": 0,
               "teknik_ariza_yerine_gecen": 0, "cozulmedi": 0, "eksik": len(r["eksik"])}
        for x in r["kosum"]:
            k = (x["varyant"], str(x["seed"]))
            if not x["sorun"]:
                say["temiz"] += 1
            elif x["rc"] != 0 and k in tamam:
                say["teknik_ariza_yerine_gecen"] += 1
            elif x["rc"] == 0 and all(sure_sorunu(s) for s in x["sorun"]) and k in tk:
                say["sure_tekrar_bant_ici" if tk[k] else "sure_tekrar_yine_disi"] += 1
            else:
                say["cozulmedi"] += 1
                cozulmedi.append((ad, x["run"], x["sorun"]))
        for e in r["eksik"]:
            cozulmedi.append((ad, e, ["eksik satır"]))
        ozet[ad] = say
        print(f"[süre-özet] {ad}: " + ", ".join(f"{k} {v}" for k, v in say.items()))
    for c in cozulmedi:
        print("[süre-özet] ÇÖZÜLMEDİ:", c)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"ozet": ozet, "cozulmedi": cozulmedi}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[süre-özet] " + ("TEMİZ → ek_tahlil_in32.py koşulabilir" if not cozulmedi else f"DUR: {len(cozulmedi)} çözülmemiş sorun"))
    return 2 if cozulmedi else 0


if __name__ == "__main__":
    sys.exit(main())

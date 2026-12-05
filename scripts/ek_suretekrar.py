# -*- coding: utf-8 -*-
"""
ek_suretekrar.py — EK kuyruğunda süre bandı / termal geçerlilik ihlali olan koşumlar için SÜRE TEKRARI kuyruğu üretir (mühür dışı).
Kural: EK-ONKAYIT-IN32-200.md §4/§8 + RUNBOOK §4 — "aynı seed/ayarla bir kez süre tekrarı; doğruluk orijinalden". Satırlar orijinal
kuyruk satırının AYNISI; yalnız `varyant` adına `_suretekrar` eklenir (ek_tahlil_in32.py bu koşumları doğruluk için KULLANMAZ).
Doğruluk okunmaz/yazdırılmaz; yalnız k5_kuyruk_uret.denetle'nin süre/termal sorunları kullanılır.

  "$PY" scripts/ek_suretekrar.py --kuyruk ek-in32-50        → kuyruk/ek-in32-50-suretekrar.jsonl (yoksa üretir; sorun yoksa rc=3)
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ek_veri_kayit  # noqa: E402,F401  (EK veri kayıtları)
import k5_kuyruk_uret as K  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--kok", default=str(HERE.parent))
    p.add_argument("--kuyruk", required=True)
    a = p.parse_args(argv)
    kd = Path(a.kok) / "kuyruk"
    r = K.denetle(a.kok, a.kuyruk, kuyruk_dir=kd)
    if r["eksik"]:
        print(f"[suretekrar] DUR rc=2: eksik satır {r['eksik'][:5]}")
        return 2
    # rc≠0 teknik arıza (ör. takılma rc=95), aynı (varyant, seed) için rc=0 yerine-geçen koşumu varsa süre sorunu değildir → atlanır
    # (EK §8 "takılma → aynı seed yeniden"; ek_devam_kos.py). Yerine-geçeni yoksa denetle zaten "eksik" verir.
    tamam = {(x["varyant"], str(x["seed"])) for x in r["kosum"] if x["rc"] == 0}
    yerine = [x for x in r["kosum"] if x["rc"] != 0 and (x["varyant"], str(x["seed"])) in tamam
              and all(s.startswith("rc=") for s in x["sorun"])]
    for x in yerine:
        print(f"[suretekrar] yerine-geçen koşumu olan teknik arıza atlandı: {x['run']} {x['sorun']}")
    sorunlu = [x for x in r["kosum"] if x["sorun"] and x not in yerine]
    if any(not all(s.startswith(("süre ", "sure_gecerli")) for s in x["sorun"]) for x in sorunlu):
        print("[suretekrar] DUR rc=2: süre/termal dışı sorun var:", [(x["run"], x["sorun"]) for x in sorunlu])
        return 2
    if not sorunlu:
        print(f"[suretekrar] {a.kuyruk}: sorun yok")
        return 3
    satirlar = {(j["varyant"], str(j["seed"])): j for j in K.K3_oku(kd / f"{a.kuyruk}.jsonl")}
    hedef = kd / f"{a.kuyruk}-suretekrar.jsonl"
    if hedef.exists():
        print(f"[suretekrar] DUR rc=2: {hedef} zaten var")
        return 2
    with open(hedef, "w", encoding="utf-8") as f:
        for x in sorunlu:
            j = dict(satirlar[(x["varyant"], str(x["seed"]))])
            j["varyant"] = j["varyant"] + "_suretekrar"
            j["etiket"] = "SÜRE TEKRARI (doğruluk orijinalden): " + j.get("etiket", "")
            j["asama"] = 3
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    for x in sorunlu:
        print(f"[suretekrar] {x['run']} {x['varyant']} s{x['seed']}: {x['sorun']}")
    print(f"[suretekrar] {len(sorunlu)} satır → {hedef}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

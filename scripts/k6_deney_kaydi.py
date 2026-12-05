# -*- coding: utf-8 -*-
"""
k6_deney_kaydi.py — G7 (makale için sonradan eklendi — deney-gelistirici, 2026-10-27).

Deney kaydı tablosu (faz × kuyruk × koşum × GPU-sa). Kaynaklar:
  • runs/<run>/config.json:kuyruk + .done (rc, sure_sn = duvar süresi, ısınma/değerlendirme dahil) — koşum sayısı ve GPU-sa'nın TEK kaynağı
  • runs/kuyruklar/<kuyruk>.KUYRUK.done (toplam/koşulan/başarılı/başarısız, kuyruk duvar süresi, bitiş, kademeli, durduruldu_asama)
  • (çapraz denetim) sonuclar/tahlil-tur1/butce_tur1.csv, tahlil-tur2-3/butce_tur23.csv, tahlil-tur4/butce_tur4.csv: kosum/duvar_toplam_sa
Faz eşlemesi kuyruk adından (k3-* K3; k4-tur{1..4}* / k4-h05-kontrol K4 tur; b2-* B2 arama; k5-* K5 final). "GPU-sa" = Σ .done:sure_sn/3600
(duvar; "GPU meşgul" değil — manifest Belirsizlik 8). Toplam satırı manifest değerleriyle (2296 koşum, 76.66 GPU-sa) karşılaştırılır.

Çıktı: sonuclar/k6/deney_kaydi.csv
Kullanım:  source env/env.sh && CUDA_VISIBLE_DEVICES= "$PY" scripts/k6_deney_kaydi.py
"""
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k6_ortak as O  # noqa: E402

SUTUN = ["faz", "kuyruk", "kosum_dizini", "rc0", "rc_degil0", "done_yok", "gpu_sa", "ilk_baslangic", "son_bitis", "kuyruk_toplam",
         "kuyruk_kosulan", "kuyruk_basarili", "kuyruk_basarisiz", "kuyruk_duvar_sa", "kademeli", "durduruldu_asama", "tahlil_butce_kosum",
         "tahlil_butce_duvar_sa", "tahlil_butce_uyumu", "kaynak"]


def faz(k):
    if k.startswith("k3-"):
        return "K3 replikasyon/B0/B1/kalibrasyon (val)"
    m = re.match(r"k4-tur(\d)", k)
    if m:
        return f"K4 tur {m.group(1)} (val)" + (" — H11 birleşim" if m.group(1) == "4" else "")
    if k == "k4-h05-kontrol":
        return "K4 tur 1 (val)"
    if k.startswith("b2-"):
        return "B2 TPE araması (val)" + (" — B2-hedef Tiny (maskeli val)" if "tiny" in k else "")
    if k.startswith("k5-"):
        return "K5 final (test, bir kez)"
    return "diğer"


def main():
    runs = O.WS / "runs"
    agg = {}
    for d in sorted(runs.iterdir()):
        if not d.is_dir() or not (d / "config.json").exists():
            continue
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        k = c.get("kuyruk") or "(kuyruksuz)"
        a = agg.setdefault(k, {"kosum_dizini": 0, "rc0": 0, "rc_degil0": 0, "done_yok": 0, "sn": 0.0, "ilk": None, "son": None})
        a["kosum_dizini"] += 1
        bas = c.get("baslangic")
        if bas and (a["ilk"] is None or bas < a["ilk"]):
            a["ilk"] = bas
        dn = d / ".done"
        if not dn.exists():
            a["done_yok"] += 1
            continue
        j = json.loads(dn.read_text(encoding="utf-8"))
        a["rc0" if j.get("rc") == 0 else "rc_degil0"] += 1
        a["sn"] += float(j.get("sure_sn") or 0.0)
        b = j.get("bitis")
        if b and (a["son"] is None or b > a["son"]):
            a["son"] = b
    # tahlil bütçe CSV'leri (çapraz denetim)
    tb = {}
    for yol in ("tahlil-tur1/butce_tur1.csv", "tahlil-tur2-3/butce_tur23.csv", "tahlil-tur4/butce_tur4.csv"):
        for r in csv.DictReader(open(O.WS / "sonuclar" / yol, encoding="utf-8")):
            if r["kuyruk"] in agg:
                tb[r["kuyruk"]] = (int(r["kosum"]), float(r["duvar_toplam_sa"]), yol)
    rows = []
    for k, a in agg.items():
        kd = runs / "kuyruklar" / f"{k}.KUYRUK.done"
        q = json.loads(kd.read_text(encoding="utf-8")) if kd.exists() else {}
        r = {"faz": faz(k), "kuyruk": k, "kosum_dizini": a["kosum_dizini"], "rc0": a["rc0"], "rc_degil0": a["rc_degil0"], "done_yok": a["done_yok"],
             "gpu_sa": a["sn"] / 3600.0, "ilk_baslangic": a["ilk"], "son_bitis": a["son"], "kuyruk_toplam": q.get("toplam"),
             "kuyruk_kosulan": q.get("koşulan"), "kuyruk_basarili": q.get("basarili"), "kuyruk_basarisiz": q.get("basarisiz"),
             "kuyruk_duvar_sa": (q["sure_sn"] / 3600.0) if q.get("sure_sn") is not None else None, "kademeli": q.get("kademeli"),
             "durduruldu_asama": q.get("durduruldu_asama"),
             "kaynak": f"runs/*/config.json+.done; runs/kuyruklar/{k}.KUYRUK.done" + ("" if kd.exists() else " (YOK)")}
        if k in tb:
            n, sa, yol = tb[k]
            r.update({"tahlil_butce_kosum": n, "tahlil_butce_duvar_sa": sa,
                      "tahlil_butce_uyumu": (n == a["kosum_dizini"] and abs(sa - r["gpu_sa"]) < 0.01)})
            r["kaynak"] += f"; sonuclar/{yol}"
        rows.append(r)
    rows.sort(key=lambda r: (r["ilk_baslangic"] or "", r["kuyruk"]))
    top = {"faz": "TOPLAM", "kuyruk": "(hepsi)", "kosum_dizini": sum(r["kosum_dizini"] for r in rows), "rc0": sum(r["rc0"] for r in rows),
           "rc_degil0": sum(r["rc_degil0"] for r in rows), "done_yok": sum(r["done_yok"] for r in rows),
           "gpu_sa": sum(r["gpu_sa"] for r in rows), "ilk_baslangic": min(r["ilk_baslangic"] for r in rows if r["ilk_baslangic"]),
           "son_bitis": max(r["son_bitis"] for r in rows if r["son_bitis"]), "kaynak": "yukarıdaki satırların toplamı"}
    # faz toplamları
    fazlar = {}
    for r in rows:
        f = fazlar.setdefault(r["faz"].split(" — ")[0], {"faz": r["faz"].split(" — ")[0] + " [faz toplamı]", "kuyruk": "", "kosum_dizini": 0,
                                                         "rc0": 0, "rc_degil0": 0, "done_yok": 0, "gpu_sa": 0.0, "kaynak": "faz toplamı"})
        for alan in ("kosum_dizini", "rc0", "rc_degil0", "done_yok", "gpu_sa"):
            f[alan] += r[alan]
    rows_out = rows + list(fazlar.values()) + [top]
    yol = O.yaz_csv("deney_kaydi.csv", rows_out, SUTUN)
    uyum = {"kosum_2296": top["kosum_dizini"] == 2296, "gpu_sa_76.66": round(top["gpu_sa"], 2) == 76.66}
    bozuk_tb = [r["kuyruk"] for r in rows if r.get("tahlil_butce_uyumu") is False]
    print(f"[G7] {len(rows)} kuyruk; toplam {top['kosum_dizini']} koşum, rc≠0 {top['rc_degil0']}, .done yok {top['done_yok']}, "
          f"GPU-sa {top['gpu_sa']:.2f}; manifest uyumu {uyum}; tahlil bütçe CSV uyumsuz: {bozuk_tb}")
    for f in fazlar.values():
        print(f"   {f['faz']:<52} {f['kosum_dizini']:>5} koşum  {f['gpu_sa']:6.2f} GPU-sa")
    O.meta_kaydet("G7", __file__, [yol], {"runs": "runs/*/config.json,.done", "kuyruklar": "runs/kuyruklar/*.KUYRUK.done"},
                  {"etiket": "deney kaydı (betimsel)", "manifest_uyumu": uyum, "tahlil_butce_uyumsuz": bozuk_tb,
                   "gpu_sa_tanimi": "Σ .done:sure_sn/3600 (duvar; ısınma + değerlendirme dahil)"})
    return 0


if __name__ == "__main__":
    sys.exit(main())

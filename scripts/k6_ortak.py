# -*- coding: utf-8 -*-
"""
k6_ortak.py — K6 (makale için sonradan eklendi — deney-gelistirici, 2026-10-27) betimsel analizlerinin ortak yardımcıları.

K6 betikleri YALNIZ okur: K5'te bir kez açılmış test koşumlarının kaydedilmiş çıktıları (runs/*/metrics.json, preds_test.pt, meta.json),
sonuclar/ altındaki mevcut tablolar ve hipotez kartları. Hiçbir koşum başlatılmaz, hiçbir seçim/ayar yapılmaz, GPU kullanılmaz.
Bütün çıktılar sonuclar/k6/ altına yazılır; her satırda `kaynak` sütunu vardır. Etiket: "post-hoc betimsel (Holm dışı)" —
ON-KAYIT §6'da planlı olanlar (süper-sınıf, yakın-kopya, kalibrasyon, eşit-FLOP) "ön-kayıtlı ikincil" etiketlidir.
"""
import csv
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # GPU yok: bütün K6 analizleri CPU

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
import istatistik as I  # noqa: E402
import k5_tahlil as K5  # noqa: E402

CIKTI = WS / "sonuclar" / "k6"
ETIKET = "post-hoc betimsel (Holm dışı; K5 kaydedilmiş çıktıları, yeni koşum/test erişimi yok)"

# Bütçe değerleri (ON-KAYIT-TASLAK.md:282-287, :312; orkestrasyon_durumu.md:447) — koşum adlarındaki G etiketinin anlamı
G_T = {"g05": ("½T_94", 26.21), "g1": ("T_94", 52.42), "g2": ("2T_94", 104.84)}
T_DIGER = {"T95": ("T_95", 174.94), "T96": ("T_96", 638.57)}
T_HEDEF = {"tiny": ("T_94^tiny", 107.0628), "in32": ("T_94^in32", 144.1693)}
VERI_AD = {"cifar100": "cifar100", "tiny": "tinyimagenet32", "in32": "imagenet32_100"}


def kol_coz(varyant):
    """K5 varyant adı → (kol, veri, G_etiket, T_sn). Tanınmayan ad → ValueError (sessiz geçiş yok)."""
    if varyant == K5.B2_HEDEF_TINY:
        return "B2_hedef", "tinyimagenet32", T_HEDEF["tiny"][0], T_HEDEF["tiny"][1]
    m = re.fullmatch(r"(R|B0|B1|B2)_FINAL_cifar100_(g05|g1|g2)(?:_eksi_(headlr|batch|lr))?", varyant)
    if m:
        kol = m.group(1) + (f"_eksi_{m.group(3)}" if m.group(3) else "")
        g, t = G_T[m.group(2)]
        return kol, "cifar100", g, t
    m = re.fullmatch(r"B0_FINAL_cifar100_(ab95|ab96)_(T95|T96)", varyant)
    if m:
        g, t = T_DIGER[m.group(2)]
        return f"B0_{m.group(1)}", "cifar100", g, t
    m = re.fullmatch(r"(R|B0|B2_akt)_FINAL_(tiny|in32)_T94h", varyant)
    if m:
        kol = "B2_aktarim" if m.group(1) == "B2_akt" else m.group(1)
        g, t = T_HEDEF[m.group(2)]
        return kol, VERI_AD[m.group(2)], g, t
    raise ValueError(f"tanınmayan K5 varyantı: {varyant}")


def k5_kosumlar():
    """{varyant: {seed: metrics(+_run)}} — k5_tahlil.kosumlar ile BİREBİR aynı süzgeç (K5 kuyrukları, rc == 0, tekrar → DUR)."""
    return K5.kosumlar(str(WS))


def test_kilidi_kontrol():
    if not (WS / "sonuclar" / "TEST_KILIDI_ACIK").exists():
        raise SystemExit("[k6] DUR: sonuclar/TEST_KILIDI_ACIK yok — K6 yalnız K5 sonrası (kilit açıkken) çalışır")


def fmt(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return ""
        return f"{v:.10g}"
    return "" if v is None else v


def yaz_csv(ad, satirlar, sutunlar=None):
    CIKTI.mkdir(parents=True, exist_ok=True)
    if not satirlar:
        raise SystemExit(f"[k6] DUR: {ad} için satır yok")
    if sutunlar is None:
        sutunlar = []
        for s in satirlar:
            for k in s:
                if k not in sutunlar:
                    sutunlar.append(k)
    yol = CIKTI / ad
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sutunlar, extrasaction="raise")
        w.writeheader()
        for s in satirlar:
            w.writerow({k: fmt(s.get(k)) for k in sutunlar})
    print(f"[k6] yazıldı {yol.relative_to(WS)} ({len(satirlar)} satır)")
    return yol


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def meta_kaydet(madde, betik, ciktilar, girdiler, notlar):
    """sonuclar/k6/k6_meta.json'a madde kaydı (betik sha, girdi sha, çıktı satır sayısı, zaman)."""
    CIKTI.mkdir(parents=True, exist_ok=True)
    yol = CIKTI / "k6_meta.json"
    d = json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {"etiket": ETIKET, "maddeler": {}}
    d["maddeler"][madde] = {
        "betik": str(Path(betik).relative_to(WS)).replace("\\", "/"),
        "betik_sha256": sha256(betik),
        "zaman": datetime.now().isoformat(timespec="seconds"),
        "ciktilar": {str(Path(c).relative_to(WS)).replace("\\", "/"): sum(1 for _ in open(c, encoding="utf-8")) - 1 for c in ciktilar},
        "girdiler": girdiler,
        "notlar": notlar,
    }
    yol.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def ozet_stat(x):
    import numpy as np
    x = np.asarray(x, dtype=float)
    return {"n": int(x.size), "ort": float(x.mean()) if x.size else float("nan"),
            "std": float(x.std(ddof=1)) if x.size > 1 else float("nan")}


def eslesik_fark(a, b, B=I.BOOTSTRAP_B, seed=I.BOOTSTRAP_SEED):
    """a, b: {seed: değer}. istatistik.py ile: eşleştir, ortalama fark, t (betimsel p), bootstrap %95 GA (B=10 000, seed 20261013)."""
    ortak, d, esz = I.eslestir(a, b)
    t = I.eslestirilmis_t(d)
    ga = I.bootstrap_ga(d, B=B, seed=seed)
    return {"n": t["n"], "ort_fark": t["ortalama"], "std_fark": t["std"], "ga_alt": ga["alt"], "ga_ust": ga["ust"],
            "p_t_betimsel": t["p"], "seed_pozitif": int((d > 0).sum()), "seed_negatif": int((d < 0).sum()),
            "eslesmeyen": len(esz["yalniz_a"]) + len(esz["yalniz_b"])}

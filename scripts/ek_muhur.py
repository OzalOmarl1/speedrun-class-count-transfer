# -*- coding: utf-8 -*-
"""
ek_muhur.py — EK ön-kayıt (hipotezler/EK-ONKAYIT-IN32-200.md) MÜHÜR aracı (mühür dışı; ana muhur.py DEĞİŞMEZ). ŞEF çalıştırır.

  "$PY" scripts/ek_muhur.py liste                 # mühürlenecek dosyalar + sha (yazmaz)
  "$PY" scripts/ek_muhur.py muhurle               # → sonuclar/muhur/EK-MUHUR-IN32.json + EK-MUHUR-IN32.txt (VARSA rc=2)
  "$PY" scripts/ek_muhur.py muhurle --ek-surum "<gerekçe>"   # §9 sapmasından sonra: eskisi EK-MUHUR-IN32.<zaman>.json olarak korunur
  "$PY" scripts/ek_muhur.py dogrula               # rc=0 bütün dosyalar aynı; rc=2 fark (ek_rakip_kos her koşumdan önce aynı denetimi yapar)
Ön koşul (muhurle): ana MUHUR.txt'deki kod/veri dosyaları (R JSON'ları, kalibrasyon, uygunluk, rakip_kos, portlar…) diskteki ile aynı
(ON-KAYIT-TASLAK.md hariç: §10-26 mühür-sonrası sapma satırlarıyla bilerek değişti); EK kalibrasyon kuyrukları üretilmiş olmalı.
"""
import argparse
import json
import platform
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import ek_veri_kayit as EK  # noqa: E402

SABIT = [
    "hipotezler/EK-ONKAYIT-IN32-200.md",
    "data/EK-data_manifest-in32.md",
    "scripts/ek_veri_kayit.py", "scripts/ek_rakip_kos.py", "scripts/ek_r_hyp_uret.py", "scripts/ek_kalibrasyon.py",
    "scripts/ek_k5_kuyruk_uret.py", "scripts/ek_veri_hazirla_imagenet32_ek.py", "scripts/ek_tahlil_in32.py", "scripts/ek_muhur.py",
    "scripts/testler/test_ek_in32.py", "scripts/ek_veri_manifest_in32.py",
    # çalışma anında kullanılan (ana mühürlü + mühürsüz) kod
    "scripts/rakip_kos.py", "scripts/r_hyp_uret.py", "scripts/butce_doldurucu.py", "scripts/b2_tpe.py", "scripts/istatistik.py",
    "scripts/k3_kuyruk_uret.py", "scripts/k4_kuyruk_uret.py", "scripts/k5_kuyruk_uret.py", "scripts/termal_denetim.py",
    "scripts/veri_ortak.py", "scripts/veri_hazirla_imagenet32.py", "scripts/veri_sizinti.py",
    "varyantlar/ortak/airbench94.py", "varyantlar/ortak/port_ortak.py", "varyantlar/ortak/veri_sozlesmesi.py",
    "varyantlar/H05_headlr/airbench94_headlr.py", "varyantlar/B2_birlesik/airbench94_b2.py",
    "sonuclar/kalibrasyon/butce_kalibrasyon.json", "sonuclar/kalibrasyon/hucre_uygunluk.json",
    "sonuclar/b2/c100_T94/dondurulmus.json", "sonuclar/muhur/B2_DONMUS_c100.json",
    "sonuclar/muhur/MUHUR.json", "sonuclar/muhur/MUHUR.txt",
]


def dosyalar():
    out = list(SABIT)
    for v in EK.EK_VERILER:
        out += [f"data/hazir/{v}/train.pt", f"data/hazir/{v}/test.pt", f"data/hazir/{v}/siniflar.txt", f"data/hazir/{v}/hazirlama.json",
                f"data/hazir/{v}/sizinti.json", f"data/splits/{v}_val.json"]
        k = EK.EK_VERILER[v][0].replace("_", "-")
        out += [f"kuyruk/ek-{k}-kal.jsonl", f"kuyruk/ek-{k}-kal.beklenti.json"]
    return out


def ana_muhur_denetimi():
    """MUHUR.txt satırları (ON-KAYIT-TASLAK.md hariç) diskteki ile aynı mı."""
    sorun = []
    for s in (WS / "sonuclar" / "muhur" / "MUHUR.txt").read_text(encoding="utf-8").splitlines():
        if not s.strip() or s.startswith("#"):
            continue
        sha, yol = s.split(None, 1)
        yol = yol.strip().lstrip("*")
        if yol == "hipotezler/ON-KAYIT-TASLAK.md":
            continue
        p = WS / yol
        if not p.is_file() or EK.sha256(p) != sha:
            sorun.append(f"ana mühürlü dosya değişti/yok: {yol}")
    return sorun


def kayitlar():
    out, eksik = [], []
    for y in dosyalar():
        p = WS / y
        if not p.is_file():
            eksik.append(y)
            continue
        out.append({"yol": y, "sha256": EK.sha256(p), "bayt": p.stat().st_size})
    return out, eksik


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    sp.add_parser("liste")
    m = sp.add_parser("muhurle")
    m.add_argument("--ek-surum", default=None, help="yeni sürüm gerekçesi (§9 sapma satırı yazılmış olmalı)")
    sp.add_parser("dogrula")
    a = p.parse_args(argv)
    j_yol, t_yol = EK.EK_MUHUR, EK.EK_MUHUR.with_suffix(".txt")
    if a.komut == "dogrula":
        s = EK.ek_muhur_sorunlari()
        print("EK MÜHÜR: TAMAM" if not s else "EK MÜHÜR SORUNLU:\n  " + "\n  ".join(s))
        return 0 if not s else 2
    kay, eksik = kayitlar()
    if a.komut == "liste":
        for k in kay:
            print(f"{k['sha256']}  {k['yol']}")
        for y in eksik:
            print(f"EKSİK  {y}")
        return 0 if not eksik else 2
    if eksik:
        print(f"[ek_muhur] REDDEDİLDİ rc=2: eksik dosya {eksik}", file=sys.stderr)
        return 2
    ana = ana_muhur_denetimi()
    if ana:
        print("[ek_muhur] REDDEDİLDİ rc=2: " + "; ".join(ana), file=sys.stderr)
        return 2
    onceki = None
    if j_yol.exists():
        if not a.ek_surum:
            print(f"[ek_muhur] REDDEDİLDİ rc=2: {j_yol} var (mühür üzerine yazılmaz; sapma sonrası --ek-surum)", file=sys.stderr)
            return 2
        z = datetime.now().strftime("%Y%m%d-%H%M%S")
        onceki = j_yol.with_name(f"EK-MUHUR-IN32.{z}.json")
        shutil.copy2(j_yol, onceki)
        shutil.copy2(t_yol, t_yol.with_name(f"EK-MUHUR-IN32.{z}.txt"))
    j = {"sema": "ek_muhur/1", "durum": "MUHURLENDI", "zaman": datetime.now().isoformat(timespec="seconds"), "makine": platform.node(),
         "on_kayit": "hipotezler/EK-ONKAYIT-IN32-200.md", "ek_surum_gerekce": a.ek_surum,
         "onceki": None if onceki is None else str(onceki.relative_to(WS)).replace("\\", "/"),
         "veriler": {v: dict(zip(("K", "n_egitim", "n_val", "n_test"), EK.boyut(v))) for v in EK.EK_VERILER},
         "dosyalar": kay}
    j_yol.write_text(json.dumps(j, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    t_yol.write_text(f"# EK MÜHÜR — {j['zaman']}; doğrulama: cd $WS && sha256sum -c sonuclar/muhur/EK-MUHUR-IN32.txt\n"
                     + "".join(f"{k['sha256']}  {k['yol']}\n" for k in kay), encoding="utf-8")
    print(f"EK MÜHÜRLENDİ {j['zaman']}: {len(kay)} dosya → {j_yol}")
    print(f"EK-ONKAYIT sha256 {next(k['sha256'] for k in kay if k['yol'] == j['on_kayit'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

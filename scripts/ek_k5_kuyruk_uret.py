# -*- coding: utf-8 -*-
"""
ek_k5_kuyruk_uret.py — EK ön-kayıt (hipotezler/EK-ONKAYIT-IN32-200.md §7) final kuyruklarını mühürlü k5_kuyruk_uret.py'nin
FONKSİYONLARIYLA üretir (mühür dışı sarmalayıcı; k5_kuyruk_uret.py ve mevcut kuyruk/ dosyaları DEĞİŞMEZ). HİÇBİR ŞEY BAŞLATMAZ.

Kayıt (ek_veri_kayit.kaydet_k5): VERI_KISA/KISA_AD/N_DEGER_TEST/ALT_SANS + r_hyp_uret.VERI_TANIM + butce_doldurucu.VERI_BOYUT +
EK kalibrasyon yaması; satır komutları scripts/ek_rakip_kos.py (EK mühür denetimi) ile.
Kollar AYNEN k5_kuyruk_uret: _b0_hucre (9.9 ep), _r_hucre (r_hyp_uret, aday B, Φ_T n_deger = test), _b2_hucre (T_94 donmuş B2,
akt_ad=True). Hepsi --bolum test --egitim-kumesi split --konsol-maske, kural {"nan_kes": false, "sabit_sn": 600}.

  "$PY" scripts/ek_k5_kuyruk_uret.py hedef-b0 --veri in32_50|in32_200 [--sure-tekrar 2003]  → kuyruk/ek-<v>-b0(.beklenti).json(l)
  "$PY" scripts/ek_k5_kuyruk_uret.py t-hedef  --veri in32_50|in32_200                        → T_94^h (yalnız süre alanları)
  "$PY" scripts/ek_k5_kuyruk_uret.py hedef    --veri in32_50|in32_200                        → kuyruk/ek-<v>(.beklenti).json(l)
  "$PY" scripts/ek_k5_kuyruk_uret.py denetle  --kuyruk ek-in32-50 [--dogruluk]               → süre bandı + termal (+ doğruluk G/İ)
  KURU TEST (CPU): ... --kuru-test --cikti-dir <WS/kuyruk DIŞI> [--T-hedef-kuru 72.8]
Ön koşullar (gerçek üretim; aksi rc=2): EK mühür geçerli (ek_muhur dogrula); EK kalibrasyon dosyası durum OLCULMUS; ana MUHUR.json
(k5_kuyruk_uret.muhur_oku: R JSON / kalibrasyon sha denetimleri) ve B2 donmuş c100_T94.
Beklenti: ana k5 hedef beklentisinden FARKI — son aşamada test_acc kuralları YOK (şef: maskeli hedef; doğruluk denetimi yalnız bütün
EK kuyrukları bitince `denetle --dogruluk`, GEÇTİ/İHLAL).
"""
import argparse
import copy
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import ek_veri_kayit as EK  # noqa: E402

KUYRUK_DIR = WS / "kuyruk"
OZET = "ek_uretim_ozeti.json"


def kuyruk_ad(veri, ek=""):
    return f"ek-{EK.EK_VERILER[EK.veri_adi(veri)][0].replace('_', '-')}{ek}"


def _yeniden_adlandir(Q, veri):
    K5 = EK.kaydet_k5()
    kisa = K5.KISA_AD[EK.veri_adi(veri)]
    out = {}
    for ad, deger in Q.items():
        assert ad.startswith(f"k5-{kisa}"), ad
        out[kuyruk_ad(veri, ad[len(f"k5-{kisa}"):])] = deger
    return out


def _acc_kurali_cikar(bek):
    b = copy.deepcopy(bek)
    for a in b["asama"].values():
        a["kurallar"] = [k for k in a["kurallar"] if not str(k.get("metrik", "")).startswith("test_")]
        a["aciklama"] = a["aciklama"].replace("(doğruluk kuralları dahil) ", "")
    b["_aciklama"] += (" | EK (hipotezler/EK-ONKAYIT-IN32-200.md §7): beklentide test_acc kuralı YOK (hedef maskeli); doğruluk denetimi "
                       "YALNIZ bütün EK kuyrukları bitince `ek_k5_kuyruk_uret.py denetle --kuyruk <ad> --dogruluk` (GEÇTİ/İHLAL).")
    return b


def baglam(kuru_test=False):
    K5 = EK.kaydet_k5()
    R = sys.modules["r_hyp_uret"]
    tablo = R.tablo_yukle(K5.KALIBRASYON)
    ctx = K5.muhur_oku(K5.MUHUR, "B", kuru_test, K5.KALIBRASYON, tablo=tablo)
    b2 = K5.b2_donmus_oku(WS / "sonuclar" / "b2", ctx, tablo)
    return K5, ctx, b2, tablo


def on_kosul(veri, kuru_test):
    s = []
    if not kuru_test:
        s += EK.ek_muhur_sorunlari()
    j = EK.ek_kal_oku(veri)
    if not j:
        s.append(f"EK kalibrasyon yok: {EK.kal_yolu(veri)} (önce ek-*-kal kuyruğu + `ek_kalibrasyon.py uydur`)")
    elif j.get("durum") != "OLCULMUS":
        s.append(f"EK kalibrasyon durumu {j.get('durum')}: {j.get('sorunlar')} → DUR + şef")
    elif j.get("KURU") and not kuru_test:
        s.append("EK kalibrasyon dosyası KURU (test) — gerçek üretimde kullanılamaz")
    return s


def t_hedef_oku(veri, kok=WS, kuru=False):
    """ek-<v>-b0* kuyruklarının B0 2000–2004 koşumlarından T_94^h (k5_kuyruk_uret.t_hedef_oku ile aynı kural; yalnız süre alanları)."""
    K5 = EK.kaydet_k5()
    veri = EK.veri_adi(veri)
    on = ("KURU_" if kuru else "") + f"B0_FINAL_{K5.KISA_AD[veri]}_T94h"
    S = tuple(range(K5.SEED_HEDEF, K5.SEED_HEDEF + K5.N_HEDEF_ILK))
    bul = {s: {"orj": [], "tekrar": []} for s in S}
    for d in sorted((Path(kok) / "runs").glob("*/")):
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            j = json.loads((d / ".done").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not str(c.get("kuyruk", "")).startswith(kuyruk_ad(veri, "-b0")):
            continue
        vy, s = c.get("varyant"), int(c.get("seed", -1))
        if s not in bul or vy not in (on, on + "_suretekrar") or j.get("rc") != 0:
            continue
        m = j.get("metrics") or {}
        bul[s]["tekrar" if vy.endswith("_suretekrar") else "orj"].append(
            {"run": d.name, "sure": m.get("egitim_sure_sn"), "sure_gecerli": m.get("sure_gecerli")})
    secim, eksik = {}, []
    for s in S:
        aday = [k for k in bul[s]["orj"] + bul[s]["tekrar"]
                if k["sure_gecerli"] == 1 and isinstance(k["sure"], (int, float)) and math.isfinite(k["sure"])]
        if not bul[s]["orj"]:
            eksik.append(f"s{s}: rc=0 orijinal koşum yok")
        elif not aday:
            eksik.append(f"s{s}: sure_gecerli=1 koşum yok → `hedef-b0 --veri {K5.KISA_AD[veri]} --sure-tekrar {s}`")
        else:
            secim[s] = aday[0]
    if eksik:
        raise K5.Ret(f"T_94^{K5.KISA_AD[veri]} hesaplanamaz: " + "; ".join(eksik))
    return {"T": float(median(secim[s]["sure"] for s in S)), "seed": {s: secim[s] for s in S},
            "tanim": f"medyan egitim_sure_sn, B0 seed {S[0]}–{S[-1]}, sure_gecerli=1 (EK §4 = ON-KAYIT §4)"}


def yaz(Q, cikti_dir, uzerine_yaz, kuru, ek):
    import k3_kuyruk_uret as K3
    import k4_kuyruk_uret as K4
    K5 = EK.kaydet_k5()
    oz = {"uretim": datetime.now().isoformat(timespec="seconds"), "betik": "scripts/ek_k5_kuyruk_uret.py", **ek, "kuyruklar": {}}
    planlar = []
    for ad, (sat, bek, _) in Q.items():
        o = K5.ozet(sat)
        if cikti_dir is not None:
            plan, red, durum, bdurum, sha = K4._plan(ad, sat, bek, cikti_dir, uzerine_yaz)
            if red:
                raise K5.Ret("; ".join(red))
            planlar += plan
            o.update(durum=durum, beklenti_durum=bdurum, sha256=sha)
        oz["kuyruklar"][ad] = o
    if cikti_dir is not None and not kuru:
        for yol, metin in planlar:
            K3.atomik_yaz(yol, metin)
        oy = Path(cikti_dir) / OZET
        eski = json.loads(oy.read_text(encoding="utf-8")) if oy.exists() else {}
        eski.setdefault("kuyruklar", {}).update(oz["kuyruklar"])
        eski.setdefault("gecmis", []).append({k: v for k, v in oz.items() if k != "kuyruklar"})
        K3.atomik_yaz(oy, json.dumps(eski, ensure_ascii=False, indent=2) + "\n")
    oz["yazildi"] = bool(cikti_dir is not None and not kuru)
    return oz


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    hb, h, th, dn = sp.add_parser("hedef-b0"), sp.add_parser("hedef"), sp.add_parser("t-hedef"), sp.add_parser("denetle")
    for x in (hb, h, th):
        x.add_argument("--veri", required=True, choices=sorted(EK.KISA))
        x.add_argument("--kuru-test", action="store_true")
    for x in (hb, h):
        x.add_argument("--cikti-dir", default=None)
        x.add_argument("--uzerine-yaz", action="store_true")
        x.add_argument("--kuru", action="store_true")
    hb.add_argument("--sure-tekrar", default="")
    h.add_argument("--T-hedef-kuru", type=float, default=None)
    dn.add_argument("--kuyruk", required=True)
    dn.add_argument("--dogruluk", action="store_true")
    a = p.parse_args(argv)
    K5 = EK.kaydet_k5()
    try:
        if a.komut == "denetle":
            r = K5.denetle(WS, a.kuyruk, a.dogruluk, KUYRUK_DIR)
            kotu = [x for x in r["kosum"] if x["sorun"]]
            for x in kotu:
                print(f"  {x['varyant']:<34} s{x['seed']:<5} rc={x['rc']}  " + "; ".join(x["sorun"]))
            print(f"{len(r['kosum'])} koşum, {len(kotu)} sorunlu, {len(r['eksik'])} eksik satır")
            return 1 if kotu or r["eksik"] else 0
        veri = EK.veri_adi(a.veri)
        if a.komut == "t-hedef":
            r = t_hedef_oku(veri, kuru=a.kuru_test)
            print(f"T_94^{a.veri} = {r['T']:.4f} s ({r['tanim']})")
            for s, x in r["seed"].items():
                print(f"  s{s}  {x['sure']:.3f} s  {x['run']}")
            return 0
        if a.kuru_test and a.cikti_dir and K5._altinda(a.cikti_dir, KUYRUK_DIR):
            raise K5.Ret("--kuru-test çıktısı WS/kuyruk/ altına YAZILAMAZ")
        sorun = on_kosul(veri, a.kuru_test)
        if sorun:
            raise K5.Ret("ÖN KOŞUL: " + " | ".join(sorun))
        K5_, ctx, b2, tablo = baglam(a.kuru_test)
        cd = Path(a.cikti_dir) if a.cikti_dir else (None if a.kuru_test else KUYRUK_DIR)
        ek = {"veri": veri, "ek_kalibrasyon": str(EK.kal_yolu(veri)), "ek_kalibrasyon_sha256": EK.sha256(EK.kal_yolu(veri)),
              "ek_muhur": None if a.kuru_test else EK.sha256(EK.EK_MUHUR), "KURU": bool(a.kuru_test),
              "b2_donmus": {g: {"yol": x["yol"], "sha256": x["sha256"]} for g, x in b2.items() if g == "g1"}}
        if a.komut == "hedef-b0":
            st = tuple(int(x) for x in a.sure_tekrar.split(",") if x.strip())
            Q = _yeniden_adlandir(K5.kur_hedef_b0(ctx, veri, tablo, K5.PY_VARSAYILAN, "test", st), veri)
        else:
            if a.T_hedef_kuru is not None:
                if not a.kuru_test:
                    raise K5.Ret("--T-hedef-kuru yalnız --kuru-test ile")
                tk = {"T": float(a.T_hedef_kuru), "tanim": "KURU: elle verilen T (ölçüm DEĞİL)"}
            else:
                tk = t_hedef_oku(veri, kuru=a.kuru_test)
            ek["T94_hedef"] = tk
            Q = _yeniden_adlandir(K5.kur_hedef(ctx, b2, veri, tk["T"], tablo, K5.PY_VARSAYILAN, "test"), veri)
            Q = {ad: (s, _acc_kurali_cikar(b), H) for ad, (s, b, H) in Q.items()}
        oz = yaz(Q, cd, a.uzerine_yaz, a.kuru, ek)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in ("Ret", "RHatasi", "Durdur", "KalibrasyonHatasi", "ButceHatasi", "UygunlukHatasi", "EkHata", "KeyError"):
            print(f"[ek_k5_kuyruk_uret] REDDEDİLDİ (rc=2): {getattr(e, 'neden', e)}", file=sys.stderr)
            return 2
        raise
    for ad, o in oz["kuyruklar"].items():
        asa = ", ".join(f"a{k}={x['satir']}" for k, x in o["asama"].items())
        print(f"{ad:<22} {o['satir']:>4} satır ({asa})  ~{o['duvar_gpu_sa']:.2f} GPU-sa  kuyruk:{o.get('durum')} beklenti:{o.get('beklenti_durum')}")
        for v, x in o["varyant"].items():
            print(f"    {v:<36} n={x['n']:<3} seed {x['seed']}  aşama {x['asama']}")
    if "T94_hedef" in ek:
        print(f"T_94^hedef = {ek['T94_hedef']['T']:.4f} s ({ek['T94_hedef']['tanim']})")
    print("yazıldı (BAŞLATILMADI)" if oz["yazildi"] else "hiçbir şey yazılmadı")
    return 0


if __name__ == "__main__":
    sys.exit(main())

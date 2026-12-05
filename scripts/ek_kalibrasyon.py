# -*- coding: utf-8 -*-
"""
ek_kalibrasyon.py — EK ön-kayıt §3: imagenet32_50 / imagenet32_200 için bellek-uygunluk + eksik t_sabit kalibrasyonu (mühür dışı).
Mühürlü butce_kalibrasyon.json / hucre_uygunluk.json DEĞİŞMEZ; sonuç AYRI dosyaya yazılır:
  sonuclar/kalibrasyon/ek_in32_{50,200}_kalibrasyon.json   (ek_veri_kayit yaması doldurucuya bu dosyadan okutur)

  kuyruk  --veri in32_50|in32_200|hepsi [--cikti-dir WS/kuyruk] [--uzerine-yaz] [--kuru]
          → kuyruk/ek-<kisa>-kal.jsonl + .beklenti.json (HİÇBİR ŞEY BAŞLATMAZ). Satırlar K3 KAL2 yoklama satırlarıyla AYNI biçimde
            (k3_kuyruk_uret._kal_satir: airbench94_b2 varyantı, val, seed 0, --isinma-birak, --dogruluk-gizle, tta 2, 3 epoch),
            komut scripts/ek_rakip_kos.py (EK mühür denetimi). Hücreler {1×1024, 1×512, 0.75×512, 0.75×1024} × 2 tekrar:
            aşama 1 = 1×1024 (duman), aşama 2 = kalan tekrar-1, aşama 3 = tekrar-2 ters sırada (termal kayma dengesi).
  uydur   --veri in32_50|in32_200 [--uzerine-yaz]
          → uygunluk: butce_doldurucu.uygunluk_tablosu(uygunluk_olcumleri(runs, '^(KAL2_|EKKAL_)')) (KAL2 ile AYNI yöntem/eşik),
            yalnız bu verinin hücreleri alınır; t_sabit: mühürlü tabloda (w, tta 2, n_deger) yoksa medyan(egitim_sure_sn −
            t_adim_mühürlü·adim) (EKKAL, sure_gecerli=1). KABUL: her geçerli EKKAL koşumunda |öngörü/ölçüm − 1| ≤ 0.05 ve B0 hücresi
            (1×1024) uygun; aksi → durum "RED" (kuyruk üreticileri rc=2 → DUR + şef; IN32-200 B0 için EK §1.2 geri düşüşü).
"""
import argparse
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import ek_veri_kayit as EK  # noqa: E402

HUCRELER = ((1.0, 1024), (1.0, 512), (0.75, 512), (0.75, 1024))
B0_HUCRE = (1.0, 1024)
TTA, EPOCH = 2, 3.0
SEED = 0
TOL = 0.05
DESEN_UYGUNLUK = r"^(KAL2_|EKKAL_)"


def onek(veri):
    return f"EKKAL_{EK.EK_VERILER[EK.veri_adi(veri)][0]}_"


def kuyruk_adi(veri):
    return f"ek-{EK.EK_VERILER[EK.veri_adi(veri)][0].replace('_', '-')}-kal"


def satirlar(veri, py=None):
    K3 = EK.kaydet_k3()
    veri = EK.veri_adi(veri)
    py = py or K3.PY_VARSAYILAN
    kw = dict(onek=onek(veri), birak=True, gizle=True, veri=veri,
              etiket_ek=" | EK ön-kayıt §3: bellek-uygunluk + t_sabit yoklaması (--isinma-birak --dogruluk-gizle; ek_rakip_kos)")
    out = []
    for i, (w, B) in enumerate(HUCRELER):
        out.append(K3._kal_satir(py, False, w, B, TTA, EPOCH, asama=1 if i == 0 else 2, tekrar=1, **kw))
    for w, B in reversed(HUCRELER):
        out.append(K3._kal_satir(py, False, w, B, TTA, EPOCH, asama=3, tekrar=2, **kw))
    for j in out:
        j["hipotez"] = "EK-IN32"
        j["veri"] = veri
        j["tur"] = "EKKAL"
    return out


def beklenti(veri, sat):
    veri = EK.veri_adi(veri)
    n_as = {a: sum(1 for j in sat if j["asama"] == a) for a in (1, 2, 3)}
    sonlu = {"tur": "sonlu", "kaynak": "mekanik: metrik sonlu olmalı (NaN/Inf = ıraksama/hata)"}
    saglik = {"tur": "aralik", "alt": 1.0, "ust": 1.0,
              "kaynak": "mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): saglik_ok = (TTA val doğruluğu > 0.02) köprüde hesaplanır, SAYI "
                        "hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı"}
    sure = {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": 600,
            "kaynak": "mekanik: CUDA-event süresi pozitif ve bekçi sınırı içinde (3 epoch yoklaması ≤ ~60 s beklenir; 600 = asılma)"}
    termal = {"tur": "ikincil_aralik", "metrik": "sure_gecerli", "alt": 1, "ust": 1,
              "kaynak": "ON-KAYIT §8: süre kalibrasyonu yalnız sure_gecerli=1 koşumlardan; 0 → aynı satır yeniden (termal/başka süreç)"}

    def mn(n):
        return {"tur": "min_kosum", "n": n, "kaynak": "mekanik: aşamadaki satır sayısı kadar başarılı koşum"}

    asama = {"1": {"aciklama": "duman: 1×1024 tekrar 1 (B0 hücresi)", "kurallar": [sonlu, saglik, sure, termal, mn(n_as[1])]},
             "2": {"aciklama": "kalan hücreler tekrar 1", "kurallar": [sonlu, saglik, sure, termal, mn(n_as[2])]},
             "3": {"aciklama": "tekrar 2 ters sırada (SON aşama → kuyruk kapı koşmaz; şef `ek_kalibrasyon.py uydur` kabulünü okur)",
                   "kurallar": [sonlu, saglik, sure, mn(n_as[3])]}}
    return {"_aciklama": f"ÖN-KAYIT (EK §3; deney-yürütücü 2026-10-27; koşumdan ÖNCE, sonra DEĞİŞTİRİLMEZ): {veri} bellek-uygunluk + t_sabit "
                         "yoklaması, K3 KAL2 hedef yoklamalarıyla aynı satır biçimi. BÜTÜN satırlar --dogruluk-gizle (kapı metriği saglik_ok). "
                         "Yavaş/uygun olmayan hücre kapıyı DURDURMAZ — o bir ölçüm sonucudur (uygunluk kuralı uydur'da).",
            "metrik": "saglik_ok", "yon": "max", "asama": asama}


def kuyruk_yaz(veriler, cikti_dir, uzerine_yaz=False, kuru=False):
    import k3_kuyruk_uret as K3
    import k4_kuyruk_uret as K4
    planlar, ozet = [], {}
    for v in veriler:
        ad = kuyruk_adi(v)
        sat = satirlar(v)
        bek = beklenti(v, sat)
        plan, red, durum, bdurum, sha = K4._plan(ad, sat, bek, cikti_dir, uzerine_yaz)
        if red:
            raise K3.Ret("; ".join(red))
        planlar += plan
        ozet[ad] = {"satir": len(sat), "durum": durum, "beklenti_durum": bdurum, "sha256": sha,
                    "tahmin_duvar_sa": round(sum(K3.tahmin_sn(j, 60.0) for j in sat) / 3600, 3)}
    if not kuru:
        for yol, metin in planlar:
            K3.atomik_yaz(yol, metin)
    return ozet


# ───────────── uydur ─────────────
def _oku(d):
    try:
        return (json.loads((d / "config.json").read_text(encoding="utf-8")), json.loads((d / ".done").read_text(encoding="utf-8")),
                json.loads((d / "metrics.json").read_text(encoding="utf-8")), json.loads((d / "meta.json").read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, NotADirectoryError):
        return None


def uydur(veri, kok=WS):
    BD = EK.kaydet_doldurucu()
    veri = EK.veri_adi(veri)
    runs = Path(kok) / "runs"
    olc = BD.uygunluk_olcumleri(runs, DESEN_UYGUNLUK)
    tab = BD.uygunluk_tablosu(olc)
    hucre = [h for h in tab["hucreler"] if h["veri"] == veri]
    muhurlu = json.loads((EK.KAL_DIR / "hucre_uygunluk.json").read_text(encoding="utf-8"))
    yeni = {(h["veri"], round(h["genislik_carpani"], 6), h["batch_size"]): h["uygun"] for h in tab["hucreler"]}
    fark = [f"{h['veri']} w{h['genislik_carpani']:g} B{h['batch_size']}: mühürlü {h['uygun']} → yeniden {yeni.get(k)}"
            for h in muhurlu["hucreler"]
            for k in [(h["veri"], round(h["genislik_carpani"], 6), h["batch_size"])] if yeni.get(k) != h["uygun"]]
    tb = BD.KalibrasyonTablosu.yukle(EK.MUHURLU_KAL)
    if EK.sha256(EK.MUHURLU_KAL) != EK.MUHURLU_KAL_SHA:
        raise EK.EkHata("mühürlü kalibrasyon dosyası değişmiş")
    kos = []
    rx = onek(veri)
    for d in sorted(runs.iterdir()):
        x = _oku(d)
        if not x:
            continue
        c, dn, m, meta = x
        if not str(c.get("varyant", "")).startswith(rx) or dn.get("rc") != 0:
            continue
        if any(k.startswith("test_") or k.startswith("val_acc") for k in m):
            raise EK.EkHata(f"{d.name}: doğruluk anahtarı var (gizleme bozuk) — DUR")
        h = meta["hyp_etkin"]
        w = h["net"]["widths"]["block3"] / BD.TABAN_GENISLIK["block3"]
        kos.append({"run": d.name, "w": w, "B": int(h["opt"]["batch_size"]), "tta": int(m["tta_level"]), "n_deger": int(m["n_deger"]),
                    "adim": int(m["adim"]), "sure": float(m["egitim_sure_sn"]), "gecerli": int(m.get("sure_gecerli", 0)),
                    "ayrilan_oran": (m.get("gpu_bellek_ayrilan_tepe_mb") or 0) / (m.get("gpu_toplam_mb") or 1)})
    sorun = []
    gec = [k for k in kos if k["gecerli"] == 1]
    sabit = []
    nd = EK.boyut(veri, kok)[2]
    for w in sorted({k["w"] for k in kos}):
        muhurde = any(BD._esit(g["genislik_carpani"], w) and int(g["tta_level"]) == TTA and int(g["n_deger"]) == nd for g in tb.veri["sabit"])
        if muhurde:
            continue
        r = [k["sure"] - tb.t_adim(k["w"], k["B"]) * k["adim"] for k in gec if BD._esit(k["w"], w)]
        if not r:
            sorun.append(f"w{w:g}: t_sabit için sure_gecerli=1 EKKAL koşumu yok")
            continue
        ts = statistics.median(r)
        if ts < 0:
            sorun.append(f"w{w:g}: negatif t_sabit {ts:.4f}")
        sabit.append({"genislik_carpani": w, "tta_level": TTA, "n_deger": nd, "t_sabit_sn": ts, "n_olcum": len(r),
                      "kaynak": "ek_kalibrasyon: medyan(egitim_sure_sn − t_adim_mühürlü·adim), EKKAL sure_gecerli=1"})

    def ts_bul(w):
        for g in tb.veri["sabit"] + sabit:
            if BD._esit(g["genislik_carpani"], w) and int(g["tta_level"]) == TTA and int(g["n_deger"]) == nd:
                return float(g["t_sabit_sn"])
        return None

    dogrulama = []
    for k in gec:
        ts = ts_bul(k["w"])
        if ts is None:
            continue
        on = ts + tb.t_adim(k["w"], k["B"]) * k["adim"]
        dogrulama.append({**k, "ongoru": on, "bagil": on / k["sure"] - 1})
    if not dogrulama:
        sorun.append("süre doğrulaması için geçerli koşum yok")
    kotu = [x for x in dogrulama if abs(x["bagil"]) > TOL]
    if kotu:
        sorun.append(f"{len(kotu)} koşumda |öngörü/ölçüm − 1| > {TOL}: " + ", ".join(f"{x['run']} {x['bagil']:+.3f}" for x in kotu[:4]))
    b0 = next((h for h in hucre if BD._esit(h["genislik_carpani"], B0_HUCRE[0]) and h["batch_size"] == B0_HUCRE[1]), None)
    if not b0 or b0["uygun"] is not True:
        sorun.append("B0 hücresi 1×1024 bellek-uygun DEĞİL ya da ölçülmedi → DUR + şef (IN32-200: EK §1.2 geri düşüşü)")
    eksik = [f"{w:g}×{B}" for w, B in HUCRELER if not any(BD._esit(h["genislik_carpani"], w) and h["batch_size"] == B
                                                         and h.get("olcum") for h in hucre)]
    if eksik:
        sorun.append(f"ölçülmemiş gerekli hücre: {eksik}")
    return {"sema": "ek_kalibrasyon/1", "veri": veri, "durum": "RED" if sorun else "OLCULMUS", "sorunlar": sorun,
            "zaman": datetime.now().isoformat(timespec="seconds"), "temel_kalibrasyon": str(EK.MUHURLU_KAL.relative_to(WS)).replace("\\", "/"),
            "temel_kalibrasyon_sha256": EK.MUHURLU_KAL_SHA, "uygunluk_desen": DESEN_UYGUNLUK, "esik": tab["esik"],
            "uygunluk": {"kural": tab["kural"], "hucreler": hucre}, "sabit": sabit,
            "t_dogrulama": {"tol": TOL, "n": len(dogrulama), "maks_bagil": max((abs(x["bagil"]) for x in dogrulama), default=None),
                            "kosumlar": dogrulama},
            "kosum_sayisi": {"rc0": len(kos), "sure_gecerli": len(gec)},
            "muhurlu_hucre_farki_yeniden_hesapta": fark,
            "not": "mühürlü hucre_uygunluk.json KULLANILMAYA DEVAM EDER (ana veriler); 'muhurlu_hucre_farki' yalnız yöntem tutarlılığı bilgisidir"}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    k = sp.add_parser("kuyruk")
    k.add_argument("--veri", required=True, choices=sorted(EK.KISA) + ["hepsi"])
    k.add_argument("--cikti-dir", default=str(WS / "kuyruk"))
    k.add_argument("--uzerine-yaz", action="store_true")
    k.add_argument("--kuru", action="store_true")
    u = sp.add_parser("uydur")
    u.add_argument("--veri", required=True, choices=sorted(EK.KISA))
    u.add_argument("--kok", default=str(WS))
    u.add_argument("--uzerine-yaz", action="store_true")
    a = p.parse_args(argv)
    try:
        if a.komut == "kuyruk":
            vs = sorted(EK.KISA, key=lambda x: EK.EK_VERILER[EK.KISA[x]][1]) if a.veri == "hepsi" else [a.veri]
            oz = kuyruk_yaz(vs, a.cikti_dir, a.uzerine_yaz, a.kuru)
            for ad, o in oz.items():
                print(f"{ad:<18} {o['satir']} satır  kuyruk:{o['durum']}  beklenti:{o['beklenti_durum']}  sha {o['sha256'][:16]}  "
                      f"~{o['tahmin_duvar_sa']:.2f} GPU-sa")
            print("hiçbir şey yazılmadı (kuru)" if a.kuru else f"yazıldı → {a.cikti_dir} (BAŞLATILMADI)")
            return 0
        r = uydur(a.veri, a.kok)
        y = EK.kal_yolu(a.veri)
        if y.exists() and not a.uzerine_yaz:
            print(f"[ek_kalibrasyon] REDDEDİLDİ rc=2: {y} var (üzerine yazılmaz; --uzerine-yaz yalnız §9 sapma kaydıyla)", file=sys.stderr)
            return 2
        y.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{y}: durum {r['durum']}; hücreler: " + ", ".join(f"{h['genislik_carpani']:g}×{h['batch_size']}="
                                                              f"{'EVET' if h['uygun'] else 'HAYIR'}" for h in r["uygunluk"]["hucreler"]))
        print(f"  t_sabit ek: {[(s['genislik_carpani'], round(s['t_sabit_sn'], 4)) for s in r['sabit']]}; süre doğrulama maks "
              f"{r['t_dogrulama']['maks_bagil']}; sorunlar: {r['sorunlar'] or 'yok'}")
        return 0 if r["durum"] == "OLCULMUS" else 1
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in ("Ret", "EkHata", "KalibrasyonHatasi", "UygunlukHatasi"):
            print(f"[ek_kalibrasyon] REDDEDİLDİ (rc=2): {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""
kal_teshis_analiz.py — K3 kalibrasyon teşhisi (rakip/K3-KAL-TESHIS.md §B) için SALT-OKUR analiz. torch YOK, GPU YOK.

  "$PY" scripts/kal_teshis_analiz.py tablo  [--desen '^KAL_']                       # KAL/B0 epoch-düzeyi tablo
  "$PY" scripts/kal_teshis_analiz.py teshis [--cikti sonuclar/k3-kal-teshis.md]     # TES_* koşumları + ön-kayıtlı kararlar

Epoch süreleri rakibin kendi tablosundan (stdout.log: kümülatif CUDA-event süresi, epoch-içi değerlendirme hariç) okunur;
ilk epoch whitening init'i içerir. 'tek/çift oranı' = tek epoch'ların (1,3,..) ms/adım medyanı ÷ çift epoch'ların (2,4,..; 0 hariç).
KARAR EŞİKLERİ (§B'de koşumdan ÖNCE yazıldı; burada sabit):
  E_ORAN = 1.10  tek/çift oranı ≤ → "parite cezası yok"
  E_NORMAL = 1.15  ms/adım ≤ E_NORMAL × referans (aynı w/B'nin normal hücre değeri) → "normal hız"
  E_DEGISMEZ = 0.01  normal hücrede |S_TES/S_KAL − 1| ≤ → "--isinma-birak süreyi değiştirmiyor"
  E_PAYLASIM_MB = 256  WDDM süreç 'Shared Usage' artışı > → "sistem belleğine taşma var"
"""
import argparse
import json
import re
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
E_ORAN, E_NORMAL, E_DEGISMEZ, E_PAYLASIM_MB = 1.10, 1.15, 0.01, 256
# Normal-hız referansları (ms/adım; KAL 2026-10-18/19, anomalisiz hücrelerin epoch medyanı; w2 b1024 = çift epoch'lar)
REF_MS = {(0.75, 1024): 92, (1.0, 1024): 124, (1.5, 1024): 238, (2.0, 1024): 329, (1.0, 512): 57, (1.5, 512): 104,
          (2.0, 512): 145, (0.75, 2048): 225, (1.0, 2048): 284}
REF_SURE = {"TES_T01": 16.56, "TES_T07": 33.13}            # KAL eşleri: w1 b1024 t2 e3 (CIFAR), Tiny w1 b1024 t0 e3
REF_AB95_EPOCH_S = 11.5                                     # B0_ab95 çift epoch (s); tek epoch'lar ≥3: ~20 s
SATIR = re.compile(r"^\|\s*(\S*)\s*\|\s*(\S+)\s*\|.*\|\s*([\d.]+)\s*\|\s*$")


def _json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def epoch_sureleri(stdout_log):
    """Ölçülen koşumun epoch başına süresi (s) — ısınma tablosu atlanır, 'eval' satırları hariç."""
    bolum, onceki, out = "warm", 0.0, []
    for ln in Path(stdout_log).read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("-----"):
            bolum = "olc" if bolum == "warm" else "son"
            continue
        m = SATIR.match(ln)
        if not m or bolum != "olc" or m.group(2) == "eval":
            continue
        t = float(m.group(3))
        out.append(t - onceki)
        onceki = t
    return out


def kosum_oku(d):
    cfg, m, meta, done = (_json(d / f) for f in ("config.json", "metrics.json", "meta.json", ".done"))
    if not cfg:
        return None
    r = {"run": d.name, "varyant": cfg.get("varyant", ""), "rc": (done or {}).get("rc"), "m": m or {}, "meta": meta or {}}
    h = (meta or {}).get("hyp_etkin") or {}
    try:
        r["w"] = h["net"]["widths"]["block3"] / 256
        r["B"] = int(h["opt"]["batch_size"])
    except (KeyError, TypeError):
        r["w"], r["B"] = None, None
    n = (m or {}).get("n_egitim") or ((meta or {}).get("veri") or {}).get("n_egitim")
    ep = epoch_sureleri(d / "stdout.log") if (d / "stdout.log").exists() else []   # kesilmiş koşumda tamamlanan epoch'lar
    ape = (n // r["B"]) if (n and r["B"]) else None
    adim = (m or {}).get("adim")
    ms = []
    for i, s in enumerate(ep):
        a = ape
        if ape and adim and i == len(ep) - 1:
            a = adim - ape * (len(ep) - 1)                  # son (kesirli) epoch
        if a:
            ms.append(1000 * s / a)
    r["ep_s"], r["ep_ms"] = ep, ms
    cift = [x for i, x in enumerate(ms) if i % 2 == 0 and i > 0]
    tek = [x for i, x in enumerate(ms) if i % 2 == 1]
    r["ms_cift"] = st.median(cift) if cift else None
    r["ms_tek"] = st.median(tek) if tek else None
    r["oran"] = (r["ms_tek"] / r["ms_cift"]) if (r["ms_tek"] and r["ms_cift"]) else None
    r["ms_med"] = st.median(ms[1:] or ms) if ms else None
    # donanım izi
    iz = []
    if (d / "donanim_iz.jsonl").exists():
        for ln in (d / "donanim_iz.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                iz.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    pay = [k["wddm"]["surec_paylasim_mb"] for k in iz if k.get("wddm")]
    ozel = [k["wddm"]["surec_ozel_mb"] for k in iz if k.get("wddm")]
    r["paylasim_maks_mb"] = max(pay) if pay else None
    r["paylasim_min_mb"] = min(pay) if pay else None
    r["ozel_maks_mb"] = max(ozel) if ozel else None

    def _f(k, a):
        try:
            return float(k["nvsmi"][a])
        except (KeyError, TypeError, ValueError):
            return None
    r["sm_mhz"] = [x for x in (_f(k, "clocks.sm") for k in iz) if x is not None]
    r["guc_w"] = [x for x in (_f(k, "power.draw") for k in iz) if x is not None]
    r["kisma"] = sorted({k["nvsmi"].get("clocks_event_reasons.active") for k in iz if k.get("nvsmi")} - {None})
    return r


def kosumlar(desen):
    rx = re.compile(desen)
    out = []
    for d in sorted((WS / "runs").iterdir()):
        if d.is_dir() and "_" in d.name:
            r = kosum_oku(d)
            if r and rx.search(r["varyant"]):
                out.append(r)
    return out


def _g(x, f="{:.0f}"):
    return "–" if x is None else f.format(x)


def cmd_tablo(a):
    R = kosumlar(a.desen)
    print("| koşum | w | B | S (s) | epoch ms/adım | tek/çift | tahsis tepe MB | ayrılan tepe MB |")
    print("|---|---|---|---|---|---|---|---|")
    for r in R:
        m = r["m"]
        print(f"| {r['varyant']} | {_g(r['w'], '{:g}')} | {_g(r['B'])} | {_g(m.get('egitim_sure_sn'), '{:.1f}')} | "
              f"{[round(x) for x in r['ep_ms']]} | {_g(r['oran'], '{:.2f}')} | {_g(m.get('gpu_bellek_tepe_mb'))} | "
              f"{_g(m.get('gpu_bellek_ayrilan_tepe_mb'))} |")
    return 0


def cmd_teshis(a):
    R = {r["varyant"].split("_")[0] + "_" + r["varyant"].split("_")[1]: r for r in kosumlar(r"^TES_T\d\d_")}
    L = [f"# K3 kalibrasyon teşhisi — sonuç ({datetime.now().isoformat(timespec='seconds')})", "",
         "Ön-kayıtlı eşikler: rakip/K3-KAL-TESHIS.md §B (E_ORAN 1.10, E_NORMAL 1.15, E_DEGISMEZ %1, E_PAYLASIM 256 MB).", "",
         "| T | varyant | rc | S (s) | epoch ms/adım | tek/çift | ms/adım ÷ ref | ayrılan tepe / başta MB | WDDM paylaşım min→maks MB | SM MHz min–maks | güç W min–maks | kısma nedeni |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(R):
        r, m = R[k], R[k]["m"]
        ref = REF_MS.get((r["w"], r["B"])) if r["w"] else None
        oran_ref = (r["ms_med"] / ref) if (ref and r["ms_med"]) else None
        L.append(f"| {k[4:]} | {r['varyant']} | {r['rc']} | {_g(m.get('egitim_sure_sn'), '{:.1f}')} | "
                 f"{[round(x) for x in r['ep_ms']]} | {_g(r['oran'], '{:.2f}')} | {_g(oran_ref, '{:.2f}')} | "
                 f"{_g(m.get('gpu_bellek_ayrilan_tepe_mb'))} / {_g(m.get('gpu_bellek_ayrilan_bas_mb'))} | "
                 f"{_g(r['paylasim_min_mb'])}→{_g(r['paylasim_maks_mb'])} | "
                 f"{_g(min(r['sm_mhz']) if r['sm_mhz'] else None)}–{_g(max(r['sm_mhz']) if r['sm_mhz'] else None)} | "
                 f"{_g(min(r['guc_w']) if r['guc_w'] else None)}–{_g(max(r['guc_w']) if r['guc_w'] else None)} | "
                 f"{','.join(r['kisma']) or '–'} |")
    K = []

    def karar(ad, kosul, evet, hayir, eksik="VERİ YOK"):
        K.append(f"- **{ad}:** " + (eksik if kosul is None else (evet if kosul else hayir)))

    g = lambda t: R.get(f"TES_{t}")  # noqa: E731
    t2, t3, t4 = g("T02"), g("T03"), g("T04")
    karar("Kontrol yeniden üretildi (T02 tek/çift ≥ 2)", None if not (t2 and t2["oran"]) else t2["oran"] >= 2,
          "EVET — parite cezası tekrarlandı", "HAYIR — KAL deseni tekrarlanmadı (kararsız/ortama bağlı; teşhis eksik)")
    karar("M1a ısınma tutma (T03: tek/çift ≤ 1.10 ve ms/adım ≤ 1.15×329)",
          None if not (t3 and t3["oran"] and t3["ms_med"]) else (t3["oran"] <= E_ORAN and t3["ms_med"] <= E_NORMAL * 329),
          "DOĞRULANDI — --isinma-birak CIFAR w2 b1024 cezasını kaldırıyor", "REDDEDİLDİ (CIFAR w2 b1024'te)")
    karar("M2 cudnn.benchmark (T04 tek/çift ≤ 1.10)", None if not (t4 and t4["oran"]) else t4["oran"] <= E_ORAN,
          "cudnn.benchmark kapalıyken desen KAYBOLDU → cudnn algoritma seçimi etkili", "desen SÜRDÜ → cudnn sebep değil")
    if t2 and t2["paylasim_maks_mb"] is not None:
        karar("M1 WDDM taşması (T02 süreç Shared Usage artışı > 256 MB)",
              (t2["paylasim_maks_mb"] - (t2["paylasim_min_mb"] or 0)) > E_PAYLASIM_MB or t2["paylasim_maks_mb"] > E_PAYLASIM_MB,
              f"VAR (maks {t2['paylasim_maks_mb']:.0f} MB)", f"YOK (maks {t2['paylasim_maks_mb']:.0f} MB) → başka mekanizma ara")
    for t, w in (("T05", 1.5), ("T06", 2.0)):
        r = g(t)
        karar(f"Tiny w{w:g} normal hıza döndü ({t}: ms/adım ≤ 1.15×{REF_MS[(w, 1024)]})",
              None if not (r and r["ms_med"]) else r["ms_med"] <= E_NORMAL * REF_MS[(w, 1024)],
              "EVET", "HAYIR → Tiny için seçenek (iii) uint8 / (ii) bellek-uygunluk")
    for t in ("T01", "T07"):
        r = g(t)
        s = r["m"].get("egitim_sure_sn") if r else None
        karar(f"Normal hücre değişmezliği ({t}: |S/{REF_SURE['TES_' + t]} − 1| ≤ %1)",
              None if s is None else abs(s / REF_SURE["TES_" + t] - 1) <= E_DEGISMEZ,
              f"EVET (S={s if s is None else round(s, 2)})", f"HAYIR (S={s if s is None else round(s, 2)}) → --isinma-birak normal hücrede de süreyi değiştiriyor: kalibrasyonun TAMAMI yeniden")
    r = g("T08")
    tek = [x for i, x in enumerate(r["ep_s"]) if i in (3, 5)] if r else []
    karar("ab95 tek-epoch cezası kalktı (T08 epoch 3,5 ≤ 1.10×11.5 s)", None if not tek else max(tek) <= E_ORAN * REF_AB95_EPOCH_S,
          "EVET → B0_ab95 süresi köprü yapıntısıyla şişmiş; B0_ab95 yeniden koşulmalı", "HAYIR")
    for t, w in (("T09", 1.5), ("T10", 2.0)):
        r = g(t)
        ref = 2 * REF_MS[(w, 1024)] * 1.25                   # b2048 adımı ≈ 2×b1024 × normal hücrelerdeki en kötü örnek-başı artış
        karar(f"b2048 w{w:g} bellek-uygun ({t}: ms/adım ≤ {ref:.0f})",
              None if not (r and r["ms_med"]) else r["ms_med"] <= ref,
              "EVET (uzayda kalabilir)", "HAYIR → seçenek (ii): hücre uzaydan İKİ TARAFTA çıkar")
    L += ["", "## Ön-kayıtlı kararlar", *K, ""]
    metin = "\n".join(L) + "\n"
    print(metin)
    if a.cikti:
        Path(a.cikti).write_text(metin, encoding="utf-8")
    return 0


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    t = sp.add_parser("tablo")
    t.add_argument("--desen", default=r"^(KAL_|B0_ab95$)")
    d = sp.add_parser("teshis")
    d.add_argument("--cikti", default=None)
    a = p.parse_args(argv)
    return cmd_tablo(a) if a.komut == "tablo" else cmd_teshis(a)


if __name__ == "__main__":
    sys.exit(main())

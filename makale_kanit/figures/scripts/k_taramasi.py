# -*- coding: utf-8 -*-
"""F6 — ImageNet32 K-taraması @ n_c = 500 (BEKLEYEN; mühürlü ek ön-kayıt hipotezler/EK-ONKAYIT-IN32-200.md §5: TEK Holm ailesi,
6 test H_E1–H_E6, δ = 0.3 pp). SAHTE VERİ ÜRETMEZ.
DURUM 2026-10-29: tahlil BİR KEZ koştu (12:01) → aile.json mevcut; betik rc = 0 ile veriyi üretir (tahlil yeniden koşulmaz).

Girdi: deney WS sonuclar/ek_in32/aile.json — `scripts/ek_tahlil_in32.py` çıktısı (varsayılan --cikti-dir, satır 128; BİR KEZ koşar).
  Şema: {"birincil": [k5/aile.json satır şeması: id, aciklama, n, ortalama_fark, ga_alt, ga_ust, p_t, p_holm, karar,
                      esdegerlik_betimsel], "betimsel": {K_tablosu, K_egilimi, n_c_etkisi, tiny_disi}}.
  Kimlik eşlemesi (ek_tahlil_in32.py:35 HIPOTEZ, :32 K_DEGER; hepsi n_c = 500):
    H_E1 R − B0 @IN32-200 · H_E2 R − B2-akt @IN32-200 · H_E3 R − B0 @IN32-50 · H_E4 R − B2-akt @IN32-50 ·
    H_E5 R − B0 @IN32-100@500 · H_E6 R − B2-akt @IN32-100@500.
  İkinci işaret (YALNIZ betimsel n_c karşılaştırması, ayrı aile): ana IN32-100 (n_c ≈ 1217 medyan split sonrası) = sonuclar/k5/aile.json
  H_P7 (R − B0), H_P9 (R − B2-akt). K = 100 ana noktası IN32-100@500'dür (H_E5/H_E6); n_c karışmaz.
Çıktı (veri varsa): figures/data/k_taramasi_{B0,B2akt}.dat (K y ep em n karar esdeger) ·
  k_taramasi_nc1217_{B0,B2akt}.dat (K y ep em n) · k_taramasi_band.dat (±δ).
Çıkış kodları: 0 üretildi · 3 BEKLEYEN (girdi yok) · 4 şema uyuşmazlığı.
"""
import sys

from _ortak import WS, dat_yaz, json_oku

EK = WS / "sonuclar" / "ek_in32" / "aile.json"
if not EK.exists():
    print(f"BEKLEYEN: {EK} yok — F6 üretilmedi (sahte veri yazılmaz).")
    sys.exit(3)
A = json_oku("sonuclar/ek_in32/aile.json")
EKS = {s["id"]: s for s in (A.get("birincil") or A.get("satirlar") or [])}
GEREK = {"H_E1": (200, "B0"), "H_E2": (200, "B2akt"), "H_E3": (50, "B0"), "H_E4": (50, "B2akt"), "H_E5": (100, "B0"), "H_E6": (100, "B2akt")}
eksik = sorted(set(GEREK) - set(EKS))
if eksik:
    print(f"şema: {eksik} yok (bulunan {sorted(EKS)})")
    sys.exit(4)
for hid, (K, kars) in GEREK.items():   # aciklama ile eşleme çapraz denetimi
    beklenen = {"B0": "B0", "B2akt": "B2_akt"}[kars]
    if f"R − {beklenen}" not in EKS[hid]["aciklama"] or f"_{K}" not in EKS[hid]["aciklama"].replace("100_n500", "100"):
        print(f"şema: {hid} açıklaması beklenenle uyuşmuyor: {EKS[hid]['aciklama']}")
        sys.exit(4)
KAY = "sonuclar/ek_in32/aile.json birincil (H_E1–H_E6; Holm-6; n_c = 500)"
for kars in ("B0", "B2akt"):
    sat = []
    for hid, (K, k_) in sorted(GEREK.items(), key=lambda x: x[1][0]):
        if k_ != kars:
            continue
        s = EKS[hid]
        sat.append((K, s["ortalama_fark"] * 100, (s["ga_ust"] - s["ortalama_fark"]) * 100, (s["ortalama_fark"] - s["ga_alt"]) * 100,
                    s["n"], s.get("karar", ""), str(bool(s.get("esdegerlik_betimsel", False)))))
    dat_yaz(f"k_taramasi_{kars}.dat", ["K", "y", "ep", "em", "n", "karar", "esdeger"], sat, KAY)
ANA = {s["id"]: s for s in json_oku("sonuclar/k5/aile.json")["satirlar"]}
for kars, hid in (("B0", "H_P7"), ("B2akt", "H_P9")):
    s = ANA[hid]
    dat_yaz(f"k_taramasi_nc1217_{kars}.dat", ["K", "y", "ep", "em", "n"],
            [(100, s["ortalama_fark"] * 100, (s["ga_ust"] - s["ortalama_fark"]) * 100, (s["ortalama_fark"] - s["ga_alt"]) * 100, s["n"])],
            f"sonuclar/k5/aile.json {hid} (ana IN32-100, n_c ≈ 1217; ayrı aile — yalnız betimsel ikinci işaret)")
dl = {s["delta"] for s in EKS.values()}   # EK §5 δ (her satırda aynı olmalı); ana aile δ ile çapraz denetim
if len(dl) != 1 or abs(dl.copy().pop() - json_oku("sonuclar/k5/aile.json")["delta"]) > 1e-12:
    print(f"şema: EK δ tutarsız {dl}")
    sys.exit(4)
d = dl.pop() * 100
dat_yaz("k_taramasi_band.dat", ["x", "y"], [(38, -d), (260, -d), (260, d), (38, d)], "sonuclar/ek_in32/aile.json birincil[*].delta (±δ; = ana aile δ)")
print("F6 üretildi")

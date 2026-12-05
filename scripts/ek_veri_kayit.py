# -*- coding: utf-8 -*-
"""
ek_veri_kayit.py — EK ön-kayıt (hipotezler/EK-ONKAYIT-IN32-200.md) veri setlerini `imagenet32_50`, `imagenet32_200` MÜHÜRLÜ
modüllerin kayıt sözlüklerine ÇALIŞMA ANINDA ekler (monkeypatch; b2_dondur_kanonik / b2_tpe_bellek_kopru örüntüsü). Mühürlü hiçbir
dosya DEĞİŞMEZ; mühürlü değerlerin hiçbiri ezilmez (yalnız YENİ anahtar eklenir, mevcut anahtar varsa ve farklıysa EkHata).

Kaydedilen yerler (yalnız çağrılan fonksiyon; torch'u yalnız kaydet_rakip içe aktarır):
  kaydet_doldurucu()  butce_doldurucu.VERI_BOYUT[v] = (n_egitim=train_split, n_deger=val)  +  iki dar yama:
                      · uygun_mu(uygunluk, v, w, B): v ∈ EK ise hücre YALNIZ EK kalibrasyon dosyasından (sonuclar/kalibrasyon/
                        ek_<kisa>_kalibrasyon.json, durum OLCULMUS) okunur; dosya yok/RED → hücre ölçülmemiş = UYGUN DEĞİL (ön-kayıtlı
                        muhafazakâr kural; geri_cekil ve KalibrasyonTablosu.uygun bu fonksiyonu çağırır). Diğer veriler mühürlü yoldan aynen.
                      · KalibrasyonTablosu.t_sabit: mühürlü tabloda kayıt VARSA aynen o (ezilmez); YOKSA (yalnız IN32-50'nin n_deger 2500'ü)
                        EK dosyasının 'sabit' kaydı (t_adim mühürlü tablodan sabit tutularak EKKAL koşumlarından medyan; ek_kalibrasyon.py).
  kaydet_r()          r_hyp_uret.VERI_TANIM[v] = (K, N/K, N, n_deger, v), r_hyp_uret.KISA[kisa] = v
  kaydet_k3()         k3_kuyruk_uret.N_EGITIM/N_DEGER[(v,'val')], RAKIP_KOS → scripts/ek_rakip_kos.py
  kaydet_k5()         k5_kuyruk_uret.VERI_KISA/KISA_AD/N_DEGER_TEST/ALT_SANS, RAKIP_KOS → scripts/ek_rakip_kos.py
  kaydet_rakip()      varyantlar/ortak/veri_sozlesmesi.VERI_K[v] = K, rakip_kos.VERILER += [v]
Boyutlar data/splits/<v>_val.json + data/hazir/<v>/hazirlama.json'dan okunur (tek doğruluk kaynağı = mühürlenen veri dosyaları).

EK MÜHÜR denetimi (ek_muhur_sorunlari): sonuclar/muhur/EK-MUHUR-IN32.json'daki her dosyanın sha256'sı diskteki ile aynı olmalı;
scripts/ek_rakip_kos.py her koşumdan ÖNCE çağırır → mühür yok/bozuk ise hiçbir EK koşumu başlamaz (rc=2).
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

EK_VERILER = {  # veri → (kısa ad, K, şans-üstü alt sınır [k5 ALT_SANS biçimi: 1/K + pay]) — ŞEF KARARI (C): sabit n_c = 500
    "imagenet32_50": ("in32_50", 50, 0.05),
    "imagenet32_100_n500": ("in32_100n500", 100, 0.05),
    "imagenet32_200": ("in32_200", 200, 0.02),
}
CMC_SINIFLI = {"imagenet32_100_n500"}          # sınıflar = CMC-100 (ana IN32-100 ile aynı); diğerleri CMC ile kesişim 0
N_C = 500                                     # sınıf başına eğitim (train_split) — ön-kayıt §1.2
KISA = {v[0]: k for k, v in EK_VERILER.items()}
N_VAL_SINIF = 50
KAL_DIR = WS / "sonuclar" / "kalibrasyon"
MUHURLU_KAL = KAL_DIR / "butce_kalibrasyon.json"
MUHURLU_KAL_SHA = "8671756ecceed6895b87e6494a7d11ddc6a945f058c23647c1012d095384b56d"
EK_MUHUR = WS / "sonuclar" / "muhur" / "EK-MUHUR-IN32.json"
EK_RAKIP_KOS = (WS / "scripts" / "ek_rakip_kos.py").as_posix()


class EkHata(ValueError):
    pass


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def veri_adi(x):
    """'in32_50' | 'imagenet32_50' → 'imagenet32_50'."""
    if x in EK_VERILER:
        return x
    if x in KISA:
        return KISA[x]
    raise EkHata(f"bilinmeyen EK veri {x!r} (seçenekler {sorted(EK_VERILER)} / {sorted(KISA)})")


def kal_yolu(veri):
    return KAL_DIR / f"ek_{EK_VERILER[veri_adi(veri)][0]}_kalibrasyon.json"


_BOYUT = {}


def boyut(veri, kok=WS):
    """(K, n_egitim=train_split, n_deger=val, n_test) — veri dosyalarından; tasarım denetimiyle."""
    veri = veri_adi(veri)
    if (veri, str(kok)) in _BOYUT:
        return _BOYUT[(veri, str(kok))]
    kisa, K, _ = EK_VERILER[veri]
    try:
        sp = json.loads((Path(kok) / "data" / "splits" / f"{veri}_val.json").read_text(encoding="utf-8"))
        hz = json.loads((Path(kok) / "data" / "hazir" / veri / "hazirlama.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise EkHata(f"{veri}: veri dosyaları okunamadı (ek_veri_hazirla_imagenet32_ek.py koşuldu mu?): {e}")
    N, nv, nt = int(sp["n_train_split"]), int(sp["n_val"]), int(hz["test_N"])
    if int(sp["K"]) != K or int(hz["K"]) != K or int(sp["n_val_sinif_basi"]) != N_VAL_SINIF or int(sp["seed"]) != 20261012:
        raise EkHata(f"{veri}: tasarım dışı split (K {sp.get('K')}, n_val/sınıf {sp.get('n_val_sinif_basi')}, seed {sp.get('seed')})")
    if not hz.get("test_sinif_basi_hep_50") or nt != 50 * K or nv != N_VAL_SINIF * K:
        raise EkHata(f"{veri}: test/val sınıf başına 50 değil (test {nt}, val {nv})")
    if int(hz.get("cmc_kesisim", -1)) != (100 if veri in CMC_SINIFLI else 0):
        raise EkHata(f"{veri}: CMC-100 ile kesişim tasarım dışı ({hz.get('cmc_kesisim')})")
    if N != N_C * K:
        raise EkHata(f"{veri}: train_split {N} ≠ n_c {N_C} × K {K} (sabit n_c tasarımı)")
    _BOYUT[(veri, str(kok))] = (K, N, nv, nt)
    return _BOYUT[(veri, str(kok))]


def _ekle(sozluk, anahtar, deger, ad):
    if anahtar in sozluk and sozluk[anahtar] != deger:
        raise EkHata(f"{ad}[{anahtar!r}] zaten {sozluk[anahtar]!r} (≠ {deger!r}) — mühürlü kayıt EZİLMEZ")
    sozluk[anahtar] = deger


# ───────────── EK kalibrasyon (uygunluk + eksik t_sabit) ─────────────
def ek_kal_oku(veri):
    """EK kalibrasyon dosyası (yoksa None). Temel (mühürlü) kalibrasyonun sha'sı tutmalı; durum OLCULMUS değilse 'hucreler' boş sayılır."""
    y = kal_yolu(veri)
    if not y.is_file():
        return None
    j = json.loads(y.read_text(encoding="utf-8"))
    if j.get("veri") != veri_adi(veri) or j.get("temel_kalibrasyon_sha256") != MUHURLU_KAL_SHA:
        raise EkHata(f"{y}: veri/temel kalibrasyon sha tutarsız")
    return j


def _ek_hucreler(veri):
    j = ek_kal_oku(veri)
    if not j or j.get("durum") != "OLCULMUS":
        return []
    return j["uygunluk"]["hucreler"]


def _ek_sabitler():
    out = []
    for v in EK_VERILER:
        j = ek_kal_oku(v)
        if j and j.get("durum") == "OLCULMUS":
            out += j.get("sabit", [])
    return out


_YAMA = {}


def kaydet_doldurucu(kok=WS):
    import butce_doldurucu as BD
    for v in EK_VERILER:
        K, N, nv, _ = boyut(v, kok)
        _ekle(BD.VERI_BOYUT, v, (N, nv), "butce_doldurucu.VERI_BOYUT")
    if "uygun_mu" not in _YAMA:
        orj = BD.uygun_mu
        _YAMA["uygun_mu"] = orj

        def uygun_mu(uygunluk, veri, genislik_carpani, batch_size):
            if veri in EK_VERILER:
                return orj({"hucreler": _ek_hucreler(veri)}, veri, genislik_carpani, batch_size)
            return orj(uygunluk, veri, genislik_carpani, batch_size)

        uygun_mu.__doc__ = "EK yaması (ek_veri_kayit): EK veride hücre yalnız EK kalibrasyon dosyasından; diğerleri mühürlü yol."
        BD.uygun_mu = uygun_mu
    if "t_sabit" not in _YAMA:
        orj_ts = BD.KalibrasyonTablosu.t_sabit
        _YAMA["t_sabit"] = orj_ts

        def t_sabit(self, genislik_carpani, tta_level, n_deger):
            try:
                return orj_ts(self, genislik_carpani, tta_level, n_deger)
            except BD.KalibrasyonHatasi:
                for g in _ek_sabitler():
                    if (BD._esit(g["genislik_carpani"], genislik_carpani) and int(g["tta_level"]) == int(tta_level)
                            and int(g["n_deger"]) == int(n_deger)):
                        return float(g["t_sabit_sn"])
                raise

        BD.KalibrasyonTablosu.t_sabit = t_sabit
    return BD


def kaydet_r(kok=WS):
    kaydet_doldurucu(kok)
    import r_hyp_uret as R
    for v, (kisa, K, _) in EK_VERILER.items():
        _, N, nv, _ = boyut(v, kok)
        _ekle(R.VERI_TANIM, v, (K, N / K, N, nv, v), "r_hyp_uret.VERI_TANIM")
        _ekle(R.KISA, kisa, v, "r_hyp_uret.KISA")
    return R


def kaydet_k3(kok=WS):
    kaydet_doldurucu(kok)
    import k3_kuyruk_uret as K3
    for v in EK_VERILER:
        _, N, nv, _ = boyut(v, kok)
        _ekle(K3.N_EGITIM, (v, "val"), N, "k3.N_EGITIM")
        _ekle(K3.N_DEGER, (v, "val"), nv, "k3.N_DEGER")
    K3.RAKIP_KOS = EK_RAKIP_KOS
    return K3


def kaydet_k5(kok=WS):
    kaydet_r(kok)
    kaydet_k3(kok)
    import k5_kuyruk_uret as K5
    for v, (kisa, K, alt) in EK_VERILER.items():
        _, N, nv, nt = boyut(v, kok)
        _ekle(K5.VERI_KISA, kisa, v, "k5.VERI_KISA")
        _ekle(K5.KISA_AD, v, kisa, "k5.KISA_AD")
        _ekle(K5.N_DEGER_TEST, v, nt, "k5.N_DEGER_TEST")
        _ekle(K5.ALT_SANS, v, alt, "k5.ALT_SANS")
    K5.RAKIP_KOS = EK_RAKIP_KOS
    return K5


def kaydet_rakip(kok=WS):
    """rakip_kos köprüsü (torch içe aktarılır): veri sözleşmesi K tablosu + argparse veri seçenekleri."""
    ortak = str(WS / "varyantlar" / "ortak")
    if ortak not in sys.path:
        sys.path.insert(0, ortak)
    import veri_sozlesmesi as VS
    import rakip_kos as RK
    for v, (_, K, _) in EK_VERILER.items():
        _ekle(VS.VERI_K, v, K, "veri_sozlesmesi.VERI_K")
        if v not in RK.VERILER:
            RK.VERILER.append(v)
    return RK


# ───────────── EK mühür denetimi ─────────────
def ek_muhur_sorunlari(muhur_yol=EK_MUHUR, kok=WS):
    """[] = EK mühür var ve bütün kayıtlı dosyalar diskteki ile aynı. Aksi sorun listesi."""
    y = Path(muhur_yol)
    if not y.is_file():
        return [f"EK MÜHÜR YOK: {y} — EK ön-kayıt mühürlenmeden hiçbir EK koşumu başlamaz (şef: scripts/ek_muhur.py muhurle)"]
    try:
        j = json.loads(y.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return [f"EK mühür okunamadı: {e}"]
    if j.get("durum") != "MUHURLENDI":
        return [f"EK mühür durumu {j.get('durum')!r}"]
    out = []
    for d in j.get("dosyalar", []):
        p = Path(kok) / d["yol"]
        if not p.is_file():
            out.append(f"mühürlü dosya yok: {d['yol']}")
        elif d.get("bayt") is not None and p.stat().st_size != d["bayt"]:
            out.append(f"mühürlü dosya boyutu değişti: {d['yol']}")
        elif sha256(p) != d["sha256"]:
            out.append(f"mühürlü dosya değişti: {d['yol']}")
    return out

# -*- coding: utf-8 -*-
"""
k5_kuyruk_uret.py — K5 (kilitli test, TEK oturum) final KUYRUKLARINI ve ÖN-KAYITLI beklenti dosyalarını MÜHÜRLÜ girdilerden ÜRETİR.
HİÇBİR ŞEY BAŞLATMAZ (kuyruk.py kos çağrılmaz; torch import edilmez; GPU'ya dokunulmaz; test kilidi AÇILMAZ, okunmaz bile —
kilit yalnız koşum anında rakip_kos.py / b1_kos.py içinde denetlenir: TEST_KILIDI_ACIK yoksa her satır rc=3 ile reddedilir).

Kaynak: hipotezler/TUR4-PLAN.md §4 (K5 kolları), ON-KAYIT-TASLAK §1 (hedef-val gizliliği), §2.1 (B0 @½T/2T = reçete + Φ_T, Ş2),
§2.2 (B1@T), §2.3 (B2, B2-aktarım), §3.2 (R = Ψ_K ∘ Φ_T; r_hyp_uret), §4 (T_94, T_94^hedef, T_95/T_96 betimsel, ±%5), §5 (n = 40,
n_uç = 69, seed blokları), §8 (süre protokolü, termal), §9 (test kilidi, tavan 0.793 İNCELE / 0.816).

Kuyruklar (WS/kuyruk/<ad>.jsonl; hepsi `--bolum test --egitim-kumesi split`, `--cihaz cuda`, gpu_zorunlu):
  k5-cifar100            R (θ_R, seçilen aday) × G seed 1000–1039 · B0 × T_94 1000–1039, × ½T/2T 1000–1068 · B2 (donmuş, her G kendi
                         araması) × T_94 1000–1039, × ½T/2T 1000–1068 · B1@T_94 1000–1039 · ablasyonlar (R − tek bileşen; R=B: head lr,
                         batch, lr; R=A: + genişlik; R=C: YOK — C − head lr ≡ B0) @T_94 1000–1009.
                         Aşamalar (kademeli kapı; kapı yalnız MEKANİK): a2 = seed 1000'in T_94-sınıfı satırları, a3 = seed 1000 ½T,
                         a4 = seed 1000 2T (ikincil_aralik varyant süzmediği için süre bandı aşama başına tek G), a5 = kalan bütün
                         satırlar, seed-öncelikli serpiştirme (seed içinde kollar seed indeksine göre döndürülür; k3-b0/k4 deseni).
                         a2–a4 satırları FİNAL koşumlardır (atılmaz; ön-uçuş seed'i değil) — kapı yalnız kurulum/süre/termal hatası yakalar.
  k5-cifar100-betimsel   B0_ab95 @T_95 ve B0_ab96 @T_96 (reçete portları), seed 1000–(1000+nb−1), nb ≤ 10 (§4 betimsel; Holm dışı).
                         R @T_95/T_96 ÜRETİLMEZ: Φ_T'nin aile seçimi (T ≥ T_95 → airbench95/96 şablonu) r_hyp_uret'te YOK (açık nokta).
  k5-<h>-b0 (h ∈ tiny, in32)   AŞAMA 1/2 — B0 (9.9 ep, tanım) seed 2000–2004: T_94^hedef = bu 5 koşumun MEDYAN egitim_sure_sn'si
                         (§4; yalnız sure_gecerli=1; bu koşumların doğruluğu final analizine B0 kolu olarak girer, HİÇBİR seçim için okunmaz).
  k5-<h>                 AŞAMA 2/2 (`hedef`, k5-<h>-b0 bittikten SONRA; T_94^hedef runs/'tan YALNIZ süre alanlarıyla okunur):
                         R (θ_R^hedef @T_94^hedef) ve B2-aktarım (T_94 donmuş B2, Φ_T) seed 2000–2039 + B0 2005–2039, serpiştirilmiş.
  HEDEF GİZLİLİĞİ (ON-KAYIT §1 "hedef doğruluğu bütün kollar için birlikte açılır"): hedef satırları `--konsol-maske` (doğruluk YALNIZ
  metrics.json'da, sonda; stdout/progress/kosum BİTTİ özeti maskeli; preds_test.pt YAZILMAZ — hedeflerde ön-kayıtlı tahmin-düzeyi analiz
  yok, yakın-kopya duyarlılığı yalnız CIFAR-100). Hedef kapıları YALNIZ süre/termal okur (beklenti metrik = egitim_sure_sn); doğruluk
  denetimi (sonlu, şans üstü, tavan) son aşamada ve `denetle --dogruluk` ile (yalnız GEÇTİ/İHLAL, sayı basmadan).

Erken durdurma (--kural): {"nan_kes": false, "sabit_sn": 600} — final koşum ıraksama/şans düzeyi yüzünden ÖLDÜRÜLMEZ (öldürmek eksik
veri = örtük seed seçimi yaratır; ıraksayan koşum düşük doğrulukla analize girer); yalnız takılma (progress 600 s güncellenmedi) kesilir.

Süre (n_deger politikası, `--n-deger {test,val}`, varsayılan test): Φ_T doldurucu (butce_doldurucu.epoch_doldur) t_sabit'i
DEĞERLENDİRME kümesinin boyutuyla alır. K5'te değerlendirme kümesi test kümesidir (CIFAR-100 10 000; Tiny 10 000; IN32 5 000) →
`test` politikası R/B0(½T,2T)/B2/ablasyon epoch'larını zamanlanan bölge T'yi dolduracak biçimde hesaplar (B1 köprüsü t_eval'i zaten
koşum içinde test kümesinde ölçer → simetrik). `val` = mühürdeki val tanımı (CIFAR-100 5 000; zamanlanan süre ≈ T + 0.9 s). Hedeflerde
iki politika aynı. B0 @T_94 tanım gereği 9.9 ep (test TTA'sıyla ≈ 53.7 s, T_94 ±%5 içinde). Şef kararı gerekir (açık nokta 1).

MÜHÜR (`--muhur`, varsayılan sonuclar/muhur/MUHUR.json; YOKSA rc=2). Okunan alanlar (scripts/muhur.py ile uyumlanmalı):
  durum == "MUHURLENDI" (ya da muhurlendi: true)  · aday ∈ {A,B,C} (--aday ile AYNI olmalı)
  kalibrasyon_sha256, hucre_uygunluk_sha256 (ya da sha256: {kalibrasyon, hucre_uygunluk}) → diskteki dosyalarla AYNI olmalı
  isteğe bağlı: n (40), n_uc (69), T_94 (52.42), T_95 (174.94), T_96 (638.57), b2_aktarim_G ([pay-0 G noktaları]),
                r_json {cifar100|tiny|in32: {yol, sha256}} (dosya sha'sı + aday + Ψ tutarlılığı denetlenir)
  `--kuru-test`: mühür sahte olabilir (durum ≠ MUHURLENDI, sha uyuşmazlığı → UYARI); bütün satırlara KURU damgası (varyant 'KURU_'
  öneki, etiket '[KURU]', "KURU": true), beklenti açıklaması 'KURU —' ile başlar; WS/kuyruk/ altına YAZILMAZ (rc=2); --cikti-dir
  verilmezse yalnız özet basılır.
B2 (`--b2-donmus`): dizin (altındaki bütün dondurulmus.json; T alanıyla G'ye eşlenir) ya da tek dondurulmus.json ya da {"<G>": yol}
  JSON eşlemesi. Her G kendi araması (b2_aktarim_G'de yazılı pay-0 noktalar hariç: orada T_94 donmuşu Φ_T ile taşınır). Doğrulama:
  b2_tpe.ek_baslangic_yukle (kendi uzayı; gerçek kipte SAHTE reddi; veri=cifar100), hyp_json ≡ hyp_kur(params) (epoch hariç), val-epoch
  yeniden hesabı donmuş epoch'la AYNI (kalibrasyon değişmemiş). B2-aktarım = T_94 donmuşu, hedef veride geri çekilme + Φ_T.

Kullanım (GPU'suz, saniyeler):
  "$PY" scripts/k5_kuyruk_uret.py cifar100 --aday B --b2-donmus sonuclar/b2 [--muhur ..] [--betimsel-seed 5] [--kuru] [--uzerine-yaz]
  "$PY" scripts/k5_kuyruk_uret.py hedef-b0 --veri tiny --aday B --b2-donmus sonuclar/b2 [--sure-tekrar 2003,2004]
  "$PY" scripts/k5_kuyruk_uret.py hedef    --veri tiny --aday B --b2-donmus sonuclar/b2      # T_94^hedef runs/'tan
  "$PY" scripts/k5_kuyruk_uret.py t-hedef  --veri tiny                                        # yalnız T_94^hedef (süre alanları)
  "$PY" scripts/k5_kuyruk_uret.py denetle  --kuyruk k5-cifar100 [--dogruluk]                  # her koşum: süre bandı + termal (+ doğruluk G/İ)
  KURU TEST: ... --kuru-test --muhur <sahte.json> --b2-donmus <sahte dizin> [--cikti-dir <WS/kuyruk DIŞI>] [--T-hedef-kuru 106.78]
Koruma (k3/k4 ile aynı `_plan`): içerik farklı var olan kuyruk --uzerine-yaz ister; BAŞLATILMIŞ kuyruk ezilmez; var olan beklenti
farklıysa ASLA ezilmez. Çıkış kodları: 0 · 2 mühür/girdi/ön-kayıt/üzerine-yazma reddi · 1 (denetle) ihlal var.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import butce_doldurucu as BD  # noqa: E402
import k3_kuyruk_uret as K3  # noqa: E402
import k4_kuyruk_uret as K4  # noqa: E402  (_plan: üzerine-yazma/başlatılmış/beklenti korumaları)
import r_hyp_uret as R  # noqa: E402      (R'nin parametre mantığının TEK yeri)
import b2_tpe as B  # noqa: E402          (donmuş B2 doğrulama, etkin_params, hyp_kur; optuna/numpy, torch YOK)

PY_VARSAYILAN = K3.PY_VARSAYILAN
RAKIP_KOS = K3.RAKIP_KOS
B1_KOS = (WS / "scripts" / "b1_kos.py").as_posix()
KALIBRASYON = WS / "sonuclar" / "kalibrasyon" / "butce_kalibrasyon.json"
UYGUNLUK = WS / "sonuclar" / "kalibrasyon" / "hucre_uygunluk.json"
MUHUR = WS / "sonuclar" / "muhur" / "MUHUR.json"
KUYRUK_DIR = WS / "kuyruk"

# ── ön-kayıtlı sabitler (ON-KAYIT §4–§5, TUR4-PLAN §4) ──
T94_VARSAYILAN, T95_VARSAYILAN, T96_VARSAYILAN = 52.42, 174.94, 638.57
N_VARSAYILAN, N_UC_VARSAYILAN = 40, 69
SEED_C100, SEED_HEDEF = 1000, 2000
N_ABL, N_BETIMSEL_UST, N_HEDEF_ILK = 10, 10, 5
TOL = BD.TOLERANS                                  # ±%5
TAVAN, INCELE = 0.816, 0.793
HEDEF_BANT_KAL = 0.10                              # B0 ilk-5 (T henüz yok): kalibrasyon öngörüsü ±%10 (KAL2 maks artık %2.6 × ~4)
VERI_KISA = {"cifar100": "cifar100", "tiny": "tinyimagenet32", "in32": "imagenet32_100"}
KISA_AD = {v: k for k, v in VERI_KISA.items()}
N_DEGER_TEST = {"cifar100": 10000, "tinyimagenet32": 10000, "imagenet32_100": 5000}   # resmî test / val-as-test (ON-KAYIT §1)
ALT_SANS = {"cifar100": 0.05, "tinyimagenet32": 0.02, "imagenet32_100": 0.05}        # şans 1/K + pay (K4 mekanik alt sınır biçimi)
KURAL_K5 = {"nan_kes": False, "sabit_sn": 600}
ZAMAN_DK = {"airbench94": 20.0, "airbench95": 30.0, "airbench96": 60.0, "b1": 30.0}
EK_YUK_C = {0.75: 0.75, 1.0: 0.75, 1.5: 1.40, 2.0: 2.04}   # o(E) = 30 + c_w·E·(n_deger/5000) [+ ısınma farkı]; 1.0/2.0 ölçülmüş
                                                             # (SIRALAMA §1, H11 bütçe), 0.75/1.5 VARSAYIM
B1_EK_YUK_SN = 60.0                                # B1_sabit_duman (k3-b1): duvar 116.1 − ölçülen 57.6 s (derleme + kalibrasyon dahil)
G_ADLARI = ("g05", "g1", "g2")
G_ETIKET = {"g05": "½T_94", "g1": "T_94", "g2": "2T_94"}
ABL_GERI = {"headlr": ("H05", "head lr çarpanı m → 1"), "batch": ("H09", "batch 512 → 1024"),
            "lr": ("H08", "global lr → 11.5 (Ş1 koruması yeniden)"), "genislik": ("H04", "genişlik 2 → 1")}
ABL_ADAY = {"C": (), "B": ("headlr", "batch", "lr"), "A": ("headlr", "batch", "lr", "genislik")}
AD_C100, AD_BETIMSEL = "k5-cifar100", "k5-cifar100-betimsel"


class Ret(K3.Ret):
    pass


def sha_dosya(yol):
    try:
        return hashlib.sha256(Path(yol).read_bytes()).hexdigest()
    except OSError:
        return None


def _altinda(yol, kok):
    try:
        Path(yol).resolve().relative_to(Path(kok).resolve())
        return True
    except ValueError:
        return False


# ───────────────────────── girdiler: mühür, B2 donmuş ─────────────────────────
def muhur_oku(yol, aday, kuru_test, kalibrasyon=KALIBRASYON, uygunluk=UYGUNLUK, tablo=None):
    """Mühür → bağlam sözlüğü. Gerçek kipte her uyuşmazlık Ret (rc=2); --kuru-test'te UYARI listesine."""
    yol = Path(yol)
    if not yol.is_file():
        raise Ret(f"MÜHÜR YOK: {yol} — K5 kuyrukları yalnız mühürden sonra üretilir (--kuru-test yalnız sahte mühürle CPU denemesi)")
    try:
        j = json.loads(yol.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise Ret(f"mühür okunamadı: {yol}: {e}")
    if not isinstance(j, dict):
        raise Ret(f"mühür JSON sözlük değil: {yol}")
    uyari = []

    def sorun(m):
        if kuru_test:
            uyari.append(m)
        else:
            raise Ret(f"MÜHÜR: {m}")

    gercek = j.get("durum") == "MUHURLENDI" or j.get("muhurlendi") is True
    if not gercek:
        sorun(f"durum={j.get('durum')!r} (MUHURLENDI değil) — sahte/taslak mühür")
    m_aday = j.get("aday") or (j.get("R") or {}).get("aday")
    if m_aday not in R.ADAYLAR:
        sorun(f"mühürde geçerli aday yok ({m_aday!r})")
    elif m_aday != aday:
        raise Ret(f"--aday {aday} ≠ mühürdeki aday {m_aday} (seçilen R mühürde sabit)")
    shs = j.get("sha256") if isinstance(j.get("sha256"), dict) else {}
    for ad, dosya in (("kalibrasyon", kalibrasyon), ("hucre_uygunluk", uygunluk)):
        beklenen = j.get(f"{ad}_sha256") or shs.get(ad)
        gercek_sha = sha_dosya(dosya)
        if not beklenen:
            sorun(f"{ad}_sha256 mühürde yok")
        elif beklenen != gercek_sha:
            sorun(f"{ad} sha256 mühürle AYNI DEĞİL ({str(beklenen)[:12]}… ≠ disk {str(gercek_sha)[:12]}…) — mühür sonrası değişiklik §10")
    n, n_uc = int(j.get("n", N_VARSAYILAN)), int(j.get("n_uc", N_UC_VARSAYILAN))
    if n < 25 or n_uc < n:
        raise Ret(f"mühür n={n}, n_uc={n_uc}: n ≥ 25 ve n_uc ≥ n olmalı (§5)")
    T94 = float(j.get("T_94", T94_VARSAYILAN))
    T95 = float(j.get("T_95", T95_VARSAYILAN))
    T96 = float(j.get("T_96", T96_VARSAYILAN))
    if abs(T94 - T94_VARSAYILAN) > 1e-9:
        sorun(f"T_94={T94} ≠ ön kayıt 52.42 (§4)")
    akt = sorted(float(x) for x in (j.get("b2_aktarim_G") or []))
    tb = tablo or R.tablo_yukle(kalibrasyon)
    for kisa, x in sorted((j.get("r_json") or {}).items()):
        veri = VERI_KISA.get(kisa)
        if veri is None or not isinstance(x, dict) or "yol" not in x:
            sorun(f"r_json[{kisa}] biçimi tanınmadı")
            continue
        ry = Path(x["yol"]) if Path(x["yol"]).is_absolute() else WS / x["yol"]
        if x.get("sha256") and sha_dosya(ry) != x["sha256"]:
            sorun(f"r_json[{kisa}] sha256 uyuşmuyor ({ry})")
            continue
        try:
            rj = json.loads(ry.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            sorun(f"r_json[{kisa}] okunamadı: {e}")
            continue
        if rj.get("aday") != aday:
            sorun(f"r_json[{kisa}] aday {rj.get('aday')} ≠ {aday}")
        yeni = R.r_hyp(veri, aday, None, tablo=tb)
        if rj.get("psi") != yeni["psi"] or rj.get("uygunluk") != yeni["uygunluk"]:
            sorun(f"r_json[{kisa}] Ψ/uygunluk r_hyp_uret'in bugünkü çıktısıyla AYNI DEĞİL (kural mühürden sonra değişmiş?)")
    G = {"g05": T94 / 2.0, "g1": T94, "g2": 2.0 * T94}
    return {"yol": str(yol), "sha256": sha_dosya(yol), "gercek": gercek, "kuru": bool(kuru_test), "aday": aday, "n": n, "n_uc": n_uc,
            "T94": T94, "T95": T95, "T96": T96, "G": G, "b2_aktarim_G": akt, "uyarilar": uyari}


def _donmus_dosyalari(kaynak):
    p = Path(kaynak)
    if p.is_dir():
        return sorted(p.rglob("dondurulmus.json"))
    if not p.is_file():
        raise Ret(f"--b2-donmus bulunamadı: {p}")
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise Ret(f"--b2-donmus okunamadı: {p}: {e}")
    if isinstance(j, dict) and "params" in j:
        return [p]
    if isinstance(j, dict) and all(isinstance(v, str) for v in j.values()):
        return [Path(v) if Path(v).is_absolute() else p.parent / v for v in j.values()]
    raise Ret(f"--b2-donmus {p}: ne dondurulmus.json ne {{G: yol}} eşlemesi")


def b2_donmus_oku(kaynak, ctx, tablo):
    """G adı → {yol, sha256, params (etkin, CIFAR-100), j, bilgi, aktarim(bool)}. Gerçek kipte sahte/tutarsız → Ret."""
    kip = None if ctx["kuru"] else "gercek"
    bul = {}
    for f in _donmus_dosyalari(kaynak):
        try:
            j = json.loads(Path(f).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise Ret(f"B2 donmuş okunamadı: {f}: {e}")
        if j.get("veri") != "cifar100":
            continue                                            # B2-hedef (Tiny, ikincil) donmuşları K5 birincil kollara girmez
        T = float(j.get("T"))
        g = next((g for g, Gv in ctx["G"].items() if abs(T - Gv) < 1e-6), None)
        if g is None:
            raise Ret(f"B2 donmuş {f}: T={T} G noktası değil ({sorted(ctx['G'].values())})")
        if g in bul:
            raise Ret(f"B2 donmuş: G={T} için iki dosya ({bul[g]['yol']}, {f}) — hangisinin donduğu belirsiz")
        params, bilgi = B.ek_baslangic_yukle(f, kip=kip, veri="cifar100")
        if isinstance(j.get("hyp_json"), dict) and K4_hyp_epoch_haric(j["hyp_json"]) != K4_hyp_epoch_haric(B.hyp_kur(params, 0.0)):
            raise Ret(f"B2 donmuş {f}: hyp_json ile params tutarsız (epoch dışı alanlar)")
        p_e, gc = B.etkin_params(tablo, "cifar100", params)
        if gc is not None:
            raise Ret(f"B2 donmuş {f}: CIFAR-100'de bile geri çekilme gerekiyor ({gc}) — donmuş konfig uygunluk dışı")
        ep_val = BD.epoch_doldur(T, tablo, p_e["genislik_carpani"], p_e["batch_size"], p_e["tta_level"], 45000, 5000, p_e["cutout"],
                                 veri="cifar100")
        e_j = (j.get("epoch") or {}).get("epoch") if isinstance(j.get("epoch"), dict) else j.get("epoch")
        if e_j is not None and abs(float(e_j) - ep_val["epoch"]) > 1e-9:
            m = (f"B2 donmuş {f}: donmuş epoch {e_j} ≠ bugünkü doldurucu {ep_val['epoch']:.9f} (kalibrasyon donmadan sonra değişmiş)")
            if ctx["kuru"]:
                ctx["uyarilar"].append(m)
            else:
                raise Ret(m)
        bul[g] = {"yol": str(f), "sha256": sha_dosya(f), "params": p_e, "j": j, "bilgi": bilgi, "aktarim": False,
                  "varyant_yolu": j.get("varyant_yolu") or B.VARSAYILAN_VARYANT, "kip": j.get("kip")}
    if "g1" not in bul:
        raise Ret(f"B2: T_94 ({ctx['T94']}) donmuş konfigürasyonu yok ({kaynak}) — B2 bitmeden K5 kuyruğu üretilmez")
    for g, Gv in ctx["G"].items():
        if g in bul:
            continue
        if any(abs(Gv - a) < 1e-6 for a in ctx["b2_aktarim_G"]):
            bul[g] = dict(bul["g1"], aktarim=True)                 # KARAR (b): pay 0 → T_94 donmuşu Φ_T ile taşınır
        else:
            raise Ret(f"B2: G={Gv:g} ({G_ETIKET[g]}) için donmuş konfig yok ve mühürde pay-0 (b2_aktarim_G) değil → DUR")
    for g, x in bul.items():
        if not ctx["kuru"] and (WS / x["varyant_yolu"]).is_file() is False:
            raise Ret(f"B2 varyant dosyası yok: {x['varyant_yolu']}")
    return bul


def K4_hyp_epoch_haric(h):
    h = copy.deepcopy(h)
    h.get("opt", {}).pop("train_epochs", None)
    return h


# ───────────────────────── komut / satır ─────────────────────────
def rk_test_komut(py, betik, veri, seed, varyant=None, hyp=None, norm="kaynak", maske=False):
    """rakip_kos.py TEST kipi: --bolum test --egitim-kumesi split (ön kayıt §9; köprü kilit yoksa rc=3, split yoksa rc=2)."""
    if betik not in K3.BETIK:
        raise Ret(f"bilinmeyen betik {betik}")
    k = [py, RAKIP_KOS, "--betik", betik]
    if varyant:
        k += ["--varyant", varyant]
    k += ["--veri", veri, "--bolum", "test", "--egitim-kumesi", "split", "--seed", str(seed), "--cihaz", "cuda",
          "--isinma", "--isinma-epoch", "1", "--isinma-birak", "--norm", norm]
    if hyp is not None:
        k += ["--hyp-json", json.dumps(hyp, separators=(",", ":"), sort_keys=True)]
    if maske:
        k += ["--konsol-maske"]
    return k + ["--cikti", "{RUN_DIR}"]


def b1_test_komut(py, seed, T, t_kaynak):
    """B1@T (ON-KAYIT §2.2; KURULUM §B1): sabit kip, bütçe-farkında lineer çizelge, derlemeli (§8), norm egitim."""
    return [py, B1_KOS, "--kip", "sabit", "--veri", "cifar100", "--bolum", "test", "--egitim-kumesi", "split", "--seed", str(seed),
            "--cihaz", "cuda", "--sure-butcesi-sn", f"{T:g}", "--t-kaynak", t_kaynak, "--cizelge", "lineer", "--norm", "egitim",
            "--isinma", "--derle", "--cikti", "{RUN_DIR}"]


def ek_yuk_sn(E, w, n_deger, n_egitim=45000, t_adim=None, B_=1024):
    """Duvar ek yükü tahmini: 30 + c_w·E·(n_deger/5000) [+ ısınma epoch'unun büyük veride uzaması]."""
    c = EK_YUK_C.get(float(w), 2.04)
    ek = 30.0 + c * float(E) * (float(n_deger) / 5000.0)
    if t_adim is not None:
        ek += max(0, BD.adim_per_epoch(n_egitim, B_) - BD.adim_per_epoch(45000, B_)) * float(t_adim)
    return round(ek, 3)


class Hucre:
    """Bir (kol × veri × bütçe) hücresi: satır üretir. G = bütçe (s; B0 hedef ilk-5'te None), bant = süre bandı (s)."""

    def __init__(self, ad, kol, veri, sinif, seedler, komut_fn, zaman_dk, beklenen_sn, ek_yuk, bant, etiket, ayrinti=None, G=None):
        self.ad, self.kol, self.veri, self.sinif, self.seedler = ad, kol, veri, sinif, tuple(seedler)
        self.komut_fn, self.zaman_dk, self.beklenen_sn, self.ek_yuk = komut_fn, zaman_dk, beklenen_sn, ek_yuk
        self.bant, self.etiket, self.ayrinti, self.G = bant, etiket, ayrinti or {}, G

    def satir(self, seed, asama, ctx):
        kuru = ctx["kuru"]
        j = K3.satir(("KURU_" if kuru else "") + self.ad, seed, ("[KURU] " if kuru else "") + self.etiket, asama, self.zaman_dk,
                     K3.kural_json(KURAL_K5), self.komut_fn(seed), tur="K5", k5_kol=self.kol, veri=self.veri, k5_sinif=self.sinif,
                     butce_G_sn=None if self.G is None else round(self.G, 6),
                     beklenen_egitim_sn=round(self.beklenen_sn, 3), ek_yuk_tahmin_sn=self.ek_yuk,
                     sure_bandi_sn=[round(self.bant[0], 3), round(self.bant[1], 3)], aday=ctx["aday"], test_kipi=True)
        j["hipotez"] = "K5"
        if kuru:
            j["KURU"] = True
        return j


def _bant(G):
    return ((1 - TOL) * G, (1 + TOL) * G)


def _nd(veri, politika):
    return N_DEGER_TEST[veri] if politika == "test" else BD.VERI_BOYUT[veri][1]


def _r_hucre(ctx, veri, sinif, G, seedler, tablo, py, politika, maske):
    nd = _nd(veri, politika)
    try:
        x = R.r_hyp(veri, ctx["aday"], T=G, n_deger=nd, tablo=tablo)
    except R.RHatasi as e:
        raise Ret(f"R {ctx['aday']} {veri} @T={G:g}: r_hyp_uret REDDETTİ → DUR + şef (Ş6): {e}")
    izinli = {f"n_deger={nd} ≠ ön-kayıt tanımı {R.VERI_TANIM[veri][3]} ({veri})"}
    fazla = [u for u in x["uyarilar"] if u not in izinli]
    if fazla:
        raise Ret(f"R {veri}: r_hyp uyarısı {fazla} → DUR + şef")
    if veri == "cifar100" and x["uygunluk"]["geri_cekilme"]:
        raise Ret(f"R cifar100: beklenmeyen geri çekilme {x['uygunluk']['geri_cekilme']} → DUR + şef")
    ph, ps, et = x["phi"], x["psi"], x["uygunluk"]["etkin"]
    hyp, vy = x["hyp"], x["varyant"]
    ad = f"R_FINAL_{KISA_AD[veri]}_{sinif}"
    et_ = (f"K5 R (aday {ctx['aday']}={{{', '.join(x['bilesenler'])}}}) {veri} test @{G_ETIKET.get(sinif, sinif)} (G={G:.4f} s): "
           f"m={ps['m']:.6g}, lr={ps['lr']:.6g}, B={et['batch_size']}, w={et['genislik_carpani']:g}, E={ph['epoch']:.4f} "
           f"({ph['adim_toplam']} adım; r_hyp_uret, Φ_T n_deger={nd})")
    return Hucre(ad, "R", veri, sinif, seedler,
                 lambda s, hyp=hyp, vy=vy: rk_test_komut(py, "airbench94", veri, s, varyant=vy, hyp=hyp, maske=maske),
                 ZAMAN_DK["airbench94"], ph["beklenen_sure_sn"],
                 ek_yuk_sn(ph["epoch"], et["genislik_carpani"], nd, ph["n_egitim"], ph["t_adim_sn"], et["batch_size"]),
                 _bant(G), et_, {"hyp": hyp, "r": {k: x[k] for k in ("psi", "uygunluk", "phi", "min_adim", "kaynak_sha256")}}, G)


def _b0_hucre(veri, sinif, G, seedler, tablo, py, politika, maske, bant=None, ad_ek=""):
    """B0 = naif port (airbench94, çıkış K, --norm kaynak). sinif g1 / hedef: 9.9 ep (tanım, hyp YOK); g05/g2: reçete + Φ_T (Ş2)."""
    nd = _nd(veri, politika)
    N = BD.VERI_BOYUT[veri][0]
    ta = tablo.t_adim(1.0, 1024)
    if sinif in ("g05", "g2"):
        d = BD.epoch_doldur(G, tablo, 1.0, 1024, 2, N, nd, 0, veri=veri)
        hyp, E, bek, adim = {"opt": {"train_epochs": d["epoch"]}}, d["epoch"], d["beklenen_sure_sn"], d["adim_toplam"]
        et_ = f"B0 reçete + Φ_T (Ş2) E={E:.4f} ({adim} adım)"
    else:
        hyp, E = None, 9.9
        adim = math.ceil(BD.adim_per_epoch(N, 1024) * E)
        bek = tablo.t_sabit(1.0, 2, nd) + ta * adim
        et_ = f"B0 reçete 9.9 ep (T_94 tanımı; {adim} adım)"
    ad = f"B0_FINAL_{KISA_AD[veri]}_{sinif}{ad_ek}"
    etiket = f"K5 B0 naif port {veri} test @{G_ETIKET.get(sinif, sinif)}" + (f" (G={G:.4f} s)" if G else "") + f": {et_}"
    return Hucre(ad, "B0", veri, sinif, seedler,
                 lambda s, hyp=hyp: rk_test_komut(py, "airbench94", veri, s, hyp=hyp, maske=maske),
                 ZAMAN_DK["airbench94"], bek, ek_yuk_sn(E, 1.0, nd, N, ta, 1024), bant or _bant(G), etiket, {"hyp": hyp}, G)


def _b2_hucre(ctx, b2, veri, sinif, G, seedler, tablo, py, politika, maske, akt_ad=False):
    nd = _nd(veri, politika)
    N = BD.VERI_BOYUT[veri][0]
    try:
        p, gc = B.etkin_params(tablo, veri, b2["params"])
    except BD.UygunlukHatasi as e:
        raise Ret(f"B2 {veri}: bellek-uygun hücre yok ({e})")
    try:
        d = BD.epoch_doldur(G, tablo, p["genislik_carpani"], p["batch_size"], p["tta_level"], N, nd, p["cutout"], veri=veri)
    except (BD.KalibrasyonHatasi, BD.ButceHatasi) as e:
        raise Ret(f"B2 {veri} @T={G:g}: doldurucu reddetti ({e}) → DUR + şef")
    hyp = B.hyp_kur(p, d["epoch"])
    kol = "B2akt" if akt_ad else "B2"
    ad = (f"B2_akt_FINAL_{KISA_AD[veri]}_{sinif}" if akt_ad else f"B2_FINAL_{KISA_AD[veri]}_{sinif}")
    nereden = ("T_94 donmuşu Φ_T ile taşındı (pay 0, KARAR b)" if b2.get("aktarim") else f"donmuş {b2['j'].get('calisma')}")
    etiket = (f"K5 {'B2-aktarım' if akt_ad else 'B2'} {veri} test @{G_ETIKET.get(sinif, sinif)} (G={G:.4f} s): {nereden} "
              f"[{b2['j'].get('konfig_ozet')}], w={p['genislik_carpani']:g}×B{p['batch_size']}, tta {p['tta_level']}, "
              f"E={d['epoch']:.4f} ({d['adim_toplam']} adım)" + (f"; geri çekilme {gc['onerilen']}→{gc['etkin']}" if gc else ""))
    return Hucre(ad, kol, veri, sinif, seedler,
                 lambda s, hyp=hyp, vy=b2["varyant_yolu"], nm=p["norm"]: rk_test_komut(py, "airbench94", veri, s, varyant=vy, hyp=hyp,
                                                                                       norm=nm, maske=maske),
                 ZAMAN_DK["airbench94"], d["beklenen_sure_sn"],
                 ek_yuk_sn(d["epoch"], p["genislik_carpani"], nd, N, d["t_adim_sn"], p["batch_size"]), _bant(G), etiket,
                 {"hyp": hyp, "donmus": b2["yol"], "donmus_sha256": b2["sha256"], "geri_cekilme": gc, "aktarim": b2.get("aktarim")}, G)


def _abl_hucre(ctx, geri, G, seedler, tablo, py, politika):
    """Ablasyon: R'den TEK bileşen kaynak değerine geri alınır; Ψ'nin geri kalanı ve Φ_T (ortak doldurucu) aynı (K5 modu, ajan tanımı)."""
    veri, nd, N = "cifar100", _nd("cifar100", politika), 45000
    ps = R.psi(R.VERI_TANIM[veri][0], ctx["aday"])
    m, lr, B_, w = ps["m"], ps["lr"], ps["batch_size"], ps["genislik_izgara"]
    if geri == "headlr":
        m = R.M_SRC
    elif geri == "batch":
        B_ = R.B_SRC
    elif geri == "lr":
        lr = R.LR_SRC
        m = min(ps["m_literal"], R.M_KARARLI * R.LR_SRC / lr)       # Ş1 koruması yeni lr ile (CIFAR-100'de bağlamaz)
    elif geri == "genislik":
        w = R.W_SRC
    else:
        raise Ret(f"bilinmeyen ablasyon {geri}")
    w_e, B_e, gc = tablo.geri_cekil(veri, w, B_)
    if gc:
        raise Ret(f"ablasyon {geri}: beklenmeyen geri çekilme {gc}")
    d = BD.epoch_doldur(G, tablo, w_e, B_e, R.TTA, N, nd, R.CUTOUT, veri=veri)
    opt = {"head_lr_mult": m}
    if ctx["aday"] in ("B", "A"):
        opt.update(lr=lr, batch_size=B_e)
    opt["train_epochs"] = d["epoch"]
    hyp = {"opt": opt}
    if abs(w_e - R.W_SRC) > 1e-9:
        hyp["net"] = {"widths": BD.genislikler(w_e)}
    R.hyp_birlestir(R.varyant_hyp(), hyp)                           # bilinmeyen anahtar → KeyError (rakip_kos da reddederdi)
    kart, acik = ABL_GERI[geri]
    ad = f"R_FINAL_cifar100_g1_eksi_{geri}"
    etiket = (f"K5 ablasyon R({ctx['aday']}) − {kart} ({acik}) @T_94: m={m:.6g}, lr={lr:.6g}, B={B_e}, w={w_e:g}, E={d['epoch']:.4f} "
              f"({d['adim_toplam']} adım; Φ_T ortak doldurucu) — betimsel")
    return Hucre(ad, "abl", veri, "g1", seedler,
                 lambda s, hyp=hyp: rk_test_komut(py, "airbench94", veri, s, varyant=R.VARYANT, hyp=hyp),
                 ZAMAN_DK["airbench94"], d["beklenen_sure_sn"], ek_yuk_sn(d["epoch"], w_e, nd, N, d["t_adim_sn"], B_e), _bant(G),
                 etiket, {"hyp": hyp, "geri_alinan": kart}, G)


def _b1_hucre(ctx, seedler, py):
    T = ctx["G"]["g1"]
    tk = f"T_94 = {T:g} s (K3 B0_ab94 sure_gecerli=1 medyanı; ON-KAYIT §4)"
    return Hucre("B1_FINAL_cifar100_g1", "B1", "cifar100", "g1", seedler, lambda s: b1_test_komut(py, s, T, tk), ZAMAN_DK["b1"],
                 T, B1_EK_YUK_SN, _bant(T), f"K5 B1@T_94 ResNet-18 bütçe-farkında lineer (derlemeli, §8) cifar100 test, T={T:g} s",
                 {}, T)


def _betimsel_hucreler(ctx, seedler, tablo, py):
    out = []
    for betik, T, E, w, ad in (("airbench95", ctx["T95"], 15.0, 1.5, "B0_FINAL_cifar100_ab95_T95"),
                               ("airbench96", ctx["T96"], 37.0, 2.0, "B0_FINAL_cifar100_ab96_T96")):
        out.append(Hucre(ad, "B0betimsel", "cifar100", betik, seedler,
                         lambda s, b=betik: rk_test_komut(py, b, "cifar100", s), ZAMAN_DK[betik], T, ek_yuk_sn(E, w, 10000), _bant(T),
                         f"K5 BETİMSEL B0 naif port {betik} (reçete {E:g} ep) cifar100 test @T={T:g} s (§4; Holm dışı)", {}, T))
    return out


# ───────────────────────── sıra ─────────────────────────
def serpistir(hucreler, seedler):
    """Seed-öncelikli; her seed'de o seed'i içeren hücreler, seed indeksine göre döndürülmüş sırada (her kol her konuma eşit sıklıkta)."""
    out = []
    for i, s in enumerate(seedler):
        h = [c for c in hucreler if s in c.seedler]
        if not h:
            continue
        r = i % len(h)
        out += [(c, s) for c in h[r:] + h[:r]]
    return out


def asamali(hucreler, ilk_asama_fn, ctx):
    """İlk-blok satırları (ilk_asama_fn(hücre, seed) → aşama|None) önce, sonra kalan satırlar son aşamada; dosya sırası aşamaya göre."""
    seedler = sorted({s for c in hucreler for s in c.seedler})
    sira = serpistir(hucreler, seedler)
    ilk = [(ilk_asama_fn(c, s), c, s) for c, s in sira]
    son = max([a for a, _, _ in ilk if a is not None] + [1]) + 1
    sat = [(a if a is not None else son, c, s) for a, c, s in ilk]
    sat.sort(key=lambda x: x[0])                                     # stable: aşama içinde serpiştirme sırası korunur
    return [c.satir(s, a, ctx) for a, c, s in sat]


# ───────────────────────── beklenti (ÖN-KAYIT; koşumdan ÖNCE) ─────────────────────────
def _kaynakli(d, kaynak):
    return dict(d, kaynak=kaynak)


_SONLU = {"tur": "sonlu", "kaynak": "mekanik: metrik sonlu (K5 kural nan_kes=false → ıraksama ÖLDÜRÜLMEZ; NaN metrik = köprü/metrik hatası)"}
_FARKLI = {"tur": "farkli_seedler_farkli", "kaynak": "R5: seed bağlı → farklı seed farklı sonuç"}
_KOLLAR = {"tur": "kollar_farkli", "kaynak": "P (M8): aynı seed'de kollar bit-bit aynıysa hyp/varyant yutulmuş (plasebo kol)"}


def _termal():
    return {"tur": "ikincil_aralik", "metrik": "sure_gecerli", "alt": 1, "ust": 1,
            "kaynak": "ON-KAYIT §8 termal geçerlilik: sure_gecerli=0 (termal askı / GPU'da başka süreç) → süre analizine girmez; doğruluk "
                      "geçerli, AYNI seed/ayarla süre için bir kez yeniden koşum (denetle → süre-tekrar). Kapıda İHLAL = dur + şef"}


def _sure_band(G, sinif):
    return {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": round((1 - TOL) * G, 3), "ust": round((1 + TOL) * G, 3),
            "kaynak": f"ON-KAYIT §4 bütçe uyumu ±%5 (butce_doldurucu.TOLERANS); bu aşamadaki BÜTÜN satırlar {sinif} sınıfında (G = {G:g} s). "
                      "HER koşuma uygulanır (medyandan sıkı; termal askı da durdurur — bilerek, K4 deseni). P: hyp yutulursa süre bant dışı"}


def _acc_kurallari(veri, metrik="test_acc", incele=True):
    out = [_kaynakli({"tur": "ikincil_aralik", "metrik": metrik, "alt": ALT_SANS[veri], "ust": 1.0},
                     f"mekanik şans-üstü: 1/K + pay ({veri}); altı = veri/etiket/çıkış katmanı hatası ya da ıraksama → teşhis "
                     "(ıraksama ise koşum AYNEN analize girer; seed seçimi yok)"),
           _kaynakli({"tur": "ikincil_aralik", "metrik": metrik, "alt": 0.0, "ust": TAVAN},
                     "TAVAN (ON-KAYIT §9; neredeyse kesin hata): ≥ 0.816 — WRN-28-10 CIFAR-100 81.2–81.6%, airbench96 AYARSIZ 79.27% "
                     "(Jordan 2024 Tablo 5) → sızıntı / split / metrik soruşturması")]
    if incele:
        out.append(_kaynakli({"tur": "ikincil_aralik", "metrik": metrik, "alt": 0.0, "ust": INCELE},
                             "İNCELE (ON-KAYIT §9): kısa bütçede (≤ 2·T_94, airbench94 mimarisi) CIFAR-100 ≥ 0.793 görülmemiş → kapı "
                             "durur, beklenti-ihlali.md denetimi (sonuç ne olursa olsun yazılır)"))
    return out


def _min(n, neden="mekanik: aşamadaki satır sayısı kadar başarılı koşum"):
    return {"tur": "min_kosum", "n": n, "kaynak": neden}


def _r_ozet(hucreler):
    return {c.ad: {"G": c.G, "beklenen_sn": round(c.beklenen_sn, 3), "bant": [round(b, 3) for b in c.bant], "n": len(c.seedler),
                   "seed": [min(c.seedler), max(c.seedler)], "hyp": c.ayrinti.get("hyp")} for c in hucreler}


def _damga(ctx, metin):
    return ("KURU — SAHTE MÜHÜR/GİRDİ; GERÇEK KOŞUMDA KULLANILAMAZ. " if ctx["kuru"] else "") + metin


def beklenti_c100(ctx, hucreler, satirlar):
    n_as = {a: sum(1 for j in satirlar if j["asama"] == a) for a in sorted({j["asama"] for j in satirlar})}
    son = max(n_as)
    mek = [dict(_SONLU)] + _acc_kurallari("cifar100") + [_termal()]
    asama = {}
    for a, sinif in ((2, "g1"), (3, "g05"), (4, "g2")):
        if a in n_as:
            asama[str(a)] = {"aciklama": f"İLK BLOK seed {SEED_C100} — {G_ETIKET[sinif]} sınıfı ({n_as[a]} satır; FİNAL koşumlar, atılmaz). "
                                         "Kapı MEKANİK: kurulum/süre/termal/tavan",
                             "kurallar": mek + [_sure_band(ctx["G"][sinif], G_ETIKET[sinif])] + ([dict(_KOLLAR)] if n_as[a] > 1 else [])
                             + [_min(n_as[a])]}
    asama[str(son)] = {"aciklama": f"KALAN ({n_as[son]} satır; seed-öncelikli serpiştirme). Kuyruk bu aşamada kapı KOŞMAZ (son aşama) → şef: "
                                   f"beklenti_kontrol --asama {son} + `k5_kuyruk_uret.py denetle --kuyruk {AD_C100}` (HER koşum kendi G ±%5 + "
                                   "termal). Süre bandı varyant başına olduğundan burada yalnız mekanik süre",
                       "kurallar": [dict(_SONLU)] + _acc_kurallari("cifar100") + [_termal(), dict(_FARKLI), dict(_KOLLAR),
                                    {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": 900,
                                     "kaynak": "mekanik: CUDA-event süresi pozitif ve asılma bekçisi içinde (en uzun satır 2T_94 ≈ 105 s)"},
                                    _min(len(satirlar), "ön kayıt §5: bütün final satırları (n = 40; H_P5 kolları n_uç = 69)")]}
    return {"_aciklama": _damga(ctx, "ÖN-KAYIT (K5, deney-yürütücü; koşumdan ÖNCE, sonra DEĞİŞTİRİLMEZ). Kaynak: TUR4-PLAN §4, ON-KAYIT §2–§5, "
                                     "§8–§9. Bütün satırlar TEST kipi (--bolum test --egitim-kumesi split); test kilidi (sonuclar/TEST_KILIDI_ACIK) "
                                     "yoksa rakip_kos/b1_kos rc=3 ile reddeder. Kapılar YALNIZ mekanik: İHLAL'de teşhis; ıraksama gerçekse "
                                     "aynı satırlar yeni adla AYNEN sürdürülür (seed/kol düşürme YOK, ön kayıt §9-§11). 0.793 İNCELE "
                                     "kuralı ≤2·T_94 satırları içindir (B1 dahil)."),
            "metrik": "test_acc", "yon": "max", "_mühür": {k: ctx[k] for k in ("yol", "sha256", "gercek", "aday", "n", "n_uc", "T94")},
            "_hucreler": _r_ozet(hucreler), "asama": asama}


def beklenti_betimsel(ctx, hucreler, satirlar):
    n_as = {a: sum(1 for j in satirlar if j["asama"] == a) for a in sorted({j["asama"] for j in satirlar})}
    son = max(n_as)
    asama = {}
    for c, a in zip(hucreler, (2, 3)):
        asama[str(a)] = {"aciklama": f"İLK BLOK seed {SEED_C100} — {c.ad} (G={c.G:g} s)",
                         "kurallar": [dict(_SONLU)] + _acc_kurallari("cifar100", incele=False) + [_termal(), _sure_band(c.G, c.sinif),
                                                                                                  _min(1)]}
    asama[str(son)] = {"aciklama": "KALAN (betimsel; son aşama, kuyruk kapı koşmaz)",
                       "kurallar": [dict(_SONLU)] + _acc_kurallari("cifar100", incele=False) + [_termal(), dict(_FARKLI),
                                                                                                _min(len(satirlar))]}
    return {"_aciklama": _damga(ctx, "ÖN-KAYIT (K5 betimsel T_95/T_96; Holm DIŞI; koşumdan ÖNCE). B0 reçete portları (airbench95 15 ep, "
                                     "airbench96 37 ep) kendi tanım bütçelerinde. R @T_95/T_96 YOK (Φ_T aile seçimi uygulanmadı)."),
            "metrik": "test_acc", "yon": "max", "_hucreler": _r_ozet(hucreler), "asama": asama}


def beklenti_hedef_b0(ctx, veri, hucre, satirlar):
    n_as = {a: sum(1 for j in satirlar if j["asama"] == a) for a in sorted({j["asama"] for j in satirlar})}
    son = max(n_as)
    bant = {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": round(hucre.bant[0], 3), "ust": round(hucre.bant[1], 3),
            "kaynak": f"P: B0 9.9 ep {veri} kalibrasyon öngörüsü {hucre.beklenen_sn:.2f} s ±%10 (KAL2 uydurma bağıl RMS %0.57, maks %2.6 — "
                      "ON-KAYIT §3.2; ±%10 ≈ 4× maks artık). T_94^hedef BU koşumlarla tanımlanır; bant dışı = WDDM taşması/termal → teşhis"}
    asama = {"2": {"aciklama": f"İLK B0 seed {SEED_HEDEF} (FİNAL; atılmaz). YALNIZ süre/termal (hedef doğruluğu okunmaz)",
                   "kurallar": [dict(_SONLU), bant, _termal(), _min(n_as.get(2, 0))]}}
    asama[str(son)] = {"aciklama": f"B0 seed {SEED_HEDEF + 1}–{SEED_HEDEF + N_HEDEF_ILK - 1}: süre/termal. Doğruluk denetimi YALNIZ k5-{KISA_AD[veri]} "
                                   "bittikten SONRA (`denetle --kuyruk k5-...-b0 --dogruluk`, yalnız GEÇTİ/İHLAL)",
                       "kurallar": [dict(_SONLU), bant, _termal(), _min(len(satirlar), f"T_94^hedef: ilk {N_HEDEF_ILK} B0 final seed'i")]}
    return {"_aciklama": _damga(ctx, f"ÖN-KAYIT (K5 hedef {veri} aşama 1/2; koşumdan ÖNCE). T_94^hedef = bu {N_HEDEF_ILK} koşumun "
                                     "sure_gecerli=1 MEDYAN egitim_sure_sn'si (ON-KAYIT §4); doğrulukları final analizine B0 kolu olarak girer, "
                                     "HİÇBİR seçim için okunmaz. Satırlar --konsol-maske (§1 birlikte-açılma)."),
            "metrik": "egitim_sure_sn", "yon": "min", "_hucreler": _r_ozet([hucre]), "asama": asama}


def beklenti_hedef(ctx, veri, T, hucreler, satirlar):
    n_as = {a: sum(1 for j in satirlar if j["asama"] == a) for a in sorted({j["asama"] for j in satirlar})}
    son = max(n_as)
    asama = {"2": {"aciklama": "İLK BLOK (her kolun ilk seed'i; FİNAL). YALNIZ süre/termal (doğruluk kapıda okunmaz, §1)",
                   "kurallar": [dict(_SONLU), _sure_band(T, f"T_94^{KISA_AD[veri]}"), _termal(), _min(n_as.get(2, 0))]},
             str(son): {"aciklama": "KALAN (son aşama; kuyruk kapı koşmaz). Bu aşamanın denetimi (doğruluk kuralları dahil) YALNIZ kuyruk "
                                    "bittikten sonra şef tarafından: beklenti_kontrol --asama 3 + `denetle --dogruluk`",
                        "kurallar": [dict(_SONLU), _sure_band(T, f"T_94^{KISA_AD[veri]}"), _termal()]
                        + _acc_kurallari(veri, incele=False) + [_min(len(satirlar), "ön kayıt §5: hedef final n = 40 (B0 ilk 5 ayrı kuyrukta)")]}}
    return {"_aciklama": _damga(ctx, f"ÖN-KAYIT (K5 hedef {veri} aşama 2/2; koşumdan ÖNCE). T_94^hedef = {T:.4f} s (k5-{KISA_AD[veri]}-b0 "
                                     "ilk 5 B0 seed'inin medyanı; yalnız süre alanları okundu). Satırlar --konsol-maske."),
            "metrik": "egitim_sure_sn", "yon": "min", "_T94_hedef": T, "_hucreler": _r_ozet(hucreler), "asama": asama}


# ───────────────────────── kuyruk kurucular ─────────────────────────
def _seedler(bas, n):
    return tuple(range(bas, bas + n))


def kur_cifar100(ctx, b2, tablo, py=PY_VARSAYILAN, politika="test", betimsel_n=N_BETIMSEL_UST):
    n, nu, G = ctx["n"], ctx["n_uc"], ctx["G"]
    S, SU = _seedler(SEED_C100, n), _seedler(SEED_C100, nu)
    H = []
    for g in G_ADLARI:
        H.append(_r_hucre(ctx, "cifar100", g, G[g], S, tablo, py, politika, False))
    for g in G_ADLARI:
        H.append(_b0_hucre("cifar100", g, G[g], S if g == "g1" else SU, tablo, py, politika, False))
    for g in G_ADLARI:
        H.append(_b2_hucre(ctx, b2[g], "cifar100", g, G[g], S if g == "g1" else SU, tablo, py, politika, False))
    H.append(_b1_hucre(ctx, S, py))
    for geri in ABL_ADAY[ctx["aday"]]:
        H.append(_abl_hucre(ctx, geri, G["g1"], _seedler(SEED_C100, N_ABL), tablo, py, politika))
    ilk = {"g1": 2, "g05": 3, "g2": 4}
    satirlar = asamali(H, lambda c, s: ilk[c.sinif] if s == SEED_C100 else None, ctx)
    out = {AD_C100: (satirlar, beklenti_c100(ctx, H, satirlar), H)}
    if betimsel_n:
        if not (1 <= betimsel_n <= N_BETIMSEL_UST):
            raise Ret(f"--betimsel-seed {betimsel_n}: 0 (yok) ya da 1–{N_BETIMSEL_UST} (§4 '≤10 seed')")
        HB = _betimsel_hucreler(ctx, _seedler(SEED_C100, betimsel_n), tablo, py)
        sb = asamali(HB, lambda c, s: (2 if c.sinif == "airbench95" else 3) if s == SEED_C100 else None, ctx)
        out[AD_BETIMSEL] = (sb, beklenti_betimsel(ctx, HB, sb), HB)
    return out


def _b0_hedef_hucre(veri, seedler, tablo, py, politika, ad_ek=""):
    c = _b0_hucre(veri, "T94h", None, seedler, tablo, py, politika, True, bant=(0, 0), ad_ek=ad_ek)
    c.bant = ((1 - HEDEF_BANT_KAL) * c.beklenen_sn, (1 + HEDEF_BANT_KAL) * c.beklenen_sn)
    return c


def kur_hedef_b0(ctx, veri, tablo, py=PY_VARSAYILAN, politika="test", sure_tekrar=()):
    v = KISA_AD[veri]
    S = _seedler(SEED_HEDEF, N_HEDEF_ILK)
    if sure_tekrar:
        bad = [s for s in sure_tekrar if s not in S]
        if bad:
            raise Ret(f"--sure-tekrar {bad}: yalnız ilk-{N_HEDEF_ILK} B0 seed'leri ({S[0]}–{S[-1]})")
        c = _b0_hedef_hucre(veri, tuple(sorted(sure_tekrar)), tablo, py, politika, ad_ek="_suretekrar")
        c.etiket += " — SÜRE TEKRARI (§8 termal: yalnız süre; doğruluk ORİJİNAL koşumdan, bu koşumun doğruluğu analize GİRMEZ)"
        satirlar = [c.satir(s, 3, ctx) for s in c.seedler]
        bek = beklenti_hedef_b0(ctx, veri, c, [dict(j, asama=3) for j in satirlar])
        bek["asama"].pop("2", None)
        return {f"k5-{v}-b0-suretekrar": (satirlar, bek, [c])}
    c = _b0_hedef_hucre(veri, S, tablo, py, politika)
    satirlar = asamali([c], lambda c_, s: 2 if s == SEED_HEDEF else None, ctx)
    return {f"k5-{v}-b0": (satirlar, beklenti_hedef_b0(ctx, veri, c, satirlar), [c])}


def kur_hedef(ctx, b2, veri, T, tablo, py=PY_VARSAYILAN, politika="test"):
    v = KISA_AD[veri]
    n = ctx["n"]
    S = _seedler(SEED_HEDEF, n)
    H = [_r_hucre(ctx, veri, "T94h", T, S, tablo, py, politika, True),
         _b2_hucre(ctx, b2["g1"], veri, "T94h", T, S, tablo, py, politika, True, akt_ad=True)]
    b0 = _b0_hucre(veri, "T94h", T, tuple(s for s in S if s >= SEED_HEDEF + N_HEDEF_ILK), tablo, py, politika, True)
    H.append(b0)
    for c in H:
        c.etiket = c.etiket.replace("@T94h", f"@T_94^{v}")
    ilk = {c.ad: min(c.seedler) for c in H}
    satirlar = asamali(H, lambda c, s: 2 if s == ilk[c.ad] else None, ctx)
    return {f"k5-{v}": (satirlar, beklenti_hedef(ctx, veri, T, H, satirlar), H)}


# ───────────────────────── T_94^hedef (YALNIZ süre alanları) ─────────────────────────
def t_hedef_oku(kok, veri, kuru=False):
    """k5-<h>-b0* kuyruklarının B0 seed 2000–2004 koşumlarından T_94^hedef. metrics'ten YALNIZ egitim_sure_sn ve sure_gecerli okunur
    (doğruluk anahtarlarına dokunulmaz). Seed başına: orijinal koşum sure_gecerli=1 ise o; değilse aynı seed'in _suretekrar koşumu."""
    v = KISA_AD[veri]
    on = ("KURU_" if kuru else "") + f"B0_FINAL_{v}_T94h"
    S = _seedler(SEED_HEDEF, N_HEDEF_ILK)
    bulunan = {s: {"orj": [], "tekrar": []} for s in S}
    for d in sorted((Path(kok) / "runs").glob("*/")):
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            j = json.loads((d / ".done").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not str(c.get("kuyruk", "")).startswith(f"k5-{v}-b0"):
            continue
        vy, s = c.get("varyant"), int(c.get("seed", -1))
        if s not in bulunan or vy not in (on, on + "_suretekrar") or j.get("rc") != 0:
            continue
        m = j.get("metrics") or {}
        kayit = {"run": d.name, "sure": m.get("egitim_sure_sn"), "sure_gecerli": m.get("sure_gecerli")}
        bulunan[s]["tekrar" if vy.endswith("_suretekrar") else "orj"].append(kayit)
    secim, eksik = {}, []
    for s in S:
        aday = [k for k in bulunan[s]["orj"] + bulunan[s]["tekrar"]
                if k["sure_gecerli"] == 1 and isinstance(k["sure"], (int, float)) and math.isfinite(k["sure"])]
        if not bulunan[s]["orj"]:
            eksik.append(f"s{s}: rc=0 orijinal koşum yok")
        elif not aday:
            eksik.append(f"s{s}: sure_gecerli=1 koşum yok → `hedef-b0 --veri {v} --sure-tekrar {s}`")
        else:
            secim[s] = aday[0]
    if eksik:
        raise Ret(f"T_94^{v} hesaplanamaz: " + "; ".join(eksik))
    T = float(median(secim[s]["sure"] for s in S))
    return {"T": T, "seed": {s: {"run": secim[s]["run"], "sure": secim[s]["sure"]} for s in S},
            "tanim": f"medyan egitim_sure_sn, B0 seed {S[0]}–{S[-1]}, sure_gecerli=1 (ON-KAYIT §4)"}


# ───────────────────────── yazım / özet ─────────────────────────
def ozet(satirlar):
    kol = {}
    for j in satirlar:
        x = kol.setdefault(j["varyant"], {"n": 0, "seedler": [], "asama": set()})
        x["n"] += 1
        x["seedler"].append(int(j["seed"]))
        x["asama"].add(j["asama"])
    zam = sum(j["beklenen_egitim_sn"] for j in satirlar)
    duv = sum(j["beklenen_egitim_sn"] + j["ek_yuk_tahmin_sn"] for j in satirlar)
    asa = {}
    for j in satirlar:
        a = asa.setdefault(str(j["asama"]), {"satir": 0, "duvar_sn": 0.0})
        a["satir"] += 1
        a["duvar_sn"] += j["beklenen_egitim_sn"] + j["ek_yuk_tahmin_sn"]
    return {"satir": len(satirlar), "zamanlanan_sa": round(zam / 3600, 3), "duvar_gpu_sa": round(duv / 3600, 3),
            "asama": {k: {"satir": v["satir"], "duvar_gpu_sa": round(v["duvar_sn"] / 3600, 3)} for k, v in sorted(asa.items())},
            "varyant": {k: {"n": v["n"], "seed": f"{min(v['seedler'])}–{max(v['seedler'])}", "asama": sorted(v["asama"])}
                        for k, v in kol.items()}}


def yaz(kuyruklar, ctx, cikti_dir, uzerine_yaz, kuru, ek):
    """kuyruklar: ad → (satırlar, beklenti, hücreler). Önce BÜTÜN denetimler, sonra yazım (red varsa hiçbir şey yazılmaz)."""
    if ctx["kuru"]:
        if cikti_dir is None:
            kuru = True
        elif _altinda(cikti_dir, KUYRUK_DIR):
            raise Ret(f"--kuru-test çıktısı WS/kuyruk/ altına YAZILAMAZ: {cikti_dir}")
    else:
        cikti_dir = cikti_dir or KUYRUK_DIR
    oz = {"uretim": datetime.now().isoformat(timespec="seconds"), "KURU": ctx["kuru"], "betik": "scripts/k5_kuyruk_uret.py",
          "muhur": {k: ctx[k] for k in ("yol", "sha256", "gercek", "aday", "n", "n_uc", "T94", "T95", "T96", "b2_aktarim_G")},
          "uyarilar": list(ctx["uyarilar"]), **ek, "kuyruklar": {}}
    planlar = []
    for ad, (satirlar, bek, _) in kuyruklar.items():
        o = ozet(satirlar)
        if cikti_dir is not None:
            plan, red, durum, bdurum, sha = K4._plan(ad, satirlar, bek, cikti_dir, uzerine_yaz)
            if red:
                raise Ret("; ".join(red))
            planlar += plan
            o.update(durum=durum, beklenti_durum=bdurum, sha256=sha)
        else:
            o.update(durum="yazilmadi", beklenti_durum="yazilmadi", sha256=hashlib.sha256(K3.jsonl_metni(satirlar).encode()).hexdigest())
        oz["kuyruklar"][ad] = o
    oz["toplam_duvar_gpu_sa"] = round(sum(o["duvar_gpu_sa"] for o in oz["kuyruklar"].values()), 3)
    if cikti_dir is not None and not kuru:
        for yol, metin in planlar:
            K3.atomik_yaz(yol, metin)
        oy = Path(cikti_dir) / "k5_uretim_ozeti.json"
        try:
            eski = json.loads(oy.read_text(encoding="utf-8")) if oy.exists() else {}
        except json.JSONDecodeError:
            eski = {}
        eski.setdefault("kuyruklar", {}).update(oz["kuyruklar"])
        eski.update({k: v for k, v in oz.items() if k != "kuyruklar"})
        K3.atomik_yaz(oy, json.dumps(eski, ensure_ascii=False, indent=2) + "\n")
    oz["yazildi"] = bool(cikti_dir is not None and not kuru)
    oz["cikti_dir"] = None if cikti_dir is None else str(cikti_dir)
    return oz


# ───────────────────────── denetle (koşum sonrası; süre + termal [+ doğruluk G/İ]) ─────────────────────────
def denetle(kok, kuyruk, dogruluk=False, kuyruk_dir=KUYRUK_DIR):
    satirlar = {(j["varyant"], str(j["seed"])): j for j in K3_oku(Path(kuyruk_dir) / f"{kuyruk}.jsonl")}
    out = []
    for d in sorted((Path(kok) / "runs").glob("*/")):
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            jd = json.loads((d / ".done").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if c.get("kuyruk") != kuyruk:
            continue
        j = satirlar.get((c.get("varyant"), str(c.get("seed"))))
        m = jd.get("metrics") or {}
        r = {"run": d.name, "varyant": c.get("varyant"), "seed": c.get("seed"), "rc": jd.get("rc"), "sorun": []}
        if j is None:
            r["sorun"].append("kuyruk dosyasında satırı yok")
        if jd.get("rc") != 0:
            r["sorun"].append(f"rc={jd.get('rc')}")
        else:
            s = m.get("egitim_sure_sn")
            if j is not None and not (isinstance(s, (int, float)) and j["sure_bandi_sn"][0] <= s <= j["sure_bandi_sn"][1]):
                r["sorun"].append(f"süre {s} ∉ {j['sure_bandi_sn']}")
            if m.get("sure_gecerli") != 1:
                r["sorun"].append("sure_gecerli≠1 (termal/başka süreç) → süre tekrarı")
            if dogruluk:
                a = m.get("test_acc")
                veri = (j or {}).get("veri", "cifar100")
                ok = isinstance(a, (int, float)) and math.isfinite(a) and ALT_SANS[veri] <= a < TAVAN
                if any(str(k).startswith("val_") for k in m):
                    r["sorun"].append("val_* anahtarı (test kipi değil?)")
                if not ok:
                    r["sorun"].append("doğruluk denetimi İHLAL (sonlu/şans-üstü/tavan; değer basılmaz)")
        out.append(r)
    eksik = sorted(set(satirlar) - {(r["varyant"], str(r["seed"])) for r in out if r["rc"] == 0})
    return {"kosum": out, "eksik": [f"{v}/s{s}" for v, s in eksik]}


def K3_oku(yol):
    if not Path(yol).exists():
        raise Ret(f"kuyruk dosyası yok: {yol}")
    return [json.loads(x) for x in Path(yol).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]


# ───────────────────────── CLI ─────────────────────────
def baglam(a, tablo):
    ctx = muhur_oku(a.muhur, a.aday, a.kuru_test, a.kalibrasyon, tablo=tablo)
    return ctx


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    c = sp.add_parser("cifar100")
    hb = sp.add_parser("hedef-b0")
    h = sp.add_parser("hedef")
    for x in (c, hb, h):
        x.add_argument("--aday", required=True, choices=R.ADAYLAR)
        x.add_argument("--b2-donmus", required=True)
        x.add_argument("--muhur", default=str(MUHUR))
        x.add_argument("--kuru-test", action="store_true", help="sahte mühür/donmuş kabul; KURU damgası; WS/kuyruk'a yazılmaz")
        x.add_argument("--kuru", action="store_true", help="hiçbir şey yazma; yalnız özet")
        x.add_argument("--uzerine-yaz", action="store_true")
        x.add_argument("--cikti-dir", default=None)
        x.add_argument("--py", default=PY_VARSAYILAN)
        x.add_argument("--kalibrasyon", default=str(KALIBRASYON))
        x.add_argument("--n-deger", default="test", choices=["test", "val"], help="Φ_T t_sabit'i için değerlendirme kümesi boyutu")
    c.add_argument("--betimsel-seed", type=int, default=5, help="T_95/T_96 betimsel B0 seed sayısı (0 = üretme)")
    for x in (hb, h):
        x.add_argument("--veri", required=True, choices=["tiny", "in32"])
    hb.add_argument("--sure-tekrar", default="", help="süre tekrarı gereken ilk-5 B0 seed'leri (virgüllü)")
    h.add_argument("--T-hedef-kuru", type=float, default=None, help="YALNIZ --kuru-test: koşum yokken T_94^hedef yerine")
    th = sp.add_parser("t-hedef")
    th.add_argument("--veri", required=True, choices=["tiny", "in32"])
    th.add_argument("--kuru-test", action="store_true")
    dn = sp.add_parser("denetle")
    dn.add_argument("--kuyruk", required=True)
    dn.add_argument("--dogruluk", action="store_true", help="doğruluk denetimi (yalnız GEÇTİ/İHLAL; değer basılmaz)")
    dn.add_argument("--kuyruk-dir", default=str(KUYRUK_DIR))
    a = p.parse_args(argv)
    try:
        if a.komut == "t-hedef":
            r = t_hedef_oku(WS, VERI_KISA[a.veri], a.kuru_test)
            print(f"T_94^{a.veri} = {r['T']:.4f} s ({r['tanim']})")
            for s, x in r["seed"].items():
                print(f"  s{s}  {x['sure']:.3f} s  {x['run']}")
            return 0
        if a.komut == "denetle":
            r = denetle(WS, a.kuyruk, a.dogruluk, a.kuyruk_dir)
            kotu = [x for x in r["kosum"] if x["sorun"]]
            for x in kotu:
                print(f"  {x['varyant']:<34} s{x['seed']:<5} rc={x['rc']}  " + "; ".join(x["sorun"]))
            print(f"{len(r['kosum'])} koşum, {len(kotu)} sorunlu, {len(r['eksik'])} eksik satır" +
                  (f" (ilk: {r['eksik'][:5]})" if r["eksik"] else ""))
            return 1 if kotu or r["eksik"] else 0
        if a.kuru_test and a.cikti_dir and _altinda(a.cikti_dir, KUYRUK_DIR):
            raise Ret(f"--kuru-test çıktısı WS/kuyruk/ altına YAZILAMAZ: {a.cikti_dir}")
        tablo = R.tablo_yukle(a.kalibrasyon)
        ctx = baglam(a, tablo)
        b2 = b2_donmus_oku(a.b2_donmus, ctx, tablo)
        cd = Path(a.cikti_dir) if a.cikti_dir else None
        ek = {"n_deger_politikasi": a.n_deger, "kalibrasyon_sha256_dosya": sha_dosya(a.kalibrasyon),
              "b2_donmus": {g: {"yol": x["yol"], "sha256": x["sha256"], "kip": x["kip"], "aktarim": x["aktarim"]} for g, x in b2.items()}}
        if a.komut == "cifar100":
            Q = kur_cifar100(ctx, b2, tablo, a.py, a.n_deger, a.betimsel_seed)
        elif a.komut == "hedef-b0":
            st = tuple(int(x) for x in a.sure_tekrar.split(",") if x.strip())
            Q = kur_hedef_b0(ctx, VERI_KISA[a.veri], tablo, a.py, a.n_deger, st)
        else:
            veri = VERI_KISA[a.veri]
            if a.T_hedef_kuru is not None:
                if not a.kuru_test:
                    raise Ret("--T-hedef-kuru yalnız --kuru-test ile (gerçek T_94^hedef YALNIZ B0 ilk-5 koşumlarından)")
                T, tk = float(a.T_hedef_kuru), {"T": float(a.T_hedef_kuru), "tanim": "KURU: elle verilen T (ölçüm DEĞİL)"}
            else:
                tk = t_hedef_oku(WS, veri, a.kuru_test)
                T = tk["T"]
            ek["T94_hedef"] = tk
            Q = kur_hedef(ctx, b2, veri, T, tablo, a.py, a.n_deger)
        oz = yaz(Q, ctx, cd, a.uzerine_yaz, a.kuru, ek)
    except (Ret, K3.Ret, R.RHatasi, B.Durdur, BD.KalibrasyonHatasi, BD.ButceHatasi, KeyError) as e:
        neden = e.neden if isinstance(e, B.Durdur) else e
        print(f"[k5_kuyruk_uret] REDDEDİLDİ (rc=2): {neden}", file=sys.stderr)
        return 2
    if oz["KURU"]:
        print("*** KURU TEST — sahte mühür/girdi; bu kuyruklar GERÇEK K5'te KULLANILAMAZ ***")
    for u in oz["uyarilar"]:
        print(f"UYARI: {u}")
    for ad, o in oz["kuyruklar"].items():
        asa = ", ".join(f"a{k}={x['satir']}" for k, x in o["asama"].items())
        print(f"{ad:<24} {o['satir']:>4} satır ({asa})  zamanlanan {o['zamanlanan_sa']:.2f} sa  ~{o['duvar_gpu_sa']:.2f} GPU-sa (duvar)  "
              f"kuyruk:{o['durum']}  beklenti:{o['beklenti_durum']}")
        for v, x in o["varyant"].items():
            print(f"    {v:<40} n={x['n']:<3} seed {x['seed']}  aşama {x['asama']}")
    if "T94_hedef" in oz:
        print(f"T_94^hedef = {oz['T94_hedef']['T']:.4f} s ({oz['T94_hedef']['tanim']})")
    print(f"TOPLAM ~{oz['toplam_duvar_gpu_sa']:.2f} GPU-sa (duvar tahmini; ek yük modeli 30 + c_w·E·n_deger/5000 s)")
    print(("yazıldı → " + oz["cikti_dir"] + " (BAŞLATILMADI)") if oz["yazildi"] else "hiçbir şey yazılmadı (kuru)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

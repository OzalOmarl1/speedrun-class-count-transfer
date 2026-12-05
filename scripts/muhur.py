# -*- coding: utf-8 -*-
"""
muhur.py — ön kaydın MÜHÜR yürütme paketi (TUR4-PLAN §3 "Mühür adımları" 2–5; ON-KAYIT-TASLAK §2.3, §3.1, §3.2, §5, §13).
GPU YOK, torch İÇE AKTARILMAZ (r_hyp_uret / n_dev_say / b2_tpe / butce_doldurucu / istatistik / guc_hesabi yalnız numpy+optuna+stdlib).
ON-KAYIT-TASLAK.md'yi HİÇBİR alt komut DEĞİŞTİRMEZ (şef elle doldurur; `muhurle` yalnız okur, kopyasını sonuclar/muhur/'a koyar).
Test kümesine ve hedef-val doğruluklarına hiçbir alt komut bakmaz: yalnız CIFAR-100 val koşumları (meta veri=cifar100, bolum=val) okunur;
`t94-hedef` hedef koşumlarından YALNIZ süre anahtarlarını okur; `b2-dondur --kume tiny` maskeli dondurulmus.json'dan yalnız ayar/bütçe okur.

Alt komutlar (sıra = runbook `rakip/B2-K5-RUNBOOK.md`):
  hazirla --aday {C,B,A} [--bitis ISO] [--tahlil <tahlil-tur4.md>]
      H11 seçimi (tahlilci, S0–S3) SONRASI. Hepsini mekanik koşturur ve ON-KAYIT'a yazılacak değerleri
      sonuclar/muhur/muhur_degerleri.json'a döker (+ metin önerileri):
        1. r_hyp_uret hepsi --aday X → sonuclar/r_hyp/R_{cifar100,tiny,in32}_params.json (+ sha256) ve CIFAR-100 @G tablosu
        2. n_dev_say (--baslangic 2026-10-19T07:35:00, --bitis = şimdi, --G 26.21 52.42 104.84) → sonuclar/muhur/n_dev.json,
           dev_sureler.json; damgasız (koşan/ölü) koşum varsa DUR (rc=2)
        3. b2_tpe.pareto_pay (tavan, taban 70) → G payları, deneme sayıları (N−50)/2, B2 `ara` komutları + GPU-sa tahmini
        4. b2_tpe uzay (u = max(10, 2·m*, 40), m* = R'nin CIFAR-100 head_lr_mult'u) → sonuclar/muhur/b2_uzay_c100.json (+kapsama
           R_cifar100), b2_uzay_tiny.json (--hedef-genislet R_tiny + kapsama R_tiny); kapsanmayan varsa DUR (rc=2)
        5. kalibrasyon / uygunluk sha256'larının ön-kayıttaki değerlerle karşılaştırılması
        6. σ̂_d kuralı (ON-KAYIT §5): B0_ab94 @T (100–104 ∪ 200–214), H03_ep0p5x @½T, H03_ep2x @2T (200–214), seçilen adayın
           H11_X_g05/g1/g2 (300–314) → s_c, tek yönlü F testi (p < 0.05/hücre sayısı), s*, σ̂_d = √2·s*, n̂; n̂ ≤ 40 → n = 40,
           n̂ > 40 → KULLANICIYA BİLDİR (n yazılmaz). n_uç = 69 denetimi (guc_hesabi.hp5_sd, H03 hücreleri).
        7. tur 4 koşum dökümü (§10-24 sapmaları için: eksik/çift seed, rc≠0, süre bandı ±%5, sure_gecerli=0, ıraksama)
      MUHUR.json zaten varsa rc=2 (mühürden sonra yeniden hazırlık yok).
  kontrol
      ON-KAYIT'ta kalan `[MÜHÜR-ÖNCESİ` işaretlerini satır numarasıyla listeler (0 olmalı) + muhur_degerleri.json varsa değer izleri
      (R JSON sha256 önekleri, uzay özeti, N_dev sayısı) ON-KAYIT'ta geçiyor mu. rc 0 = temiz, 1 = eksik var, 2 = girdi yok.
  muhurle
      kontrol temiz OLMALI; R JSON / uzay dosyaları hazirla'dan beri değişmemiş OLMALI; n_dev_say bitiş = mühür anı ile yeniden
      sayılır ve hazirla'nınkiyle AYNI olmalı (aksi rc=2 → hazirla'yı yeniden koş). Sonra ON-KAYIT + R JSON'ları +
      butce_kalibrasyon.json + hucre_uygunluk.json + B2 uzay özetleri (+ n_dev, değerler, kod dosyaları) sha256 →
      sonuclar/muhur/MUHUR.json, MUHUR.txt (sha256sum biçimi) ve ON-KAYIT-MUHURLU.md (salt kopya). Biri bile varsa rc=2, ÜZERİNE YAZMAZ.
  b2-dondur --kume {c100,tiny}
      B2 araması bittikten sonra: dondurulmus.json'ların mühürle tutarlılığı (kip gerçek, veri, T, uzay özeti, kalibrasyon sha, n_b2 =
      mühürdeki pay, deneme sayısı tamam, ½T/2T'de ikinci başlangıç = T_94 donmuşu) → sonuclar/muhur/B2_DONMUS_<kume>.json (üzerine yazmaz).
  t94-hedef --veri {tinyimagenet32,imagenet32_100} --kuyruk REGEX
      T_94^hedef = B0'ın hedefteki seed 2000–2004 koşumlarının MEDYAN egitim_sure_sn'si (yalnız sure_gecerli=1; seed başına en son
      geçerli koşum). Yalnız süre anahtarları okunur. → sonuclar/muhur/T94_hedef_<veri>.json (üzerine yazmaz).
  kilit-kontrol --secenek {a,b} [--sapma-beyanli]
      Test kilidi açma ön koşulları (ON-KAYIT §9): mühür var, mühürlü dosyalar değişmemiş, B2 donmuş, (a: T_94^hedef + B2-hedef
      Tiny donmuş), kilit kapalı, hiçbir metrics.json'da test_* yok, koşan kuyruk/damgasız koşum yok. KİLİDİ AÇMAZ; rc=0 ise şefin
      açma komutunu basar.

Kullanım (Git Bash, env.sh):  CUDA_VISIBLE_DEVICES="" "$PY" $WS/scripts/muhur.py <alt komut> [...]   (--kok varsayılan $WS)
Çıkış kodları: 0 tamam · 1 kontrol eksik · 2 girdi/tutarlılık hatası (DUR + şef) · 3 test kilidi/test metriği ihlali.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import butce_doldurucu as BD  # noqa: E402
import b2_tpe as B2  # noqa: E402  (optuna; torch YOK)
import guc_hesabi as GH  # noqa: E402
import istatistik as I  # noqa: E402
import n_dev_say as N  # noqa: E402
import r_hyp_uret as R  # noqa: E402

# ── ön-kayıtlı sabitler ──
BASLANGIC = "2026-10-19T07:35:00"                  # K3.5 başı (ON-KAYIT §2.3; TUR4-PLAN §3)
GRID = (26.21, 52.42, 104.84)                      # G = {½, 1, 2}·T_94
G_ETIKET = ("g05", "g1", "g2")
M_MAX_TEST = 40.0                                  # H05b: m40 kararlı, m80 çöktü (ON-KAYIT §2.3)
BEKLENEN_SHA = {"butce_kalibrasyon.json": "8671756ecceed6895b87e6494a7d11ddc6a945f058c23647c1012d095384b56d",
                "hucre_uygunluk.json": "0b82e28a7f1915b802b1bf2992a81151184caaa90ee652e7218ebfae46d52e0c"}
BEKLENEN_UZAY_OZETI = "8c23ee5be6b5afec"           # 2026-10-25 kuru çalıştırma (ON-KAYIT §2.3)
N_PLAN, N_UC_PLAN = 40, 69                         # ON-KAYIT §5 (KULLANICI (3), (B))
T95, T96 = 174.94, 638.57                          # ON-KAYIT §4 (betimsel; B0_ab95v2 / B0_ab96 K3 medyanları)
S_TARAMA, S_DOGRULAMA, S_BIRLESIM = list(range(100, 105)), list(range(200, 215)), list(range(300, 315))
KUYRUK_TUR1 = r"^k4-tur1-(v2|dogrulama)$"          # tahlil_tur23 K_TUR1 ile aynı (durdurulan ilk k4-tur1 hariç)
KUYRUK_TUR4 = r"^k4-tur4(-v\d+)?$"                 # k4-tur4 + tur4-devam (k4-tur4-v2)
SIGMA_B0 = (("B0_ab94 @T_94 (100–104 ∪ 200–214)", "B0_ab94", S_TARAMA + S_DOGRULAMA, KUYRUK_TUR1),
            ("H03_ep0p5x @½T_94 (200–214)", "H03_ep0p5x", S_DOGRULAMA, KUYRUK_TUR1),
            ("H03_ep2x @2T_94 (200–214)", "H03_ep2x", S_DOGRULAMA, KUYRUK_TUR1))
IRAKSAMA_ESIK = 0.02                               # H11 öldürme kuralı: val < 0.02 ya da sonlu değil
SURE_BANT = 0.05
HP5_SEED = 20261019                                # guc_hesabi varsayılan tohumu (--hp5-olcum yolu; hp5_sd sim 200 000)
ISARET = "[MÜHÜR-ÖNCESİ"
HEDEF_SEED = (2000, 2001, 2002, 2003, 2004)        # T_94^hedef: B0'ın ilk 5 final seed'i (ON-KAYIT §4)
KOD_DOSYALARI = ("scripts/r_hyp_uret.py", "scripts/b2_tpe.py", "scripts/b2_aktarim.py", "scripts/butce_doldurucu.py",
                 "scripts/n_dev_say.py", "scripts/rakip_kos.py", "scripts/istatistik.py", "scripts/pareto.py",
                 "scripts/guc_hesabi.py", "scripts/muhur.py", "varyantlar/ortak/airbench94.py",
                 "varyantlar/H05_headlr/airbench94_headlr.py", "varyantlar/B2_birlesik/airbench94_b2.py")


class MuhurHatasi(Exception):
    def __init__(self, rc, neden):
        super().__init__(neden)
        self.rc, self.neden = rc, neden


# ───────────── yardımcılar ─────────────
def simdi():
    return datetime.now().isoformat(timespec="seconds")


def sha256(yol):
    return hashlib.sha256(Path(yol).read_bytes()).hexdigest()


def sha_veya_none(yol):
    try:
        return sha256(yol)
    except OSError:
        return None


def jyukle(yol):
    try:
        return json.loads(Path(yol).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, NotADirectoryError):
        return None


def jyaz(yol, veri):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, yol)


def jyaz_yeni(yol, veri):
    """Yalnız YOKSA yazar ('x' kipi; yarış durumunda da üzerine yazmaz)."""
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "x", encoding="utf-8") as f:
        f.write(json.dumps(veri, ensure_ascii=False, indent=2) + "\n")


class Yollar:
    def __init__(self, kok):
        self.kok = Path(kok)
        self.onkayit = self.kok / "hipotezler" / "ON-KAYIT-TASLAK.md"
        self.kal = self.kok / "sonuclar" / "kalibrasyon" / "butce_kalibrasyon.json"
        self.uyg = self.kok / "sonuclar" / "kalibrasyon" / "hucre_uygunluk.json"
        self.rdir = self.kok / "sonuclar" / "r_hyp"
        self.mdir = self.kok / "sonuclar" / "muhur"
        self.b2dir = self.kok / "sonuclar" / "b2"
        self.runs = self.kok / "runs"
        self.kilit = self.kok / "sonuclar" / "TEST_KILIDI_ACIK"
        self.degerler = self.mdir / "muhur_degerleri.json"
        self.ndev = self.mdir / "n_dev.json"
        self.dev_sureler = self.mdir / "dev_sureler.json"
        self.uzay_c100 = self.mdir / "b2_uzay_c100.json"
        self.uzay_tiny = self.mdir / "b2_uzay_tiny.json"
        self.muhur_json = self.mdir / "MUHUR.json"
        self.muhur_txt = self.mdir / "MUHUR.txt"
        self.onkayit_kopya = self.mdir / "ON-KAYIT-MUHURLU.md"

    def r_json(self, kisa):
        return self.rdir / f"R_{kisa}_params.json"

    def goreli(self, yol):
        try:
            return Path(yol).resolve().relative_to(self.kok.resolve()).as_posix()
        except ValueError:
            return str(yol)


R_KISA = (("cifar100", "cifar100"), ("tiny", "tinyimagenet32"), ("in32", "imagenet32_100"))


# ───────────── koşum okuma (yalnız CIFAR-100 val) ─────────────
def _meta_veri_bolum(meta):
    if not isinstance(meta, dict):
        return None, None
    v = meta.get("veri")
    if isinstance(v, dict):
        return v.get("veri"), v.get("bolum")
    return v, meta.get("bolum")


def run_dizinleri(runs):
    runs = Path(runs)
    if not runs.is_dir():
        return []
    return [d for d in sorted(runs.iterdir()) if d.is_dir() and d.name != "kuyruklar"]


def hucre_topla(runs, varyant, seedler, kuyruk_re):
    """(varyant, seed ∈ seedler, kuyruk ~ kuyruk_re) CIFAR-100 val koşumları; seed başına TAM BİR rc=0 koşum gerekir.
    Dönüş: {seed: {"run_id", "val_acc", "egitim_sure_sn", "sure_gecerli"}} + bilgi. Eksik/çift → MuhurHatasi(2); test_* → 3."""
    kre = re.compile(kuyruk_re)
    bul = {int(s): [] for s in seedler}
    rc_disi = []
    for d in run_dizinleri(runs):
        c = jyukle(d / "config.json")
        if not c or str(c.get("varyant")) != varyant or not kre.search(str(c.get("kuyruk") or "")):
            continue
        try:
            s = int(c.get("seed"))
        except (TypeError, ValueError):
            continue
        if s not in bul:
            continue
        dn, m = jyukle(d / ".done"), jyukle(d / "metrics.json")
        if isinstance(m, dict) and any(str(k).startswith("test_") for k in m):
            raise MuhurHatasi(3, f"{d.name}: metrics.json'da test_* anahtarı (kilit ihlali)")
        veri, bolum = _meta_veri_bolum(jyukle(d / "meta.json"))
        if veri != "cifar100" or bolum != "val":
            continue
        if not dn or dn.get("rc") != 0 or not isinstance(m, dict) or "val_acc" not in m:
            rc_disi.append({"run_id": d.name, "seed": s, "rc": (dn or {}).get("rc")})
            continue
        bul[s].append({"run_id": d.name, "val_acc": float(m["val_acc"]), "egitim_sure_sn": m.get("egitim_sure_sn"),
                       "sure_gecerli": m.get("sure_gecerli")})
    eksik = sorted(s for s, v in bul.items() if not v)
    cift = {s: [x["run_id"] for x in v] for s, v in bul.items() if len(v) > 1}
    if eksik or cift:
        raise MuhurHatasi(2, f"hücre {varyant} [{kuyruk_re}]: eksik seed {eksik} / çift seed {cift} (seed seçimi yok → DUR + şef)")
    return {s: v[0] for s, v in bul.items()}, rc_disi


def f_sf(F, d1, d2):
    """Tek yönlü F testi üst kuyruk olasılığı (tahlil_tur23.f_sf ile aynı)."""
    return I.betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * F))


def sigma_kurali(hucreler):
    """ON-KAYIT §5 mekanik kural (tahlil_tur23.kural ile aynı): hücre std'leri (pp), her hücre için havuzun geri kalanına karşı
    tek yönlü F testi (p < 0.05/k), s* = havuz ya da anlamlı büyük hücrelerin en büyüğü, σ̂_d = √2·s*, n̂ = seed_sayisi(σ̂_d)."""
    hc = []
    for ad, x in hucreler:
        x = [float(v) for v in x]
        if len(x) < 2 or not all(math.isfinite(v) for v in x):
            raise MuhurHatasi(2, f"σ̂_d hücresi {ad}: en az 2 sonlu değer gerekir")
        hc.append({"hucre": ad, "n": len(x), "df": len(x) - 1, "ort": float(np.mean(x)), "sd_pp": 100 * float(np.std(x, ddof=1))})
    k = len(hc)
    for i, h in enumerate(hc):
        dg = [hc[j] for j in range(k) if j != i]
        dfr = sum(d["df"] for d in dg)
        vr = sum(d["df"] * d["sd_pp"] ** 2 for d in dg) / dfr
        F = h["sd_pp"] ** 2 / vr if vr > 0 else float("inf")
        h.update({"F": F, "p_F": f_sf(F, h["df"], dfr) if math.isfinite(F) else 0.0, "esik": 0.05 / k})
    havuz = math.sqrt(sum(h["df"] * h["sd_pp"] ** 2 for h in hc) / sum(h["df"] for h in hc))
    buyuk = [h for h in hc if h["p_F"] < h["esik"]]
    s_star = max(h["sd_pp"] for h in buyuk) if buyuk else havuz
    sd = math.sqrt(2.0) * s_star
    n_hat = I.seed_sayisi(sd / 100.0)["n"]
    return {"hucreler": hc, "havuz_sd_pp": havuz, "s_star_pp": s_star, "s_star_kaynak": "en_kotu_hucre" if buyuk else "havuz",
            "buyuk": [h["hucre"] for h in buyuk], "sigma_d_hat_pp": sd, "n_hat": n_hat,
            "n": N_PLAN if n_hat <= N_PLAN else None, "kullaniciya_bildir": n_hat > N_PLAN,
            "karar": (f"n̂ = {n_hat} ≤ {N_PLAN} → n = {N_PLAN} (aşağı çekilmez)" if n_hat <= N_PLAN else
                      f"n̂ = {n_hat} > {N_PLAN} → MÜHÜRDEN ÖNCE KULLANICIYA BİLDİR (n̂'ye çık / n = 40'ta kal + δ gücü beyanı)")}


def n_uc_denetimi(h03_yarim, h03_iki):
    """ON-KAYIT §5 H_P5 n_uç: guc_hesabi --hp5-olcum yolu (aynı rng tohumu/sim), ölçülmüş H03 0.5×/2× hücreleri (B0 vekili)."""
    ea, eb = 1.0 - float(np.mean(h03_yarim)), 1.0 - float(np.mean(h03_iki))
    sa, sb = float(np.std(h03_yarim, ddof=1)), float(np.std(h03_iki, ddof=1))
    rng = np.random.default_rng(HP5_SEED)
    sd5, sda, sdb = GH.hp5_sd(rng, err_a=ea, err_b=eb, sd_a=sa, sd_b=sb)
    n5 = I.seed_sayisi(sd5, delta=GH.DELTA_REL, m=GH.M_HOLM)["n"]
    return {"girdi": {"err_yarimT": ea, "err_ikiT": eb, "sd_yarimT": sa, "sd_ikiT": sb, "delta_rel": GH.DELTA_REL,
                      "rng_seed": HP5_SEED, "kaynak": "H03_ep0p5x / H03_ep2x 200–214 (B0 vekili; ON-KAYIT §5)"},
            "sd_d_rel": sd5, "sd_r_yarimT": sda, "sd_r_ikiT": sdb, "formul_n": n5,
            "n_uc": N_UC_PLAN if n5 <= N_UC_PLAN else None, "kullaniciya_bildir": n5 > N_UC_PLAN,
            "karar": (f"formül {n5} ≤ {N_UC_PLAN} → n_uç = {N_UC_PLAN} (aşağı çekilmez)" if n5 <= N_UC_PLAN else
                      f"formül {n5} > {N_UC_PLAN} → KULLANICIYA BİLDİR")}


def tur4_dokumu(runs, aday):
    """H11 koşumlarının mekanik dökümü (§10-24 sapma satırı için). Doğruluk yalnız ıraksama eşiği için okunur (CIFAR-100 val)."""
    kre = re.compile(KUYRUK_TUR4)
    vre = re.compile(r"^H11_([ABC])_(g05|g1|g2)$")
    hucre = {}
    for d in run_dizinleri(runs):
        c = jyukle(d / "config.json")
        if not c:
            continue
        mv = vre.match(str(c.get("varyant")))
        if not mv or not kre.search(str(c.get("kuyruk") or "")):
            continue
        a, g = mv.group(1), mv.group(2)
        G = GRID[G_ETIKET.index(g)]
        h = hucre.setdefault(f"{a}_{g}", {"aday": a, "G": G, "rc0": 0, "rc_disi": [], "sure_gecersiz": [], "bant_disi": [],
                                          "iraksama": [], "seedler": [], "duvar_sn": 0.0})
        dn, m = jyukle(d / ".done"), jyukle(d / "metrics.json")
        if isinstance(m, dict) and any(str(k).startswith("test_") for k in m):
            raise MuhurHatasi(3, f"{d.name}: metrics.json'da test_*")
        if not dn:
            h["rc_disi"].append({"run_id": d.name, "rc": "damgasiz"})
            continue
        h["duvar_sn"] += float(dn.get("sure_sn") or 0.0)
        if dn.get("rc") != 0 or not isinstance(m, dict):
            h["rc_disi"].append({"run_id": d.name, "rc": dn.get("rc")})
            continue
        h["rc0"] += 1
        h["seedler"].append(int(c.get("seed")))
        va = m.get("val_acc")
        if va is None or not math.isfinite(float(va)) or float(va) < IRAKSAMA_ESIK:
            h["iraksama"].append(d.name)
        if m.get("sure_gecerli") != 1:
            h["sure_gecersiz"].append(d.name)
        es = m.get("egitim_sure_sn")
        if es is not None and abs(float(es) / G - 1.0) > SURE_BANT:
            h["bant_disi"].append({"run_id": d.name, "egitim_sure_sn": float(es), "oran": float(es) / G})
    for h in hucre.values():
        h["eksik_seed"] = sorted(set(S_BIRLESIM) - set(h["seedler"]))
        h["cift_seed"] = sorted({s for s in h["seedler"] if h["seedler"].count(s) > 1})
        h["seedler"] = sorted(set(h["seedler"]))
    dusen = sorted({h["aday"] for h in hucre.values() if h["iraksama"]})
    return {"hucreler": dict(sorted(hucre.items())), "dusen_aday_iraksama": dusen,
            "gpu_sa": sum(h["duvar_sn"] for h in hucre.values()) / 3600.0,
            "secilen_aday_iraksama": aday in dusen}


# ───────────── hazirla ─────────────
def r_ozet(aday, tb):
    """Seçilen adayın CIFAR-100 @G ve hedef Ψ özetleri (metin için)."""
    out = {"cifar100_G": []}
    for T in GRID:
        r = R.r_hyp("cifar100", aday, T=T, tablo=tb)
        out["cifar100_G"].append({"T": T, "epoch": r["phi"]["epoch"], "adim": r["phi"]["adim_toplam"],
                                  "min_adim_muaf": r["min_adim"]["muaf"], "hyp": r["hyp"]})
    for kisa, veri in R_KISA:
        r = R.r_hyp(veri, aday, T=None, tablo=tb)
        out[kisa] = {"psi": {k: r["psi"][k] for k in ("m_literal", "m", "koruma_bagladi", "lr", "batch_size", "genislik_izgara")},
                     "etkin": r["uygunluk"]["etkin"], "geri_cekilme": r["uygunluk"]["geri_cekilme"],
                     "t_sabit_sn": r["phi"]["t_sabit_sn"], "t_epoch_sn": r["phi"]["t_epoch_sn"],
                     "adim_per_epoch": r["phi"]["adim_per_epoch"], "atama_degistirme": r["atama_degistirme"]}
    out["a_c"] = {"m": R.A_M, **({"lr": R.A_LR} if aday in ("B", "A") else {}), **({"w": R.A_W} if aday == "A" else {})}
    out["bilesenler"] = list(R.ADAY_BILESEN[aday])
    return out


def b2_plan(pp, g_dokum, yollar):
    """Pareto payından `b2_tpe.py ara` komutları (T_94 ÖNCE; ½T/2T T_94 donmuşu ikinci başlangıçla) + GPU-sa tahmini."""
    kal = "$WS/sonuclar/kalibrasyon/butce_kalibrasyon.json"
    adlar = {GRID[1]: "c100_T94", GRID[0]: "c100_T94x05", GRID[2]: "c100_T94x2"}
    nok = {float(o["G"]): o for o in (g_dokum or {}).get("noktalar", [])}
    sira = [GRID[1], GRID[0], GRID[2]]
    komutlar, tahmin = [], []
    for G in sira:
        i = GRID.index(G)
        pay, den = pp["pay"][i], pp["deneme"][i]
        o = nok.get(float(G), {})
        hedef = math.ceil(1000.0 * float(o.get("gpu_sa_olcekli", 0.0))) / 1000.0
        ort = (float(o["duvar_sn"]) / o["n"]) if o.get("n") else None
        if pay == 0:
            komutlar.append({"G": G, "calisma": None, "aktarim": True,
                             "komut": f'"$PY" $WS/scripts/b2_aktarim.py --donmus $WS/sonuclar/b2/c100_T94/dondurulmus.json '
                                      f'--T {G:g} --veri cifar100 --kalibrasyon {kal} --seedler <K5 seedleri> '
                                      f'--cikti $WS/sonuclar/b2/aktarim/c100_T{G:g}.jsonl'})
            continue
        ek = "" if G == GRID[1] else " --ek-baslangic $WS/sonuclar/b2/c100_T94/dondurulmus.json"
        cmd = (f'"$PY" $WS/scripts/b2_tpe.py ara --kip gercek --calisma {adlar[G]} --n-b2 {pay} --T {G:g} '
               f'--kalibrasyon {kal} --gpu-sa-hedef {hedef:.3f} --head-lr-m-yildiz {{m_yildiz:g}} '
               f'--head-lr-m-max-test {M_MAX_TEST:g}{ek}')
        komutlar.append({"G": G, "calisma": adlar[G], "n_b2": pay, "deneme": den, "gpu_sa_hedef": hedef, "komut": cmd,
                         "izle": f'"$PY" $SK/kuyruk.py --kok $WS izle b2-{adlar[G]}'})
        sayi_sa = (2 * den + B2.N_DOGRULAMA) * ort / 3600.0 if ort else None
        tahmin.append({"G": G, "calisma": adlar[G], "sayi_esitligi_gpu_sa": sayi_sa, "gpu_sa_hedef": hedef,
                       "tahmin_gpu_sa": max(x for x in (sayi_sa, hedef) if x is not None),
                       "ort_duvar_sn_gelistirme": ort})
    return {"komutlar": komutlar, "tahmin": tahmin, "toplam_tahmin_gpu_sa": sum(t["tahmin_gpu_sa"] for t in tahmin),
            "not": "her G AYRI çalışma, SIRAYLA (aynı GPU'da ikinci eğitim yok); ½T/2T T_94 dondurulmus.json yazıldıktan SONRA"}


def metin_onerileri(d):
    nd, pp, uz, sg, nu, ro, aday = d["n_dev"], d["pareto_pay"], d["uzay"], d["sigma"], d["n_uc"], d["r_ozet"], d["aday"]
    nok = (nd.get("g_dokum") or {}).get("noktalar", [])
    rj = d["r_json"]
    gl = " / ".join(f"{o['n']}" for o in nok)
    gs = " / ".join(f"{o['gpu_sa_olcekli']:.2f}" for o in nok)
    cg = ro["cifar100_G"]
    h04 = ("H11'de **A seçildi** → genişliğin K-ataması TUT: w = clip_ızgara((K/10)^0.30103) (CIFAR-100 2, Tiny 2.46 → 2, IN32 geri "
           "çekilme 0.75×512)" if aday == "A" else
           "H11'de A seçilmedi → **K-ataması yanlışlandı, genişlik Φ_T'de reçete (w = 1)**")
    hc = "; ".join(f"{h['hucre']} {h['sd_pp']:.3f} (df {h['df']}, F {h['F']:.2f}, p {h['p_F']:.3g})" for h in sg["hucreler"])
    t4 = d["tur4"]
    t4s = []
    for k, h in t4["hucreler"].items():
        if h["rc_disi"] or h["sure_gecersiz"] or h["bant_disi"] or h["iraksama"] or h["eksik_seed"]:
            t4s.append(f"{k}: rc≠0 {len(h['rc_disi'])}, sure_gecerli≠1 {len(h['sure_gecersiz'])}, bant dışı {len(h['bant_disi'])}, "
                       f"ıraksama {len(h['iraksama'])}, eksik seed {h['eksik_seed']}")
    return {
        "§2.3_N_dev": (f"**N_dev = {nd['n_dev']}** (`n_dev_say.py --baslangic {BASLANGIC} --bitis {d['bitis']} --G "
                       f"{' '.join(f'{g:g}' for g in GRID)}`; KAL2 ek-dahil {nd['ek_dahil_n']} koşum / {nd['ek_dahil_gpu_sa']:.3f} GPU-sa; "
                       f"tekrar {nd['tekrar_sayisi']}; süre-geçersiz {nd['sure_gecersiz_sayisi']}); geliştirme GPU-sa **{nd['gpu_sa']:.2f}**; "
                       f"G dökümü ½T/T/2T {gl} koşum ({gs} GPU-sa, ölçekli); `b2_tpe.py pareto-pay` (tavan, taban 70): pay "
                       f"**{' / '.join(str(p) for p in pp['pay'])}** (toplam {pp['toplam']}, taban_ek {pp['taban_ek']}), deneme (N−50)/2 = "
                       f"{' / '.join(str(x) for x in pp['deneme'])}; aktarım G: {pp['aktarim'] or 'yok'}. "
                       f"`sonuclar/muhur/n_dev.json` sha256 {d['dosyalar']['n_dev']['sha256'][:8]}…"),
        "§2.3_uzay": (f"Mühür anı (`b2_tpe.py uzay --head-lr-m-yildiz {uz['m_yildiz']:g} --head-lr-m-max-test {M_MAX_TEST:g}`): "
                      f"u = {uz['c100']['head_lr_ust']:g}, uzay_ozeti **{uz['c100']['uzay_ozeti']}** (kapsama R_cifar100: "
                      f"{uz['c100']['kapsanmayan'] or 'tam, rc=0'}); B2-hedef Tiny `--hedef-genislet R_tiny_params.json`: uzay_ozeti "
                      f"{uz['tiny']['uzay_ozeti']} (kapsama R_tiny: {uz['tiny']['kapsanmayan'] or 'tam, rc=0'}). Dosyalar "
                      f"`sonuclar/muhur/b2_uzay_c100.json`, `b2_uzay_tiny.json` (sha256 MUHUR.txt)."),
        "§3.1_sha": "Mühür anı doğrulaması: " + "; ".join(
            f"`{ad}` {v['sha256'][:8]}… ({'ön-kayıttakiyle AYNI' if v['ayni'] else 'DEĞİŞTİ → §10 yeniden kalibrasyon satırı'})"
            for ad, v in d["kalibrasyon"].items()) + "; gömülü uygunluk tablosu `test_r_hyp_uret.py` F sınıfıyla denetlendi.",
        "§3.2_H04": h04,
        "§3.2_R": (f"**R = {aday}** = {{{', '.join(ro['bilesenler'])}}} (H11 §3 S0–S3, tahlil {d.get('tahlil', {}).get('yol') or '<tahlil dosyası>'}); "
                   f"a_c: " + ", ".join(f"{k} {v:.5f}" for k, v in ro["a_c"].items()) +
                   f"; bütün sürücüler K, n_c terimi yok; Ş1 etkin koruma m·lr/11.5 ≤ 40. R JSON'ları (`r_hyp_uret.py hepsi --aday {aday} "
                   f"--cikti-dir sonuclar/r_hyp`): " + ", ".join(f"`{Path(v['yol']).name}` {v['sha256'][:8]}…" for v in rj.values()) +
                   ". CIFAR-100 @G: E " + " / ".join(f"{x['epoch']:.4f}" for x in cg) + ", adım " +
                   " / ".join(str(x["adim"]) for x in cg) + (" (½T'de Ş6 min_adim muaf)" if cg[0]["min_adim_muaf"] else "") + "."),
        "§5_sigma": (f"Mühür (H11 R = {aday}): hücre std'leri (pp): {hc}. F eşiği 0.05/{len(sg['hucreler'])}: "
                     f"{', '.join(sg['buyuk']) or 'anlamlı büyük hücre yok'} → s* = {sg['s_star_pp']:.3f} pp ({sg['s_star_kaynak']}) → "
                     f"σ̂_d = {sg['sigma_d_hat_pp']:.3f} pp → n̂ = {sg['n_hat']} → **{sg['karar']}**."),
        "§5_n_uc": (f"n_uç denetimi (H03 0.5×/2× 200–214): err {nu['girdi']['err_yarimT']:.4f} / {nu['girdi']['err_ikiT']:.4f}, "
                    f"sd {100 * nu['girdi']['sd_yarimT']:.3f} / {100 * nu['girdi']['sd_ikiT']:.3f} pp → sd(d_rel) {nu['sd_d_rel']:.5f} "
                    f"→ formül {nu['formul_n']} → **{nu['karar']}**."),
        "§10_24_tur4": ("Tur 4 (H11) koşum dökümü: " + ("; ".join(t4s) if t4s else
                        "bütün hücreler 15/15 rc=0, sure_gecerli=1, süre G ±%5 içinde, ıraksama yok") +
                        f"; ıraksamayla düşen aday: {t4['dusen_aday_iraksama'] or 'yok'}; seçilen aday R = {aday}; tur 4 GPU-sa "
                        f"{t4['gpu_sa']:.2f}. (Tahlilci kesin kararlarının şef hamından farkı ve A @ ½T doldurucu durumu elle eklenir.)"),
        "§13": ("Mühür: `muhur.py muhurle` → `sonuclar/muhur/MUHUR.json` + `MUHUR.txt` (bu dosyanın son hâlinin sha256'sı dosyanın "
                "içine yazılamaz → MUHUR.txt'de), tarih-saat = MUHUR.json:zaman; N_dev, G payları, R JSON sha'ları, σ̂_d/s*/n̂/n, n_uç "
                "yukarıdaki satırlarda. Mühürden sonraki her değişiklik §10'a sapma satırı."),
        "baslik": ("Satır 1 'TASLAK … MÜHÜRLENMEDİ' → 'MÜHÜRLÜ ön kayıt (2026-10-xx; sha256 MUHUR.txt)'; satır 6 ve 13'teki "
                   "işaret adı ('`[MÜHÜR-ÖNCESİ: …]`') köşeli parantezsiz yeniden ifade edilmeli (kontrol işaret sayar)."),
    }


def hazirla(kok, aday, bitis=None, tahlil=None):
    y = Yollar(kok)
    if aday not in R.ADAYLAR:
        raise MuhurHatasi(2, f"aday {aday!r} ∉ {R.ADAYLAR}")
    if y.muhur_json.exists() or y.muhur_txt.exists():
        raise MuhurHatasi(2, f"{y.muhur_json} zaten var: mühürden sonra hazırlık yapılmaz (değişiklik = §10 sapma)")
    if y.kilit.exists():
        raise MuhurHatasi(3, f"{y.kilit} VAR: test kilidi mühürden önce açılmış olamaz → DUR + şef")
    if not y.onkayit.is_file():
        raise MuhurHatasi(2, f"ON-KAYIT yok: {y.onkayit}")
    ok_sha0 = sha256(y.onkayit)
    bitis = bitis or simdi()
    d = {"sema": "muhur_degerleri/1", "zaman": simdi(), "kok": str(y.kok), "aday": aday, "baslangic": BASLANGIC, "bitis": bitis,
         "G": list(GRID), "uyarilar": [], "dosyalar": {}}

    # 1. R JSON'ları (r_hyp_uret hepsi ile aynı kod yolu)
    try:
        tb = R.tablo_yukle(y.kal)
        rc = R.main(["hepsi", "--aday", aday, "--cikti-dir", str(y.rdir), "--kalibrasyon", str(y.kal)])
    except (R.RHatasi, BD.KalibrasyonHatasi) as e:
        raise MuhurHatasi(2, f"r_hyp_uret: {e}")
    if rc != 0:
        raise MuhurHatasi(2, f"r_hyp_uret hepsi rc={rc} (DUR + şef)")
    d["r_json"] = {}
    for kisa, veri in R_KISA:
        p = y.r_json(kisa)
        j = jyukle(p)
        if not j or j.get("aday") != aday or j["girdi"]["veri"] != veri:
            raise MuhurHatasi(2, f"{p}: beklenen aday/veri değil")
        d["r_json"][kisa] = {"yol": y.goreli(p), "sha256": sha256(p), "veri": veri}
    d["r_ozet"] = r_ozet(aday, tb)
    m_yildiz = float(jyukle(y.r_json("cifar100"))["params"]["head_lr_mult"])
    if abs(m_yildiz - 10.0) > 1e-9:
        d["uyarilar"].append(f"m* = {m_yildiz} ≠ 10 (ön kayıt H05 TUT + H05b ÖLDÜR → 10) — şef")

    # 2. N_dev (n_dev_say.say; CLI ile aynı fonksiyon)
    try:
        nd = N.say(y.kok, BASLANGIC, bitis, G=list(GRID))
    except N.SayimHatasi as e:
        raise MuhurHatasi(e.rc, f"n_dev_say: {e}")
    if nd["dislanan_sayi"].get("damgasiz"):
        raise MuhurHatasi(2, f"n_dev_say: {nd['dislanan_sayi']['damgasiz']} damgasız (koşan/ölü) koşum: "
                             f"{nd['dislanan'].get('damgasiz')} → kuyruk bitmeden mühür yok")
    nd["zaman"], nd["betik_sha256"] = simdi(), sha_veya_none(Path(N.__file__))
    nd["dev_sureler_dosya"] = str(y.dev_sureler)
    jyaz(y.ndev, nd)
    jyaz(y.dev_sureler, nd["dev_sureler"])
    d["dosyalar"]["n_dev"] = {"yol": y.goreli(y.ndev), "sha256": sha256(y.ndev)}
    d["dosyalar"]["dev_sureler"] = {"yol": y.goreli(y.dev_sureler), "sha256": sha256(y.dev_sureler)}
    d["n_dev"] = {k: nd[k] for k in ("n_dev", "gpu_sa", "duvar_sn_toplam", "tekrar_sayisi", "sure_gecersiz_sayisi", "ek_dahil_n",
                                     "ek_dahil_gpu_sa", "dislanan_sayi", "uyarilar", "g_atama", "g_dokum")}
    d["uyarilar"] += [f"n_dev_say: {u}" for u in nd["uyarilar"]]

    # 3. Pareto payı (b2_tpe.pareto_pay; tavan, taban 70)
    pp = B2.pareto_pay(nd["n_dev"], nd["dev_sureler"], list(GRID))
    if pp["yetersiz"]:
        raise MuhurHatasi(2, f"pareto-pay yetersiz G: {pp['yetersiz']}")
    d["pareto_pay"] = pp
    plan = b2_plan(pp, nd["g_dokum"], y)
    for k in plan["komutlar"]:
        k["komut"] = k["komut"].replace("{m_yildiz:g}", f"{m_yildiz:g}")
    d["b2_plan"] = plan

    # 4. B2 uzayı + kapsama (b2_tpe uzay alt komutuyla aynı fonksiyonlar)
    uzay = {"m_yildiz": m_yildiz}
    for ad, hg_yol, kaps_yol, hedef in (("c100", None, y.r_json("cifar100"), y.uzay_c100),
                                        ("tiny", y.r_json("tiny"), y.r_json("tiny"), y.uzay_tiny)):
        try:
            hg = B2._json_params(hg_yol) if hg_yol else None
            uz = B2.uzay_kur(m_yildiz, M_MAX_TEST, hg)
            kaps = B2.uzay_kapsama(uz, B2._json_params(kaps_yol))
        except B2.UzayHatasi as e:
            raise MuhurHatasi(2, f"b2 uzay ({ad}): {e}")
        out = {"uzay": [list(t) for t in uz], "uzay_ozeti": B2.uzay_ozeti(uz),
               "uzay_parametreleri": B2.uzay_parametreleri_temiz(m_yildiz, M_MAX_TEST, hg), "varsayilan_mi": uz is B2.UZAY,
               "kapsama_dosyasi": y.goreli(kaps_yol), "kapsanmayan": kaps}
        if kaps:
            raise MuhurHatasi(2, f"B2 uzayı ({ad}) R'nin değerlerini kapsamıyor: {kaps} → DUR + şef (ON-KAYIT §2.3)")
        jyaz(hedef, out)
        uzay[ad] = {"uzay_ozeti": out["uzay_ozeti"], "head_lr_ust": B2.head_lr_ust(m_yildiz, M_MAX_TEST), "kapsanmayan": kaps,
                    "yol": y.goreli(hedef), "sha256": sha256(hedef)}
    uzay["in32_kapsama_c100_uzayi"] = B2.uzay_kapsama(B2.uzay_kur(m_yildiz, M_MAX_TEST), B2._json_params(y.r_json("in32")))
    if uzay["c100"]["uzay_ozeti"] != BEKLENEN_UZAY_OZETI:
        d["uyarilar"].append(f"uzay özeti {uzay['c100']['uzay_ozeti']} ≠ kuru çalıştırma {BEKLENEN_UZAY_OZETI} — şef incelesin")
    d["uzay"] = uzay

    # 5. kalibrasyon / uygunluk sha256
    d["kalibrasyon"] = {}
    for yol in (y.kal, y.uyg):
        s = sha_veya_none(yol)
        if s is None:
            raise MuhurHatasi(2, f"{yol} yok")
        d["kalibrasyon"][yol.name] = {"yol": y.goreli(yol), "sha256": s, "beklenen": BEKLENEN_SHA[yol.name],
                                      "ayni": s == BEKLENEN_SHA[yol.name]}
        if s != BEKLENEN_SHA[yol.name]:
            d["uyarilar"].append(f"{yol.name} sha256 DEĞİŞTİ ({s[:8]}… ≠ {BEKLENEN_SHA[yol.name][:8]}…) → §10 satırı gerekir")

    # 6. σ̂_d kuralı + n_uç
    hucreler, kayit = [], []
    for ad, var, ss, kre in SIGMA_B0:
        h, rcd = hucre_topla(y.runs, var, ss, kre)
        hucreler.append((ad, [h[s]["val_acc"] for s in ss]))
        kayit.append({"hucre": ad, "varyant": var, "seedler": [ss[0], ss[-1]], "run_id": [h[s]["run_id"] for s in ss],
                      "rc_disi_yok_sayilan": rcd})
    for g, G in zip(G_ETIKET, GRID):
        var = f"H11_{aday}_{g}"
        h, rcd = hucre_topla(y.runs, var, S_BIRLESIM, KUYRUK_TUR4)
        hucreler.append((f"{var} @{G:g} (300–314)", [h[s]["val_acc"] for s in S_BIRLESIM]))
        kayit.append({"hucre": var, "varyant": var, "seedler": [300, 314], "run_id": [h[s]["run_id"] for s in S_BIRLESIM],
                      "rc_disi_yok_sayilan": rcd})
    d["sigma"] = {**sigma_kurali(hucreler), "kaynak_kosumlar": kayit}
    if d["sigma"]["kullaniciya_bildir"]:
        d["uyarilar"].append(f"σ̂_d kuralı: {d['sigma']['karar']}")
    h05 = dict(hucreler)[SIGMA_B0[1][0]]
    h2 = dict(hucreler)[SIGMA_B0[2][0]]
    d["n_uc"] = n_uc_denetimi(h05, h2)
    if d["n_uc"]["kullaniciya_bildir"]:
        d["uyarilar"].append(f"n_uç: {d['n_uc']['karar']}")

    # 7. tur 4 dökümü
    d["tur4"] = tur4_dokumu(y.runs, aday)
    if d["tur4"]["secilen_aday_iraksama"]:
        raise MuhurHatasi(2, f"seçilen aday {aday} ıraksamalı koşum içeriyor (H11 S0: aday düşer) → DUR + şef: "
                             f"{d['tur4']['dusen_aday_iraksama']}")

    if tahlil:
        tp = Path(tahlil) if Path(tahlil).is_absolute() else y.kok / tahlil
        d["tahlil"] = {"yol": y.goreli(tp), "sha256": sha_veya_none(tp)}
        if d["tahlil"]["sha256"] is None:
            raise MuhurHatasi(2, f"tahlil dosyası yok: {tp}")
    d["on_kayit"] = {"yol": y.goreli(y.onkayit), "sha256_hazirla_ani": ok_sha0, "isaretler": isaretler(y.onkayit)}
    d["metin_onerileri"] = metin_onerileri(d)
    if sha256(y.onkayit) != ok_sha0:
        raise MuhurHatasi(2, "ON-KAYIT hazirla sırasında değişti (eşzamanlı düzenleme?) → yeniden koş")
    jyaz(y.degerler, d)
    return d


# ───────────── kontrol ─────────────
def isaretler(onkayit):
    out = []
    for i, satir in enumerate(Path(onkayit).read_text(encoding="utf-8").splitlines(), 1):
        if ISARET in satir:
            j = satir.index(ISARET)
            out.append({"satir": i, "adet": satir.count(ISARET), "baglam": satir[max(0, j - 40): j + 90]})
    return out


def kontrol(kok):
    y = Yollar(kok)
    if not y.onkayit.is_file():
        raise MuhurHatasi(2, f"ON-KAYIT yok: {y.onkayit}")
    metin = y.onkayit.read_text(encoding="utf-8")
    isr = isaretler(y.onkayit)
    rapor = {"on_kayit": str(y.onkayit), "sha256": sha256(y.onkayit), "isaret_sayisi": sum(x["adet"] for x in isr),
             "isaretler": isr, "deger_izleri": None, "eksik_izler": [], "uyarilar": []}
    ilk = metin.splitlines()[0] if metin else ""
    if "MÜHÜRLENMEDİ" in ilk or ilk.lstrip("# ").startswith("TASLAK"):
        rapor["uyarilar"].append("satır 1 hâlâ 'TASLAK/MÜHÜRLENMEDİ' — başlığı güncelle (sayıma girmez)")
    d = jyukle(y.degerler)
    if d:
        izler = {f"R_{k}_params sha256 öneki": v["sha256"][:8] for k, v in d["r_json"].items()}
        izler["B2 uzay özeti (c100)"] = d["uzay"]["c100"]["uzay_ozeti"]
        izler["N_dev"] = d["n_dev"]["n_dev"]
        izler["aday"] = d["aday"]
        bulunan = {}
        for ad, v in izler.items():
            if ad == "N_dev":
                ok = re.search(rf"N_dev\D{{0,40}}\b{int(v)}\b", metin) is not None
            elif ad == "aday":
                ok = re.search(rf"R\s*=\s*\**\s*{re.escape(str(v))}\b", metin) is not None
            else:
                ok = str(v) in metin
            bulunan[ad] = {"deger": v, "bulundu": ok}
            if not ok:
                rapor["eksik_izler"].append(f"{ad} = {v}")
        rapor["deger_izleri"] = bulunan
    else:
        rapor["uyarilar"].append("muhur_degerleri.json yok → değer izleri denetlenmedi (önce `hazirla`)")
    rapor["temiz"] = rapor["isaret_sayisi"] == 0 and not rapor["eksik_izler"] and d is not None
    return rapor


# ───────────── muhurle ─────────────
def muhurle(kok, simdi_iso=None, n_karar=None, n_uc_karar=None):
    """n_karar / n_uc_karar: yalnız σ̂_d ya da n_uç kuralı KULLANICIYA BİLDİR dediğinde (kullanıcının seçtiği değer; §5)."""
    y = Yollar(kok)
    for p in (y.muhur_json, y.muhur_txt, y.onkayit_kopya):
        if p.exists():
            raise MuhurHatasi(2, f"{p} zaten var — mühür bir kez verilir, ÜZERİNE YAZILMAZ (değişiklik = §10 sapma)")
    if y.kilit.exists():
        raise MuhurHatasi(3, f"{y.kilit} VAR: test kilidi mühürden önce açılmış → DUR + şef")
    d = jyukle(y.degerler)
    if not d:
        raise MuhurHatasi(2, "muhur_degerleri.json yok → önce `hazirla --aday X`")
    k = kontrol(kok)
    if not k["temiz"]:
        raise MuhurHatasi(1, f"kontrol temiz değil: {k['isaret_sayisi']} işaret {[x['satir'] for x in k['isaretler']]}, "
                             f"eksik değer izleri {k['eksik_izler']}")
    # hazirla'dan beri değişmemesi gerekenler
    for ad, v in list(d["r_json"].items()) + [("uzay_" + a, d["uzay"][a]) for a in ("c100", "tiny")] + \
            [(a, v) for a, v in d["dosyalar"].items()]:
        s = sha_veya_none(y.kok / v["yol"])
        if s != v["sha256"]:
            raise MuhurHatasi(2, f"{v['yol']} hazirla'dan beri değişti ya da yok ({s} ≠ {v['sha256']}) → `hazirla`yı yeniden koş")
    for ad, v in d["kalibrasyon"].items():
        if sha_veya_none(y.kok / v["yol"]) != v["sha256"]:
            raise MuhurHatasi(2, f"{v['yol']} hazirla'dan beri değişti → `hazirla`yı yeniden koş")
    # N_dev mühür anında yeniden (bitiş = mühür anı)
    an = simdi_iso or simdi()
    try:
        nd = N.say(y.kok, BASLANGIC, an, G=list(GRID))
    except N.SayimHatasi as e:
        raise MuhurHatasi(e.rc, f"n_dev_say (mühür anı): {e}")
    eski = jyukle(y.ndev) or {}
    if (nd["n_dev"] != d["n_dev"]["n_dev"] or abs(nd["gpu_sa"] - d["n_dev"]["gpu_sa"]) > 1e-9
            or sorted(nd["dev_sureler"]) != sorted(eski.get("dev_sureler", [])) or nd["dislanan_sayi"].get("damgasiz")):
        raise MuhurHatasi(2, f"N_dev mühür anında farklı (hazirla {d['n_dev']['n_dev']} / {d['n_dev']['gpu_sa']:.4f} → şimdi "
                             f"{nd['n_dev']} / {nd['gpu_sa']:.4f}; damgasız {nd['dislanan_sayi'].get('damgasiz', 0)}) → `hazirla`yı yeniden koş")
    # dosya listesi
    ana = [("on_kayit", y.onkayit)] + [(f"R_{k}", y.kok / v["yol"]) for k, v in d["r_json"].items()] + \
          [("butce_kalibrasyon", y.kal), ("hucre_uygunluk", y.uyg), ("b2_uzay_c100", y.uzay_c100), ("b2_uzay_tiny", y.uzay_tiny),
           ("n_dev", y.ndev), ("dev_sureler", y.dev_sureler), ("muhur_degerleri", y.degerler)]
    if d.get("tahlil"):
        ana.append(("tahlil", y.kok / d["tahlil"]["yol"]))
    dosyalar = []
    for ad, p in ana:
        s = sha_veya_none(p)
        if s is None:
            raise MuhurHatasi(2, f"mühür dosyası yok: {p}")
        dosyalar.append({"ad": ad, "yol": y.goreli(p), "sha256": s, "bayt": Path(p).stat().st_size})
    kod = []
    for rel in KOD_DOSYALARI:
        p = y.kok / rel
        kod.append({"yol": rel, "sha256": sha_veya_none(p)})
    # n / n_uç (ON-KAYIT §5): kural bildirim istediyse kullanıcının kararı ZORUNLU; istemediyse verilen değer kuralınkine eşit olmalı
    n, n_uc = d["sigma"]["n"], d["n_uc"]["n_uc"]
    if n is None:
        if n_karar is None:
            raise MuhurHatasi(2, f"σ̂_d kuralı: {d['sigma']['karar']} → kullanıcı kararıyla `muhurle --n <n>` (n ≥ 40)")
        n = int(n_karar)
    elif n_karar is not None and int(n_karar) != n:
        raise MuhurHatasi(2, f"--n {n_karar} ≠ kuralın n'i {n} (n aşağı/yukarı keyfi değiştirilmez, §5)")
    if n_uc is None:
        if n_uc_karar is None:
            raise MuhurHatasi(2, f"n_uç kuralı: {d['n_uc']['karar']} → kullanıcı kararıyla `muhurle --n-uc <n>` (≥ 69)")
        n_uc = int(n_uc_karar)
    elif n_uc_karar is not None and int(n_uc_karar) != n_uc:
        raise MuhurHatasi(2, f"--n-uc {n_uc_karar} ≠ kuralın n_uç'u {n_uc}")
    if n < N_PLAN or n_uc < N_UC_PLAN or n_uc < n:
        raise MuhurHatasi(2, f"n={n}, n_uç={n_uc}: n ≥ {N_PLAN}, n_uç ≥ {N_UC_PLAN} ve n_uç ≥ n olmalı (aşağı çekilmez, §5)")
    ok_sha = sha256(y.onkayit)
    kal_sha = {x["ad"]: x["sha256"] for x in dosyalar}
    m = {"sema": "muhur/1", "durum": "MUHURLENDI",
         # k5_kuyruk_uret.muhur_oku alanları (zorunlu: durum, aday, kalibrasyon_sha256, hucre_uygunluk_sha256)
         "kalibrasyon_sha256": kal_sha["butce_kalibrasyon"], "hucre_uygunluk_sha256": kal_sha["hucre_uygunluk"],
         "n": n, "n_uc": n_uc, "T_94": GRID[1], "T_95": T95, "T_96": T96,
         "b2_aktarim_G": list(d["pareto_pay"].get("aktarim") or []),
         "r_json": {k: {"yol": v["yol"], "sha256": v["sha256"]} for k, v in d["r_json"].items()},
         "k5_n_deger": "test (ŞEF KARARI 2026-10-25b, ON-KAYIT §10-25)",
         "b2_plan": [{k: x.get(k) for k in ("G", "calisma", "n_b2", "deneme", "gpu_sa_hedef", "komut")} for x in d["b2_plan"]["komutlar"]], "zaman": an, "makine": platform.node(), "aday": d["aday"], "on_kayit_sha256": ok_sha,
         "dosyalar": dosyalar, "kod": kod,
         "ozet": {"N_dev": nd["n_dev"], "gelistirme_gpu_sa": nd["gpu_sa"], "G": list(GRID), "pareto_pay": d["pareto_pay"]["pay"],
                  "deneme": d["pareto_pay"]["deneme"], "uzay_ozeti_c100": d["uzay"]["c100"]["uzay_ozeti"],
                  "uzay_ozeti_tiny": d["uzay"]["tiny"]["uzay_ozeti"], "sigma_d_hat_pp": d["sigma"]["sigma_d_hat_pp"],
                  "s_star_pp": d["sigma"]["s_star_pp"], "n_hat": d["sigma"]["n_hat"], "n": n,
                  "n_uc": n_uc, "n_uc_formul": d["n_uc"]["formul_n"], "kalibrasyon_ayni": all(v["ayni"] for v in d["kalibrasyon"].values())},
         "bildirim_gerekli": [u for u in d["uyarilar"] if "BİLDİR" in u],
         "not": "Mühürden sonraki her ON-KAYIT değişikliği §10'a sapma satırıdır; ON-KAYIT-MUHURLU.md mühürlü kopya (diff tabanı)."}
    satirlar = [f"# MÜHÜR — 2.6 ön kayıt; zaman {an}; aday R = {d['aday']}; N_dev {nd['n_dev']}; n {n}; "
                f"n_uç {n_uc}; uzay {d['uzay']['c100']['uzay_ozeti']}",
                "# biçim: sha256sum (kök = $WS). Doğrulama: cd $WS && sha256sum -c sonuclar/muhur/MUHUR.txt"]
    satirlar += [f"{x['sha256']}  {x['yol']}" for x in dosyalar]
    satirlar += [f"{x['sha256']}  {x['yol']}" for x in kod if x["sha256"]]
    y.mdir.mkdir(parents=True, exist_ok=True)
    with open(y.onkayit_kopya, "xb") as f:
        f.write(y.onkayit.read_bytes())
    if sha256(y.onkayit_kopya) != ok_sha:
        raise MuhurHatasi(2, "ON-KAYIT kopyası tutarsız")
    jyaz_yeni(y.muhur_json, m)
    with open(y.muhur_txt, "x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(satirlar) + "\n")
    return m


# ───────────── B2 dondurma kaydı ─────────────
def b2_dondur(kok, kume, kalibrasyon_yenilendi_kabul=False):
    y = Yollar(kok)
    mj = jyukle(y.muhur_json)
    d = jyukle(y.degerler)
    if not mj or not d:
        raise MuhurHatasi(2, "MUHUR.json / muhur_degerleri.json yok: B2 dondurma kaydı mühürden SONRA")
    hedef = y.mdir / f"B2_DONMUS_{kume}.json"
    if hedef.exists():
        raise MuhurHatasi(2, f"{hedef} zaten var (üzerine yazılmaz)")
    kal_sha = next(x["sha256"] for x in mj["dosyalar"] if x["ad"] == "butce_kalibrasyon")
    if kume == "c100":
        bek = [(k["calisma"], k["G"], k["n_b2"]) for k in d["b2_plan"]["komutlar"] if k.get("calisma")]
        veri, oz = "cifar100", mj["ozet"]["uzay_ozeti_c100"]
    else:
        bek = [("tiny_T94", None, None)]
        veri, oz = "tinyimagenet32", mj["ozet"]["uzay_ozeti_tiny"]
    kayit, hatalar = [], []
    t94_oz = None
    for cal, G, pay in bek:
        p = y.b2dir / cal / "dondurulmus.json"
        j = jyukle(p)
        if not j:
            hatalar.append(f"{p} yok (arama bitmedi?)")
            continue
        a = j.get("ayarlar") or {}
        b = j.get("butce") or {}
        h = []
        if str(j.get("kip")) != "gercek":
            h.append(f"kip {j.get('kip')}")
        if j.get("veri") != veri:
            h.append(f"veri {j.get('veri')} ≠ {veri}")
        if G is not None and abs(float(j.get("T", -1)) - G) > 1e-9:
            h.append(f"T {j.get('T')} ≠ {G}")
        if a.get("uzay_ozeti") != oz:
            h.append(f"uzay_ozeti {a.get('uzay_ozeti')} ≠ mühür {oz}")
        if a.get("kalibrasyon_sha256") != kal_sha:
            gec = [x for x in (j.get("ayar_gecmisi") or []) if x.get("olay") == "kalibrasyon_yenilendi"]
            if not (kalibrasyon_yenilendi_kabul and gec):
                h.append(f"kalibrasyon sha {str(a.get('kalibrasyon_sha256'))[:8]}… ≠ mühür {kal_sha[:8]}… "
                         f"(yenileme kaydı {len(gec)}; §10 satırı + --kalibrasyon-yenilendi-kabul)")
        if pay is not None and int(a.get("n_b2", -1)) != int(pay):
            h.append(f"n_b2 {a.get('n_b2')} ≠ mühür payı {pay}")
        if int(b.get("deneme_tamam", -1)) < int(b.get("deneme_hedef", 10 ** 9)):
            h.append(f"deneme {b.get('deneme_tamam')} < hedef {b.get('deneme_hedef')}")
        if b.get("degerlendirme_dogrulama") != B2.N_DOGRULAMA:
            h.append(f"doğrulama {b.get('degerlendirme_dogrulama')} ≠ {B2.N_DOGRULAMA}")
        if cal == "c100_T94":
            t94_oz = j.get("konfig_ozet")
        if kume == "c100" and cal != "c100_T94":
            eb = a.get("ek_baslangic_bilgi") or {}
            if a.get("ek_baslangic") is None:
                h.append("ikinci başlangıç (T_94 donmuşu) YOK — ON-KAYIT §2.3 KARAR (c)")
            elif t94_oz and eb.get("kaynak_konfig_ozet") != t94_oz:
                h.append(f"ikinci başlangıç kaynağı {eb.get('kaynak_konfig_ozet')} ≠ T_94 donmuşu {t94_oz}")
        if kume == "tiny" and not j.get("dogruluk_maskeli"):
            h.append("B2-hedef dondurulmus.json maskeli değil (ON-KAYIT §1)")
        gpu = (float(b.get("duvar_sn_arama_toplam") or 0.0) + B2.N_DOGRULAMA * float(b.get("duvar_sn_degerlendirme_ort") or 0.0)) / 3600.0
        kayit.append({"calisma": cal, "yol": y.goreli(p), "sha256": sha256(p), "db_sha256": sha_veya_none(y.b2dir / f"{cal}.db"),
                      "konfig_ozet": j.get("konfig_ozet"), "T": j.get("T"), "n_b2": a.get("n_b2"),
                      "n_b2_gerceklesen": b.get("n_b2_gerceklesen"), "gpu_sa_yaklasik": gpu, "azaltilmis": b.get("azaltilmis"),
                      "hatalar": h})
        hatalar += [f"{cal}: {x}" for x in h]
    if hatalar:
        raise MuhurHatasi(2, "B2 dondurma tutarsız → DUR + şef: " + " | ".join(hatalar))
    out = {"sema": "b2_donmus/1", "zaman": simdi(), "kume": kume, "muhur_zaman": mj["zaman"], "calismalar": kayit,
           "toplam_gpu_sa_yaklasik": sum(x["gpu_sa_yaklasik"] for x in kayit)}
    jyaz_yeni(hedef, out)
    return out


# ───────────── T_94^hedef ─────────────
SURE_ANAHTARLARI = ("egitim_sure_sn", "sure_gecerli")


def t94_hedef(kok, veri, kuyruk_re, varyant="B0_ab94"):
    """ON-KAYIT §4: T_94^hedef = hedefte B0'ın seed 2000–2004 koşumlarının MEDYAN egitim_sure_sn'si (sure_gecerli=1).
    Yalnız süre anahtarları okunur (doğruluk anahtarlarına dokunulmaz); B0 = hyp override YOK, --norm kaynak, --betik airbench94."""
    y = Yollar(kok)
    hedef = y.mdir / f"T94_hedef_{veri}.json"
    if hedef.exists():
        raise MuhurHatasi(2, f"{hedef} zaten var (üzerine yazılmaz)")
    kre = re.compile(kuyruk_re)
    sec = {s: None for s in HEDEF_SEED}
    red = []
    for d in run_dizinleri(y.runs):
        c = jyukle(d / "config.json")
        if not c or str(c.get("varyant")) != varyant or not kre.search(str(c.get("kuyruk") or "")):
            continue
        try:
            s = int(c.get("seed"))
        except (TypeError, ValueError):
            continue
        if s not in sec:
            continue
        komut = [str(x) for x in (c.get("komut") or [])]
        if "--hyp-json" in komut or "--veri" not in komut or komut[komut.index("--veri") + 1] != veri \
                or "--norm" not in komut or komut[komut.index("--norm") + 1] != "kaynak" or "airbench94" not in komut:
            red.append({"run_id": d.name, "neden": "B0 reçetesi değil (hyp-json / veri / norm / betik)"})
            continue
        dn, m = jyukle(d / ".done"), jyukle(d / "metrics.json")
        if not dn or dn.get("rc") != 0 or not isinstance(m, dict):
            red.append({"run_id": d.name, "neden": f"rc {None if not dn else dn.get('rc')}"})
            continue
        es, sg = m.get("egitim_sure_sn"), m.get("sure_gecerli")
        if sg != 1 or es is None:
            red.append({"run_id": d.name, "neden": f"sure_gecerli {sg} (süre için aynı seed bir kez yeniden)"})
            continue
        if sec[s] is None or d.name > sec[s]["run_id"]:
            sec[s] = {"run_id": d.name, "egitim_sure_sn": float(es)}
    eksik = [s for s, v in sec.items() if v is None]
    if eksik:
        raise MuhurHatasi(2, f"T_94^{veri}: geçerli süreli koşum yok seed {eksik}; reddedilen {red}")
    sureler = [sec[s]["egitim_sure_sn"] for s in HEDEF_SEED]
    out = {"sema": "t94_hedef/1", "zaman": simdi(), "veri": veri, "varyant": varyant, "kuyruk_re": kuyruk_re,
           "seedler": list(HEDEF_SEED), "kosumlar": [sec[s] for s in HEDEF_SEED], "T94_hedef_sn": statistics.median(sureler),
           "reddedilen": red, "tanim": "ON-KAYIT §4: B0'ın hedefteki ilk 5 seed'inin medyan egitim_sure_sn'si (sure_gecerli=1)"}
    jyaz_yeni(hedef, out)
    return out


# ───────────── kilit ön koşulları ─────────────
def aktif_kuyruklar(runs):
    kd = Path(runs) / "kuyruklar"
    aktif = []
    if not kd.is_dir():
        return aktif
    for b in kd.glob("*.baslat.json"):
        ad = b.name[: -len(".baslat.json")]
        dn = kd / f"{ad}.KUYRUK.done"
        if not dn.exists() or dn.stat().st_mtime < b.stat().st_mtime:
            aktif.append(ad)
    return sorted(aktif)


def kilit_kontrol(kok, secenek, sapma_beyanli=False):
    y = Yollar(kok)
    m = jyukle(y.muhur_json)
    sonuc = []

    def ek(ad, ok, ayrinti=""):
        sonuc.append({"kosul": ad, "ok": bool(ok), "ayrinti": ayrinti})

    ek("mühür var (MUHUR.json)", m is not None, str(y.muhur_json))
    if m:
        ok_sha = sha_veya_none(y.onkayit)
        ayni = ok_sha == m["on_kayit_sha256"]
        ayr = "aynı" if ayni else f"değişti ({str(ok_sha)[:8]}… ≠ {m['on_kayit_sha256'][:8]}…): §10 sapma satırları — " \
                                   f"diff tabanı {y.goreli(y.onkayit_kopya)}"
        ek("ON-KAYIT mühürlü hâliyle aynı (ya da --sapma-beyanli)", ayni or sapma_beyanli, ayr)
        for x in m["dosyalar"]:
            if x["ad"] == "on_kayit":
                continue
            s = sha_veya_none(y.kok / x["yol"])
            ek(f"mühürlü dosya değişmedi: {x['yol']}", s == x["sha256"], "" if s == x["sha256"] else f"{s} ≠ {x['sha256']}")
    kumeler = ["c100"] + (["tiny"] if secenek == "a" else [])
    for k in kumeler:
        p = y.mdir / f"B2_DONMUS_{k}.json"
        j = jyukle(p)
        ek(f"B2 donmuş kaydı ({k})", j is not None, str(p))
        for c in (j or {}).get("calismalar", []):
            s = sha_veya_none(y.kok / c["yol"])
            ek(f"donmuş dosya değişmedi: {c['yol']}", s == c["sha256"])
    if secenek == "a":
        for v in ("tinyimagenet32", "imagenet32_100"):
            p = y.mdir / f"T94_hedef_{v}.json"
            ek(f"T_94^hedef ölçüldü ({v})", p.exists(), str(p))
    ek("test kilidi henüz kapalı", not y.kilit.exists(), str(y.kilit))
    test_ihlal, damgasiz = [], []
    mt = datetime.fromisoformat(m["zaman"]) if m else None
    for d in run_dizinleri(y.runs):
        mm = jyukle(d / "metrics.json")
        if isinstance(mm, dict) and any(str(k).startswith("test_") for k in mm):
            veri, bolum = _meta_veri_bolum(jyukle(d / "meta.json"))
            if not (veri == "cifar10" and bolum == "test"):
                test_ihlal.append(d.name)
        if not (d / ".done").exists():
            mz = re.match(r"^(\d{8}-\d{6})_", d.name)
            if mt is None or (mz and datetime.strptime(mz.group(1), "%Y%m%d-%H%M%S") >= mt):
                damgasiz.append(d.name)
    ek("hiçbir metrics.json'da test_* yok (CIFAR-10 replikasyonu hariç)", not test_ihlal, ", ".join(test_ihlal[:10]))
    ek("mühürden sonra damgasız (koşan/ölü) koşum yok", not damgasiz, ", ".join(damgasiz[:10]))
    ak = aktif_kuyruklar(y.runs)
    ek("koşan kuyruk/sürücü yok (runs/kuyruklar)", not ak, ", ".join(ak))
    tamam = all(x["ok"] for x in sonuc)
    acma = None
    if tamam and m:
        acma = (f"printf '%s\\n' '{{\"acan\":\"sef\",\"zaman\":\"'\"$(date -Iseconds)\"'\",\"muhur_on_kayit_sha256\":"
                f"\"{m['on_kayit_sha256']}\",\"secenek\":\"{secenek}\"}}' > \"$WS/sonuclar/TEST_KILIDI_ACIK\"")
    return {"secenek": secenek, "kosullar": sonuc, "tamam": tamam, "kilit_acma_komutu": acma}


# ───────────── CLI ─────────────
def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=str(WS))
    sp = p.add_subparsers(dest="komut", required=True)
    h = sp.add_parser("hazirla")
    h.add_argument("--aday", required=True, choices=list(R.ADAYLAR))
    h.add_argument("--bitis", default=None, help="N_dev bitişi (ISO; varsayılan şimdi = planlanan mühür anı)")
    h.add_argument("--tahlil", default=None, help="H11 seçim gerekçesi dosyası (sha256 mühüre girer)")
    sp.add_parser("kontrol")
    mu = sp.add_parser("muhurle")
    mu.add_argument("--n", type=int, default=None, help="YALNIZ σ̂_d kuralı bildirim istediyse: kullanıcının seçtiği n")
    mu.add_argument("--n-uc", type=int, default=None, help="YALNIZ n_uç kuralı bildirim istediyse: kullanıcının seçtiği n_uç")
    b = sp.add_parser("b2-dondur")
    b.add_argument("--kume", required=True, choices=["c100", "tiny"])
    b.add_argument("--kalibrasyon-yenilendi-kabul", action="store_true")
    t = sp.add_parser("t94-hedef")
    t.add_argument("--veri", required=True, choices=["tinyimagenet32", "imagenet32_100"])
    t.add_argument("--kuyruk", required=True, help="kuyruk adı regex'i (ör. ^k5-t94-hedef$)")
    t.add_argument("--varyant", default="B0_ab94")
    k = sp.add_parser("kilit-kontrol")
    k.add_argument("--secenek", required=True, choices=["a", "b"],
                   help="a: T_94^hedef + B2-hedef Tiny kilitten ÖNCE (öneri); b: ON-KAYIT §4 harfi (hedef B0 final seed'leri kilitten sonra)")
    k.add_argument("--sapma-beyanli", action="store_true", help="ON-KAYIT mühürden sonra §10 sapma satırlarıyla değişti (şef onayı)")
    a = p.parse_args(argv)
    try:
        if a.komut == "hazirla":
            d = hazirla(a.kok, a.aday, a.bitis, a.tahlil)
            print(json.dumps({"aday": d["aday"], "N_dev": d["n_dev"]["n_dev"], "gpu_sa": round(d["n_dev"]["gpu_sa"], 3),
                              "pay": d["pareto_pay"]["pay"], "deneme": d["pareto_pay"]["deneme"],
                              "uzay_ozeti": d["uzay"]["c100"]["uzay_ozeti"], "sigma_d_hat_pp": round(d["sigma"]["sigma_d_hat_pp"], 4),
                              "n_hat": d["sigma"]["n_hat"], "n": d["sigma"]["n"], "n_uc": d["n_uc"]["n_uc"],
                              "b2_tahmin_gpu_sa": round(d["b2_plan"]["toplam_tahmin_gpu_sa"], 2),
                              "uyarilar": d["uyarilar"], "degerler": str(Yollar(a.kok).degerler)}, ensure_ascii=False, indent=2))
            for kk in d["b2_plan"]["komutlar"]:
                print(kk["komut"])
            return 0
        if a.komut == "kontrol":
            r = kontrol(a.kok)
            for x in r["isaretler"]:
                print(f"  satır {x['satir']}: …{x['baglam']}…")
            for e in r["eksik_izler"]:
                print(f"  EKSİK DEĞER İZİ: {e}")
            for u in r["uyarilar"]:
                print(f"  UYARI: {u}")
            print(f"[muhur] kontrol: {r['isaret_sayisi']} işaret, {len(r['eksik_izler'])} eksik iz → "
                  f"{'TEMİZ' if r['temiz'] else 'EKSİK'}")
            if r["isaret_sayisi"] or r["eksik_izler"]:
                return 1
            return 0 if r["temiz"] else 2
        if a.komut == "muhurle":
            m = muhurle(a.kok, n_karar=a.n, n_uc_karar=a.n_uc)
            print(json.dumps({"zaman": m["zaman"], "on_kayit_sha256": m["on_kayit_sha256"], "ozet": m["ozet"],
                              "bildirim_gerekli": m["bildirim_gerekli"]}, ensure_ascii=False, indent=2))
            print(f"[muhur] MÜHÜRLENDİ {m['zaman']} — orkestrasyon_durumu.md + gunluk/deney-gunlugu.md satırı: "
                  f"\"MÜHÜR {m['zaman']}: R = {m['aday']}, ON-KAYIT sha256 {m['on_kayit_sha256']}, N_dev {m['ozet']['N_dev']}, "
                  f"pay {m['ozet']['pareto_pay']}, n {m['ozet']['n']}, n_uç {m['ozet']['n_uc']} (sonuclar/muhur/MUHUR.txt)\"")
            return 0
        if a.komut == "b2-dondur":
            o = b2_dondur(a.kok, a.kume, a.kalibrasyon_yenilendi_kabul)
            print(json.dumps(o, ensure_ascii=False, indent=2))
            return 0
        if a.komut == "t94-hedef":
            o = t94_hedef(a.kok, a.veri, a.kuyruk, a.varyant)
            print(json.dumps({k: o[k] for k in ("veri", "T94_hedef_sn", "kosumlar")}, ensure_ascii=False, indent=2))
            return 0
        r = kilit_kontrol(a.kok, a.secenek, a.sapma_beyanli)
        for x in r["kosullar"]:
            print(f"  [{'OK ' if x['ok'] else 'YOK'}] {x['kosul']}" + (f" — {x['ayrinti']}" if x["ayrinti"] and not x["ok"] else ""))
        print(f"[muhur] kilit ön koşulları: {'TAMAM' if r['tamam'] else 'EKSİK'}")
        if r["kilit_acma_komutu"]:
            print("  şef (tek oturum, K5 başlangıcı): " + r["kilit_acma_komutu"])
        return 0 if r["tamam"] else 1
    except MuhurHatasi as e:
        print(f"[muhur] DUR rc={e.rc}: {e.neden}", file=sys.stderr)
        return e.rc


if __name__ == "__main__":
    sys.exit(main())

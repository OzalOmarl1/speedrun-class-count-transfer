# -*- coding: utf-8 -*-
"""
b2_tpe.py — B2 (eşit HPO bütçesiyle ayarlanmış airbench) arama sürücüsü. ON-KAYIT-TASLAK §2.3 ile birebir:

  • Optuna TPE: TPESampler(multivariate=True, seed=<sabit>, n_startup_trials=20); budama YOK.
  • Deneme 0 = B0 reçetesi (enqueue_trial) — başlangıç bilgisi eşitliği.
  • Her deneme = konfigürasyon × 2 seed (ARAMA_SEEDLERI, blok 3000+); değer = 2 seed'in ortalama val_acc'ı (CIFAR-100 val).
  • Arama uzayı = UZAY (taslak tablosu, 15 boyut); opt.train_epochs SERBEST DEĞİL → butce_doldurucu.epoch_doldur (Φ_T ortak).
  • Uzay parametreleri (ON-KAYIT §2.3, ŞEF KARARI 2026-10-19b; varsayılan = eski UZAY birebir): uzay_kur() →
      head_lr_mult üst sınırı u = max(10, 2·m*, m_max_test) (--head-lr-m-yildiz, --head-lr-m-max-test; ikisi yoksa 10);
      hedef genişletmesi (--hedef-genislet R_params.json; mühürde R'nin o veride üreteceği değerler): log düğmede
      [min(alt, θ/2), max(üst, 2θ)], label_smoothing'de üst = max(0.75, min(0.95, θ+0.05)); kategorik değer seçeneklerde olmalı,
      diğer düz düğmeler aralıkta olmalı (aksi rc=2 — kural tanımsız, şef). Parametreler ayarlar'a yazılır (sürdürmede değişirse rc=2).
  • K3 kapanış (şef kararı 2026-10-19; rakip/K3-KAL-TESHIS.md): her değerlendirme `rakip_kos.py --isinma-birak`; kalibrasyon
    tablosunda bellek-uygunluk varsa önerilen (genişlik, batch) etkin_params() ile ön-kayıtlı geri çekilmeden geçer
    (user_attrs: params_etkin, geri_cekilme; doğrulama/dondurma ETKİN parametrelerle).
  • B2-hedef (veri ∈ HEDEF_VERI) ZORUNLU "yalnız konsol maskesi" (şef kararı 2026-10-19; ON-KAYIT §1): hedef val doğruluğu yalnız
    optuna DB + koşum metrics.json'da; rakip_kos --konsol-maske; denemeler.csv 'deger', dogrulama.csv doğruluk sütunları '***';
    dondurulmus.json'da yedi_ort/yedi_seed/doğrulama doğrulukları YOK ("dogruluk_maskeli": true); `durum` en iyi değeri '***'.
  • Süre bütçesi: denemenin ölçülen MEDYAN egitim_sure_sn'si T'nin ±%5'inde değilse deneme GEÇERSİZ → sürücü rc=4 ile durur
    (yeniden kalibrasyon; şef tabloyu günceller, `--kalibrasyon-yenilendi` ile sürdürür; aynı deneme aynı parametrelerle yeniden koşar).
  • Arama bitince en iyi 10 (farklı) konfigürasyon × 5 TAZE seed (DOGRULAMA_SEEDLERI) → 7-seed ortalaması en yüksek konfigürasyon DONAR.
  • Deneme sayısı = ⌈(N_B2 − 50)/2⌉ (N_B2 dışarıdan; tek sayıda yukarı yuvarlanır = cömertlik kuralı yönünde).
    Cömertlik (GPU-saati): --gpu-sa-hedef H verilirse deneme sayısına ulaşıldıktan sonra (arama duvar süresi + 50 × ortalama
    değerlendirme) ≥ H saat olana dek deneme eklenir. B2-hedef (Tiny) için --gpu-sa-tavan H (azaltılmış bütçe, "azaltilmis" etiketi).
  • Pareto: pareto_pay() N_B2'yi G noktalarına, geliştirme koşumlarımızın G dağılımıyla AYNI oranda böler (her koşum ölçülen süresine
    log-ölçekte en yakın G noktasına; her G noktası AYRI bir çalışma = ayrı --calisma, --T, --n-b2). KARAR (şef 2026-10-14):
    0 < pay < 70 → pay = 70 (taban); pay 0 → arama yok, T_94 donmuş konfig doldurucuyla taşınır; ½T/2T aramaları T_94 bittikten
    sonra, donmuş T_94 konfig B0'dan sonra 2. başlangıç denemesi (--ek-baslangic).

DEPOLAMA ve DURDUR-DEVAM: Optuna RDB'si sonuclar/b2/<calisma>.db (sqlite). Her değerlendirme bir koşum dizinidir (gerçek kipte
WS/runs/<zaman>_<varyant>_s<seed>, kosum.py damgalı); sürücü değerlendirmeyi önce DİZİNDEN arar (config.json kuyruk+varyant+seed,
.done rc=0, metrics.json val_acc) — bulursa yeniden koşmaz. Süreç ölürse: RUNNING kalan deneme FAIL("kesinti") işaretlenir ve aynı
mantıksal indeks k için örnekleyici AYNI tohumla yeniden kurulur → aynı parametreler önerilir, tamamlanmış seed dizini yeniden kullanılır,
yarım kalan seed yeniden koşulur. TPE tohumu deneme başına türetilir: SeedSequence([tohum, k]) (k = karara bağlanmış deneme sayısı);
böylece kesintisiz ve kesintili koşum AYNI öneri dizisini üretir (test_b2_istat.py).

ÇALIŞTIRMA DİSİPLİNİ (kosum-izleme.md K1): uzun koşumu ŞEF başlatır; bu sürücü şefin bg Bash kanalıyla başlatılan TEK süreçtir:
  KANAL 1 (Bash run_in_background):  "$PY" WS/scripts/b2_tpe.py ara --kip gercek --calisma c100_T94 --n-b2 <N_dev> --T <T_94> \
                                         --kalibrasyon sonuclar/kalibrasyon/butce_kalibrasyon.json [--gpu-sa-hedef <dev GPU-sa>]
  KANAL 2 (Monitor):                 "$PY" SK/kuyruk.py --kok WS izle b2-c100_T94
Sürücü bir kuyruk gibi davranır: runs/kuyruklar/b2-<calisma>.baslat.json (pid) ve bitişte .KUYRUK.done yazar, her değerlendirmeyi
kosum.py --kuyruk b2-<calisma> --gpu-zorunlu ile sarar → `kuyruk.py izle` BAŞLADI/BİTTİ/ASILI/ÖLDÜ olaylarını değiştirilmeden basar.
nohup/&/setsid YOK. Test kipi (--kip sahte) GPU'ya hiç dokunmaz: sahte amaç fonksiyonu aynı dizin/metrics.json yolunu kullanır.

Komutlar:
  b2_tpe.py ara    --kip {gercek,sahte} --calisma AD --n-b2 N --T SN --kalibrasyon TABLO [--veri cifar100] [--tohum 20261013] ...
                   [--ek-baslangic sonuclar/b2/c100_T94/dondurulmus.json]   (½T_94/2T_94: B0'dan sonra 2. başlangıç; KARAR c)
  b2_tpe.py durum  --calisma AD
  b2_tpe.py butce  --n-b2 N
  b2_tpe.py pareto-pay --n-b2 N --dev-sureler sureler.json --G 30 60 120 [--yuvarlama tavan|hamilton] [--taban 70]
                   (taban: 0<pay<70 → 70; dev_sayim=0 → `aktarim` (arama yok); --taban 0 = eski davranış; KARAR a/b)
  (N_dev ve dev_sureler.json: scripts/n_dev_say.py — ON-KAYIT §2.3 "N_dev sayım kuralı")
Çıkış kodları: 0 bitti · 2 ayar/ön-uçuş hatası · 3 kilit (başka sürücü) · 4 bütçe dışı (±%5) / kalibrasyon eksik → yeniden kalibrasyon ·
5 çok fazla başarısız değerlendirme · 6 altyapı (GPU yok/kosum.py hatası).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import optuna
from optuna.trial import TrialState

sys.path.insert(0, str(Path(__file__).resolve().parent))
import butce_doldurucu as BD  # noqa: E402

WS = Path(__file__).resolve().parents[1]
SK = WS.parents[1] / ".claude" / "skills" / "konudan-makale" / "scripts"
SONUC_KOK = WS / "sonuclar" / "b2"
ARAMA_SEEDLERI = (3000, 3001)                       # her deneme: konfig × 2 seed (ortak seed = eşleştirilmiş sıralama)
DOGRULAMA_SEEDLERI = (3100, 3101, 3102, 3103, 3104)  # 5 taze seed (aramada hiç kullanılmadı)
N_DOGRULAMA_KONFIG = 10
N_DOGRULAMA = N_DOGRULAMA_KONFIG * len(DOGRULAMA_SEEDLERI)   # 50 değerlendirme, N_B2'ye sayılır
N_STARTUP = 20
TPE_TOHUM = 20261013
MIN_N_B2 = N_DOGRULAMA + 2 * N_DOGRULAMA_KONFIG  # 70: en az 10 deneme
VARSAYILAN_VARYANT = "varyantlar/B2_birlesik/airbench94_b2.py"  # H05 head-lr + H06 cutout BİRLEŞİK port (_varyant_uret.py ile üretildi 2026-10-13; test_b2_varyant 8/8)
HEDEF_VERI = ("tinyimagenet32", "imagenet32_100")   # ON-KAYIT §1: hedef val doğruluğu yalnız sürücünün DB'sine/metrics'e (maske)
MASKE = "***"
DOGRULAMA_DOGRULUK_ALANLARI = ("arama_ort", "dogrulama_ort", "yedi_ort", "yedi_std", "dogrulama_seed", "arama_seed")
KURAL = {"nan_kes": False, "sabit_sn": 600}  # ıraksayan konfig de puanlanır (TPE'ye bilgi); yalnız asılma kesilir

# Arama uzayı — ON-KAYIT-TASLAK §2.3 tablosu (merkez = reçete değeri). (ad, tür, alt/seçenekler, üst)
UZAY = (
    ("lr", "log", 11.5 / 4, 11.5 * 4),
    ("momentum", "duz", 0.6, 0.95),
    ("weight_decay", "log", 0.0153 / 4, 0.0153 * 4),
    ("bias_scaler", "log", 16.0, 256.0),
    ("label_smoothing", "duz", 0.0, 0.75),
    ("whiten_bias_epochs", "kat", (0, 1, 2, 3, 4, 5), None),
    ("batch_size", "kat", (512, 1024, 2048), None),
    ("translate", "kat", (0, 1, 2, 3, 4), None),
    ("cutout", "kat", (0, 4, 8, 12), None),
    ("genislik_carpani", "kat", (0.75, 1.0, 1.5, 2.0), None),
    ("scaling_factor", "log", 1 / 36, 4 / 9),
    ("batchnorm_momentum", "duz", 0.3, 0.9),
    ("tta_level", "kat", (0, 1, 2), None),
    ("head_lr_mult", "log", 0.25, 10.0),
    ("norm", "kat", ("kaynak", "egitim"), None),
)
B0 = {"lr": 11.5, "momentum": 0.85, "weight_decay": 0.0153, "bias_scaler": 64.0, "label_smoothing": 0.2,
      "whiten_bias_epochs": 3, "batch_size": 1024, "translate": 2, "cutout": 0, "genislik_carpani": 1.0,
      "scaling_factor": 1 / 9, "batchnorm_momentum": 0.6, "tta_level": 2, "head_lr_mult": 1.0, "norm": "kaynak"}
HEAD_LR_UST_TABAN = 10.0      # eski üst sınır (ön kayıt tablosu); formülün tabanı
LS_UST_TABAN, LS_UST_TAVAN, LS_PAY = 0.75, 0.95, 0.05


class UzayHatasi(ValueError):
    pass


def head_lr_ust(m_yildiz=None, m_max_test=None):
    """ON-KAYIT §2.3 (ŞEF KARARI 2026-10-19b, cömert seçenek b): u = max(10, 2·m*, m_max_test).
    m* = R'nin CIFAR-100'de kullanacağı head-lr çarpanı (H05b sonrası); m_max_test = K4'te CIFAR-100'de bütün seed'lerinde ıraksamasız
    sınanan en büyük m. Verilmeyen terim formüle girmez; ikisi de yoksa 10 (eski davranış)."""
    u = HEAD_LR_UST_TABAN
    for ad, v, k in (("m_yildiz", m_yildiz, 2.0), ("m_max_test", m_max_test, 1.0)):
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0:
            raise UzayHatasi(f"{ad} pozitif sonlu sayı olmalı: {v!r}")
        u = max(u, k * float(v))
    return u


def uzay_kur(m_yildiz=None, m_max_test=None, hedef_genislet=None):
    """Arama uzayı (UZAY biçimi). Varsayılan argümanlarla UZAY'ın KENDİSİ döner (uzay_ozeti değişmez = eski davranış).
    hedef_genislet: {ad: θ} — R'nin (o veride) üreteceği değerler; uzay bunları kapsayacak biçimde MEKANİK genişler (ON-KAYIT §2.3)."""
    u = head_lr_ust(m_yildiz, m_max_test)
    uz = [list(x) for x in UZAY]
    for x in uz:
        if x[0] == "head_lr_mult":
            x[3] = max(x[3], u)
    adlar = {x[0]: x for x in uz}
    for ad, th in sorted((hedef_genislet or {}).items()):
        if ad not in adlar:
            raise UzayHatasi(f"hedef_genislet: uzay dışı anahtar {ad!r} (yalnız {sorted(adlar)})")
        x = adlar[ad]
        tur = x[1]
        if tur == "kat":
            if not any(c == th and type(c) is not bool and isinstance(c, str) == isinstance(th, str) for c in x[2]):
                raise UzayHatasi(f"hedef_genislet: {ad}={th!r} seçenek dışı {list(x[2])} (kategorik genişletme kuralı yok; şef)")
            continue
        if isinstance(th, bool) or not isinstance(th, (int, float)) or not math.isfinite(float(th)):
            raise UzayHatasi(f"hedef_genislet: {ad}={th!r} sonlu sayı değil")
        th = float(th)
        if tur == "log":
            if th <= 0:
                raise UzayHatasi(f"hedef_genislet: {ad}={th!r} log düğmede pozitif olmalı")
            if th < x[2] or th > x[3] or ad == "head_lr_mult":   # head-lr: 2θ payı her zaman (formülle simetrik)
                x[2], x[3] = min(x[2], th / 2.0), max(x[3], 2.0 * th)
        elif ad == "label_smoothing":
            if th < 0 or th >= 1:
                raise UzayHatasi(f"hedef_genislet: label_smoothing={th!r} [0, 1) dışında")
            x[3] = max(x[3], LS_UST_TABAN, min(LS_UST_TAVAN, th + LS_PAY))
            if th > x[3]:
                raise UzayHatasi(f"hedef_genislet: label_smoothing={th} > tavan {LS_UST_TAVAN} (kural tanımsız; şef)")
        else:
            if not (x[2] <= th <= x[3]):
                raise UzayHatasi(f"hedef_genislet: {ad}={th} [{x[2]}, {x[3]}] dışında (düz düğme genişletme kuralı yok; şef)")
    out = tuple(tuple(x) for x in uz)
    return UZAY if out == UZAY else out


def uzay_parametreleri_temiz(m_yildiz=None, m_max_test=None, hedef_genislet=None):
    """ayarlar'a yazılan biçim; varsayılanda None (eski çalışmaların ayarları değişmez)."""
    if m_yildiz is None and m_max_test is None and not hedef_genislet:
        return None
    return {"head_lr_m_yildiz": m_yildiz, "head_lr_m_max_test": m_max_test,
            "hedef_genislet": dict(sorted((hedef_genislet or {}).items())) or None,
            "head_lr_ust": head_lr_ust(m_yildiz, m_max_test)}


def uzay_kapsama(uzay, params):
    """params'ın uzayda kaldığı denetimi → kapsanmayan [(ad, değer, sınır)] listesi (mühür denetimi; boş = kapsıyor)."""
    eksik = []
    for ad, tur, a, b in uzay:
        if ad not in params:
            continue
        v = params[ad]
        if tur == "kat":
            if v not in a:
                eksik.append((ad, v, list(a)))
        elif not (a <= float(v) <= b):
            eksik.append((ad, v, [a, b]))
    return eksik

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


class Durdur(Exception):
    def __init__(self, rc, neden):
        super().__init__(neden)
        self.rc, self.neden = rc, neden


def simdi():
    return datetime.now().isoformat(timespec="seconds")


def atomik_json(yol, veri):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, yol)


def pid_canli(pid):
    if pid <= 0:
        return False
    if platform.system() == "Windows":
        r = subprocess.run(f'tasklist /FI "PID eq {pid}" /NH', shell=True, capture_output=True, text=True)
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# ───────────── bütçe sayımı ─────────────
def deneme_sayisi(n_b2):
    """N_B2 → arama deneme sayısı ⌈(N_B2 − 50)/2⌉ (en az 10)."""
    n_b2 = int(n_b2)
    if n_b2 < MIN_N_B2:
        raise ValueError(f"N_B2={n_b2} < {MIN_N_B2}: 10×5 doğrulama + en az 10 deneme (×2 seed) gerekir")
    return math.ceil((n_b2 - N_DOGRULAMA) / 2)


def pareto_pay(n_b2, dev_sureler, G, yuvarlama="tavan", taban=MIN_N_B2):
    """N_B2'yi G noktalarına geliştirme koşumlarının G dağılımıyla aynı oranda böler.
    Her geliştirme koşumu ölçülen süresine log-ölçekte en yakın G noktasına atanır (eşitlikte küçük bütçe).
    yuvarlama: 'tavan' (her pay ⌈oran·N_B2⌉; toplam ≥ N_B2 — cömertlik kuralı yönü) | 'hamilton' (en büyük kalan; toplam = N_B2).
    taban (ON-KAYIT §2.3 KARAR şef 2026-10-14, B2-KURULUM §6-6; varsayılan MIN_N_B2 = 70):
      dev_sayim_i > 0 ve pay_i < taban → pay_i = taban (toplam N_B2'yi aşabilir — fazlalık rakip lehine, `taban_ek` raporlanır);
      dev_sayim_i == 0 → pay_i = 0 ve G_i `aktarim` listesine girer (o G'de arama YOK; T_94'te donmuş B2 konfigürasyonu bütçe
      doldurucuyla taşınır). `yetersiz` taban SONRASI hesaplanır; taban > 0 iken aktarım noktaları `yetersiz`e girmez (taban ≥ 70 → boş).
      taban = 0 → eski davranış (pay/toplam/deneme/yetersiz değişmez; `aktarim` yalnız bilgi olarak eklenir)."""
    taban = int(taban)
    if taban < 0:
        raise ValueError("taban ≥ 0 olmalı")
    G = [float(g) for g in G]
    if sorted(G) != G or len(set(G)) != len(G) or G[0] <= 0:
        raise ValueError("G kesin artan pozitif olmalı")
    s = [float(x) for x in dev_sureler]
    if not s or any(not (x > 0 and math.isfinite(x)) for x in s):
        raise ValueError("geliştirme süreleri pozitif ve sonlu olmalı")
    sayim = [0] * len(G)
    for x in s:
        uz = [abs(math.log(x) - math.log(g)) for g in G]
        sayim[min(range(len(G)), key=lambda i: (round(uz[i], 12), i))] += 1
    kesir = [n_b2 * c / len(s) for c in sayim]
    if yuvarlama == "tavan":
        pay = [math.ceil(k - 1e-9) for k in kesir]
    elif yuvarlama == "hamilton":
        pay = [math.floor(k + 1e-9) for k in kesir]
        kalan = int(n_b2) - sum(pay)
        sira = sorted(range(len(G)), key=lambda i: (-(kesir[i] - pay[i]), i))
        for i in sira[:kalan]:
            pay[i] += 1
    else:
        raise ValueError("yuvarlama tavan|hamilton")
    pay_tabansiz = list(pay)
    aktarim = [G[i] for i, c in enumerate(sayim) if c == 0]
    taban_ek = 0
    if taban > 0:
        for i, c in enumerate(sayim):
            if c == 0:
                pay[i] = 0
            elif pay[i] < taban:
                taban_ek += taban - pay[i]
                pay[i] = taban
    deneme = [deneme_sayisi(p) if p >= MIN_N_B2 else None for p in pay]
    yetersiz = [G[i] for i, p in enumerate(pay) if p < MIN_N_B2 and not (taban > 0 and sayim[i] == 0)]
    return {"G": G, "dev_sayim": sayim, "dev_toplam": len(s), "oran": [c / len(s) for c in sayim], "pay": pay,
            "toplam": sum(pay), "deneme": deneme, "yuvarlama": yuvarlama, "yetersiz": yetersiz,
            "taban": taban, "taban_ek": taban_ek, "pay_tabansiz": pay_tabansiz, "aktarim": aktarim}


# ───────────── uzay, öneri, hyp ─────────────
def oner(trial, uzay=None):
    p = {}
    for ad, tur, a, b in (uzay or UZAY):
        if tur == "log":
            p[ad] = trial.suggest_float(ad, a, b, log=True)
        elif tur == "duz":
            p[ad] = trial.suggest_float(ad, a, b)
        else:
            p[ad] = trial.suggest_categorical(ad, list(a))
    return p


def etkin_params(tablo, veri, p):
    """Bellek-uygunluk (ON-KAYIT §3.1-Φ): tabloda 'uygunluk' varsa önerilen (genişlik, batch) hücresi uygun değilse ÖN-KAYITLI
    geri çekilme (butce_doldurucu.geri_cekil) uygulanır; amaç fonksiyonu f(geri_cekil(x)) olur (budama/eleme YOK; TPE önerdiği
    parametreyle etkin konfigürasyonun değerini görür). Dönüş (etkin_params, geri_cekilme_kaydı|None). Uygunluk yoksa p aynen."""
    if not getattr(tablo, "uygunluk_var", False):
        return dict(p), None
    w, B, neden = tablo.geri_cekil(veri, p["genislik_carpani"], p["batch_size"])
    if neden is None:
        return dict(p), None
    q = dict(p, genislik_carpani=w, batch_size=B)
    return q, {"onerilen": {"genislik_carpani": p["genislik_carpani"], "batch_size": p["batch_size"]},
               "etkin": {"genislik_carpani": w, "batch_size": B}, "neden": neden}


def uzay_ozeti(uzay=None):
    return hashlib.sha256(json.dumps(uzay or UZAY, sort_keys=True).encode()).hexdigest()[:16]


def ek_baslangic_yukle(yol, kip=None, veri=None, uzay=None):
    """--ek-baslangic: donmuş konfig (dondurulmus.json; 'params' alt sözlüğü, yoksa dosyanın kendisi) → UZAY'da doğrulanmış
    parametre sözlüğü. ON-KAYIT §2.3 KARAR (c): ½T_94/2T_94 aramalarında T_94'te donmuş B2 konfigürasyonu B0'dan SONRA ikinci
    başlangıç denemesi olarak eklenir. Kurallar: anahtarlar UZAY'ınkilerle BİREBİR (uzay dışı/eksik anahtar → rc=2); sürekli
    değer [alt, üst] içinde ve sonlu, kategorik değer seçeneklerden biri (bool reddedilir) → aksi rc=2; gerçek kipte SAHTE donmuş
    dosya reddedilir (rc=2); veri verilirse dosyanın `veri` alanı ona EŞİT olmalı (şef 2026-10-14; alan yok/farklı → rc=2 — sürdürmede
    de aynı denetim çalışır). Dönüş: (params, bilgi)."""
    yol = Path(yol)
    try:
        j = json.loads(yol.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise Durdur(2, f"--ek-baslangic okunamadı: {yol}: {e}")
    if not isinstance(j, dict):
        raise Durdur(2, f"--ek-baslangic {yol}: JSON sözlük değil")
    p = j.get("params", j)
    if not isinstance(p, dict):
        raise Durdur(2, f"--ek-baslangic {yol}: 'params' sözlük değil")
    if uzay is None:
        # donmuş konfig hangi uzayda arandıysa onunla doğrulanır (ayarlar.uzay_parametreleri; yoksa eski UZAY) — b2_aktarim yolu
        up = ((j.get("ayarlar") or {}).get("uzay_parametreleri") or {}) if isinstance(j.get("ayarlar"), dict) else {}
        try:
            uzay = uzay_kur(up.get("head_lr_m_yildiz"), up.get("head_lr_m_max_test"), up.get("hedef_genislet"))
        except UzayHatasi as e:
            raise Durdur(2, f"--ek-baslangic {yol}: uzay parametreleri geçersiz: {e}")
    if kip == "gercek" and str(j.get("kip", "")).lower() == "sahte":
        raise Durdur(2, f"--ek-baslangic {yol}: SAHTE kipte üretilmiş donmuş konfig gerçek kipte kullanılamaz")
    adlar = [ad for ad, *_ in uzay]
    disari = sorted(set(p) - set(adlar))
    eksik = [ad for ad in adlar if ad not in p]
    if disari or eksik:
        raise Durdur(2, f"--ek-baslangic {yol}: uzay dışı anahtar {disari} / eksik anahtar {eksik} (yalnız UZAY'ın 15 anahtarı)")
    temiz = {}
    for ad, tur, a, b in uzay:
        v = p[ad]
        if isinstance(v, bool):
            raise Durdur(2, f"--ek-baslangic {yol}: {ad}={v!r} (bool kabul edilmez)")
        if tur in ("log", "duz"):
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not (a <= float(v) <= b):
                raise Durdur(2, f"--ek-baslangic {yol}: {ad}={v!r} aralık dışı [{a}, {b}]")
            temiz[ad] = float(v)
        else:
            es = [c for c in a if c == v and type(c) is not bool and (isinstance(c, str) == isinstance(v, str))]
            if not es:
                raise Durdur(2, f"--ek-baslangic {yol}: {ad}={v!r} seçenek dışı {list(a)}")
            temiz[ad] = es[0]   # uzaydaki seçenek nesnesi (ör. 1 → 1.0)
    if veri is not None and j.get("veri") != veri:
        raise Durdur(2, f"--ek-baslangic {yol}: veri alanı {j.get('veri')!r} ≠ --veri {veri!r} (donmuş konfig başka veride seçildi)")
    bilgi = {"yol": str(yol), "kaynak_calisma": j.get("calisma"), "kaynak_T": j.get("T"), "kaynak_veri": j.get("veri"),
             "kaynak_kip": j.get("kip"), "kaynak_konfig_ozet": j.get("konfig_ozet"),
             # donmuş konfig B0 ile ÖZDEŞSE (T_94'te B2, B0'ı geçemediyse) yeniden enqueue edilmez: aynı noktayı ikinci kez
             # değerlendirmek bilgi eklemez ve doğrulamadaki farklı-konfig sayısını düşürür (10×5 → 9×5, bütçe eksik harcanır).
             "b0_ile_ozdes": temiz == B0}
    return temiz, bilgi


def hyp_kur(p, epoch):
    """Öneri → rakip_kos.py --hyp-json override (airbench94 hyp şeması + birleşik varyant anahtarları)."""
    return {"opt": {"train_epochs": float(epoch), "batch_size": int(p["batch_size"]), "lr": float(p["lr"]),
                    "momentum": float(p["momentum"]), "weight_decay": float(p["weight_decay"]),
                    "bias_scaler": float(p["bias_scaler"]), "label_smoothing": float(p["label_smoothing"]),
                    "whiten_bias_epochs": int(p["whiten_bias_epochs"]), "head_lr_mult": float(p["head_lr_mult"])},
            "aug": {"translate": int(p["translate"]), "cutout": int(p["cutout"])},
            "net": {"widths": BD.genislikler(p["genislik_carpani"]), "batchnorm_momentum": float(p["batchnorm_momentum"]),
                    "scaling_factor": float(p["scaling_factor"]), "tta_level": int(p["tta_level"])}}


def konfig_ozeti(hyp, norm, veri, T):
    b = json.dumps({"hyp": hyp, "norm": norm, "veri": veri, "T": float(T)}, sort_keys=True).encode()
    return hashlib.sha256(b).hexdigest()[:12]


def tureyen_tohum(tohum, k):
    return int(np.random.SeedSequence([int(tohum), int(k)]).generate_state(1)[0])


# ───────────── koşum dizini indeksi ─────────────
class KosumIndeksi:
    """runs_kok altındaki config.json'ları (kuyruk=ad) tarar: (varyant, seed) → dizinler (ada göre sıralı = zamana göre)."""

    def __init__(self, runs_kok, kuyruk, haric=()):
        self.runs_kok, self.kuyruk = Path(runs_kok), kuyruk
        self.haric = {str(Path(x)) for x in haric}  # bütçe dışı ilan edilmiş dizinler: yeniden kullanılmaz
        self.d = {}
        if self.runs_kok.exists():
            for x in sorted(self.runs_kok.iterdir()):
                self.ekle(x)

    def ekle(self, x):
        try:
            c = json.loads((Path(x) / "config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, NotADirectoryError):
            return
        if c.get("kuyruk") == self.kuyruk:
            lst = self.d.setdefault((str(c.get("varyant")), str(c.get("seed"))), [])
            if Path(x) not in lst:
                lst.append(Path(x))
                lst.sort()

    @staticmethod
    def oku(x):
        """Tamamlanmış ve metrikli ise sonuç sözlüğü, değilse None."""
        try:
            done = json.loads((x / ".done").read_text(encoding="utf-8"))
            m = json.loads((x / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if done.get("rc") != 0 or "val_acc" not in m:
            return None
        if any(k.startswith("test_") for k in m):
            raise Durdur(2, f"{x}: metrics.json'da test_ anahtarı — B2 yalnız val görür")
        return {"rc": 0, "metrics": m, "run_dir": str(x), "duvar_sn": float(done.get("sure_sn") or 0.0)}

    def bul(self, varyant, seed):
        for x in reversed(self.d.get((varyant, str(seed)), [])):
            if str(x) in self.haric:
                continue
            r = self.oku(x)
            if r:
                return r
        return None


# ───────────── değerlendiriciler ─────────────
class SahteKesinti(BaseException):
    """Test kancası: süreç ölümünü taklit eder (hiçbir temizlik yapılmaz)."""


def sahte_amac(p, epoch, seed, ozet):
    """GPU'suz SAHTE amaç: düzgün, B0'dan farklı bir tepeli deterministik yüzey + seed gürültüsü (σ≈0.002). ÖLÇÜM DEĞİL."""
    L = math.log
    y = (0.62 - 0.02 * L(p["lr"] / 14.0) ** 2 - 0.3 * (p["momentum"] - 0.85) ** 2 - 0.01 * L(p["weight_decay"] / 0.02) ** 2
         - 0.002 * L(p["bias_scaler"] / 64.0) ** 2 - 0.1 * (p["label_smoothing"] - 0.4) ** 2
         - 0.001 * abs(p["whiten_bias_epochs"] - 3) + {512: 0.002, 1024: 0.0, 2048: -0.004}[p["batch_size"]]
         - 0.002 * (p["translate"] - 2) ** 2 - 0.0005 * p["cutout"] + 0.01 * L(max(epoch, 0.1) / 9.9)
         + 0.004 * (p["genislik_carpani"] - 1.0) - 0.005 * L(p["scaling_factor"] * 9.0) ** 2
         - 0.05 * (p["batchnorm_momentum"] - 0.6) ** 2 + {0: -0.01, 1: -0.004, 2: 0.0}[p["tta_level"]]
         - 0.005 * L(p["head_lr_mult"] / 2.0) ** 2 + (0.001 if p["norm"] == "egitim" else 0.0))
    h = int(hashlib.sha256(f"{ozet}|{seed}".encode()).hexdigest()[:12], 16) / 16 ** 12
    g = int(hashlib.sha256(f"g|{ozet}|{seed}".encode()).hexdigest()[:12], 16) / 16 ** 12
    gurultu = 0.002 * math.sqrt(-2 * math.log(max(h, 1e-12))) * math.cos(2 * math.pi * g)  # Box–Muller
    return min(0.99, max(0.01, y + gurultu)), h


class SahteKosucu:
    """Koşum dizini + config.json + metrics.json + .done (kosum.py biçimi) yazar; GPU/torch YOK."""

    def __init__(self, runs_kok, kes_at=None, sure_carpani=None):
        self.runs_kok = Path(runs_kok)
        self.kes_at = kes_at                  # (varyant_alt_dizgesi, seed): bu değerlendirme BAŞLAMADAN süreç "ölür"
        self.sure_carpani = sure_carpani or {}  # {varyant_alt_dizgesi: çarpan} → bütçe dışı süre enjeksiyonu (test)
        self.sayac = 0

    def kos(self, istek):
        if self.kes_at and self.kes_at[0] in istek["varyant"] and int(self.kes_at[1]) == int(istek["seed"]):
            raise SahteKesinti(f"sahte kesinti: {istek['varyant']} s{istek['seed']}")
        while True:
            self.sayac += 1
            rd = self.runs_kok / f"{istek['varyant']}_s{istek['seed']}-{self.sayac:05d}"
            if not rd.exists():
                break
        rd.mkdir(parents=True, exist_ok=False)
        atomik_json(rd / "config.json", {"run_id": rd.name, "varyant": istek["varyant"], "seed": str(istek["seed"]),
                                         "kuyruk": istek["kuyruk"], "etiket": istek["etiket"], "asama": 3,
                                         "kip": "SAHTE", "komut": ["<sahte amaç>"]})
        acc, h = sahte_amac(istek["params"], istek["epoch"]["epoch"], istek["seed"], istek["ozet"])
        carpan = next((c for k, c in self.sure_carpani.items() if k in istek["varyant"]), 1.0)
        sure = istek["epoch"]["beklenen_sure_sn"] * (1.0 + 0.02 * (h - 0.5)) * carpan
        m = {"val_acc": acc, "egitim_sure_sn": sure, "sure_gecerli": 1, "seed": int(istek["seed"]),
             "adim": istek["epoch"]["adim_toplam"], "epoch_hyp": istek["epoch"]["epoch"], "cihaz": "SAHTE (GPU yok)",
             "tta_level": istek["params"]["tta_level"], "sahte": True}
        atomik_json(rd / "metrics.json", m)
        atomik_json(rd / ".done", {"rc": 0, "sure_sn": round(sure + 20.0, 1), "bitis": simdi(), "metrics_var": True,
                                   "metrics": m})
        return {"rc": 0, "metrics": m, "run_dir": str(rd), "duvar_sn": round(sure + 20.0, 1), "oom": False}


class GercekKosucu:
    """Her değerlendirme: SK/kosum.py (--gpu-zorunlu, --kuyruk) → WS/scripts/rakip_kos.py (GPU). Yalnız şef başlatır."""

    def __init__(self, ws, varyant_yolu, veri, hyp_dir, zaman_siniri_dk=30, py=None, maske=None):
        self.ws, self.varyant_yolu, self.veri = Path(ws), varyant_yolu, veri
        self.hyp_dir, self.zaman_siniri_dk, self.py = Path(hyp_dir), zaman_siniri_dk, py or sys.executable
        self.runs_kok = self.ws / "runs"
        self.maske = (veri in HEDEF_VERI) if maske is None else bool(maske)

    def komut(self, istek, hyp_yol):
        return [self.py, str(SK / "kosum.py"), "--kok", str(self.ws), "--varyant", istek["varyant"],
                "--seed", str(istek["seed"]), "--kuyruk", istek["kuyruk"], "--etiket", istek["etiket"], "--asama", "3",
                "--gpu-zorunlu", "--zaman-siniri-dk", str(self.zaman_siniri_dk), "--kural", json.dumps(KURAL), "--",
                self.py, str(self.ws / "scripts" / "rakip_kos.py"), "--betik", "airbench94", "--varyant", self.varyant_yolu,
                "--veri", self.veri, "--bolum", "val", "--seed", str(istek["seed"]), "--cihaz", "cuda", "--isinma",
                "--isinma-epoch", "1", "--isinma-birak",  # ON-KAYIT §8 / şef kararı 2026-10-19 (K3-KAL-TESHIS): bütün kollar
                "--norm", istek["params"]["norm"], "--hyp-json", str(hyp_yol)] + \
               (["--konsol-maske"] if self.maske else []) + ["--cikti", "{RUN_DIR}"]   # B2-hedef: yalnız konsol maskesi

    def kos(self, istek):
        hyp_yol = self.hyp_dir / f"{istek['ozet']}.json"
        if not hyp_yol.exists():
            atomik_json(hyp_yol, istek["hyp"])
        r = subprocess.run(self.komut(istek, hyp_yol), cwd=str(self.ws), capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        m = re.search(r"run=(\S+)", r.stdout or "")
        rd = self.runs_kok / m.group(1) if m else None
        if r.returncode == 97:
            raise Durdur(6, f"kosum.py rc=97: GPU zorunlu ama CUDA yok ({rd})")
        if rd is None or not rd.exists():
            raise Durdur(6, f"kosum.py çıktısında run dizini yok (rc={r.returncode}): {r.stdout[-500:]} {r.stderr[-500:]}")
        sonuc = KosumIndeksi.oku(rd)
        if sonuc:
            sonuc["oom"] = False
            return sonuc
        log = ""
        try:
            log = (rd / "stdout.log").read_text(encoding="utf-8", errors="replace")[-20000:]
        except OSError:
            pass
        oom = ("OutOfMemoryError" in log) or ("CUDA out of memory" in log)
        try:
            duvar = float(json.loads((rd / ".done").read_text(encoding="utf-8")).get("sure_sn") or 0.0)
        except (OSError, json.JSONDecodeError):
            duvar = 0.0
        return {"rc": r.returncode or 1, "metrics": None, "run_dir": str(rd), "duvar_sn": duvar, "oom": oom}


# ───────────── sürücü ─────────────
class Surucu:
    def __init__(self, calisma, n_b2, T, kalibrasyon, kip, veri="cifar100", tohum=TPE_TOHUM, sonuc_kok=None,
                 kosucu=None, gpu_sa_hedef=None, gpu_sa_tavan=None, varyant_yolu=VARSAYILAN_VARYANT,
                 kalibrasyon_yenilendi=False, max_basarisiz=10, zaman_siniri_dk=30, n_egitim=None, n_deger=None,
                 runs_kok=None, ek_baslangic=None, head_lr_m_yildiz=None, head_lr_m_max_test=None, hedef_genislet=None):
        if kip not in ("gercek", "sahte"):
            raise Durdur(2, "kip gercek|sahte")
        if (kip == "sahte") != calisma.startswith("SAHTE_"):
            raise Durdur(2, "sahte kipte çalışma adı 'SAHTE_' ile başlamalı; gerçek kipte başlayamaz (karışma önlemi)")
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", calisma):
            raise Durdur(2, "çalışma adı yalnız [A-Za-z0-9_-]")
        # uzay (ON-KAYIT §2.3; ŞEF 2026-10-19b): head-lr üst sınırı formülü + hedef genişletmesi; varsayılan = eski UZAY
        try:
            self.uzay = uzay_kur(head_lr_m_yildiz, head_lr_m_max_test, hedef_genislet)
            self.uzay_parametreleri = uzay_parametreleri_temiz(head_lr_m_yildiz, head_lr_m_max_test, hedef_genislet)
        except UzayHatasi as e:
            raise Durdur(2, f"uzay: {e}")
        # ikinci başlangıç denemesi (KARAR c): DB'ye yazmadan ÖNCE doğrulanır (hatalı dosya → rc=2, çalışma oluşmaz)
        self.ek_baslangic, self.ek_bilgi = (ek_baslangic_yukle(ek_baslangic, kip, veri, self.uzay) if ek_baslangic
                                            else (None, None))
        self.calisma, self.kip, self.veri = calisma, kip, veri
        # B2-hedef (hedef veri) ZORUNLU "yalnız konsol maskesi": doğruluk yalnız optuna DB + koşum metrics.json; denemeler.csv,
        # dogrulama.csv, dondurulmus.json, durum çıktısı ve rakip_kos stdout'u maskeli (ON-KAYIT §1, şef kararı 2026-10-19)
        self.maske = veri in HEDEF_VERI
        self.n_b2, self.T, self.tohum = int(n_b2), float(T), int(tohum)
        self.n_hedef = deneme_sayisi(self.n_b2)
        self.gpu_sa_hedef, self.gpu_sa_tavan = gpu_sa_hedef, gpu_sa_tavan
        self.max_basarisiz = max_basarisiz
        self.tablo = BD.KalibrasyonTablosu.yukle(kalibrasyon)
        ne, nd = BD.VERI_BOYUT[veri]
        self.n_egitim, self.n_deger = int(n_egitim or ne), int(n_deger or nd)
        self.sonuc_kok = Path(sonuc_kok) if sonuc_kok else SONUC_KOK
        self.dir = self.sonuc_kok / calisma
        self.db = self.sonuc_kok / f"{calisma}.db"
        self.kuyruk = f"b2-{calisma}"
        self.varyant_yolu = varyant_yolu
        if kip == "gercek":
            if self.tablo.sahte:
                raise Durdur(2, f"kalibrasyon tablosu {self.tablo.durum}: gerçek kip yalnız OLCULMUS tablo kabul eder")
            vy = WS / varyant_yolu
            if not vy.is_file():
                raise Durdur(2, f"birleşik varyant yok: {vy} (H05 head_lr_mult + H06 cutout tek portta; "
                                f"varyantlar/_varyant_uret.py ile üretilip testlenmeli — rakip/B2-KURULUM.md §Açık kararlar)")
            metin = vy.read_text(encoding="utf-8")
            if "head_lr_mult" not in metin or "'cutout'" not in metin:
                raise Durdur(2, f"varyant {vy} head_lr_mult ve aug.cutout anahtarlarını taşımıyor")
            self.kosucu = kosucu or GercekKosucu(WS, varyant_yolu, veri, self.dir / "hyp", zaman_siniri_dk, maske=self.maske)
        else:
            self.kosucu = kosucu or SahteKosucu(self.dir / "runs_sahte")
        self.runs_kok = Path(runs_kok) if runs_kok else Path(self.kosucu.runs_kok)
        self.kalibrasyon_yenilendi = kalibrasyon_yenilendi
        self.dir.mkdir(parents=True, exist_ok=True)
        url = "sqlite:///" + str(self.db.resolve()).replace("\\", "/")
        self.storage = optuna.storages.RDBStorage(url, engine_kwargs={"connect_args": {"timeout": 120}})
        try:
            self.study = optuna.create_study(study_name=calisma, storage=self.storage, direction="maximize",
                                             sampler=self._sampler(0), pruner=optuna.pruners.NopPruner(),
                                             load_if_exists=True)  # budama YOK (ön kayıt)
            self._ayarlar_denetle()
        except BaseException:
            self.kapat()
            raise

    # ---- ayarlar ----
    def _ayarlar(self):
        return {"calisma": self.calisma, "kip": self.kip, "veri": self.veri, "n_b2": self.n_b2, "T": self.T,
                "tohum": self.tohum, "n_startup": N_STARTUP, "arama_seedleri": list(ARAMA_SEEDLERI),
                "dogrulama_seedleri": list(DOGRULAMA_SEEDLERI), "n_dogrulama_konfig": N_DOGRULAMA_KONFIG,
                "uzay_ozeti": uzay_ozeti(self.uzay), "varyant_yolu": self.varyant_yolu, "n_egitim": self.n_egitim,
                "n_deger": self.n_deger, "gpu_sa_hedef": self.gpu_sa_hedef, "gpu_sa_tavan": self.gpu_sa_tavan,
                "kalibrasyon_sha256": self.tablo.sha256(), "kalibrasyon_yol": str(self.tablo.yol),
                "kalibrasyon_durum": self.tablo.durum, "optuna": optuna.__version__,
                # KARAR (c): ikinci başlangıç denemesi (None = yok). Değer = doğrulanmış parametreler; sürdürmede farklıysa rc=2.
                "ek_baslangic": self.ek_baslangic, "ek_baslangic_bilgi": self.ek_bilgi,
                **({"maske": True} if self.maske else {}),   # yalnız hedef veride (CIFAR çalışmalarının ayarları değişmez)
                # yalnız varsayılan dışı uzayda (eski çalışmaların ayarları değişmez; sürdürmede farklıysa rc=2)
                **({"uzay_parametreleri": self.uzay_parametreleri, "uzay": [list(x) for x in self.uzay]}
                   if self.uzay_parametreleri else {})}

    def _ayarlar_denetle(self):
        # JSON gidiş-dönüşüyle normalleştir (2026-10-25 K5 hazırlığı, rakip-kurucu): DB'deki user_attrs JSON'dur; `uzay` içindeki
        # kategorik seçenek demetleri (tuple) DB'den liste olarak döner → varsayılan-dışı uzayda (u = 40) HER sürdürme rc=2 veriyordu.
        yeni = json.loads(json.dumps(self._ayarlar(), ensure_ascii=False))
        eski = self.study.user_attrs.get("ayarlar")
        if eski is None:
            self.study.set_user_attr("ayarlar", yeni)
            self.study.set_user_attr("ayar_gecmisi", [{"zaman": simdi(), "olay": "olusturuldu"}])
            return
        serbest = {"kalibrasyon_yol", "ek_baslangic_bilgi"}  # dosya yolu/kaynak bilgisi serbest; parametreler değil
        if self.kalibrasyon_yenilendi:
            serbest |= {"kalibrasyon_sha256", "kalibrasyon_durum"}
        fark = {k: (eski.get(k), v) for k, v in yeni.items() if k not in serbest and eski.get(k) != v and k != "optuna"}
        if fark:
            raise Durdur(2, f"sürdürme ayarları kayıtlı çalışmayla çelişiyor: {fark}")
        if eski.get("optuna") != yeni["optuna"]:
            raise Durdur(2, f"Optuna sürümü değişti ({eski.get('optuna')} → {yeni['optuna']}): determinizm garantisi yok")
        if eski.get("kalibrasyon_sha256") != yeni["kalibrasyon_sha256"]:
            g = self.study.user_attrs.get("ayar_gecmisi", [])
            g.append({"zaman": simdi(), "olay": "kalibrasyon_yenilendi", "eski": eski.get("kalibrasyon_sha256"),
                      "yeni": yeni["kalibrasyon_sha256"]})
            self.study.set_user_attr("ayar_gecmisi", g)
            self.study.set_user_attr("ayarlar", yeni)

    def _sampler(self, k):
        return optuna.samplers.TPESampler(multivariate=True, seed=tureyen_tohum(self.tohum, k), n_startup_trials=N_STARTUP)

    # ---- sayımlar ----
    def _denemeler(self, durum=None):
        t = self.study.get_trials(deepcopy=False)
        return [x for x in t if durum is None or x.state in durum]

    def karara_baglanan(self):
        """k: karara bağlanmış deneme sayısı (COMPLETE + PRUNED + FAIL[tuketti]). Kesinti/bütçe-dışı FAIL sayılmaz."""
        return sum(1 for t in self._denemeler() if t.state in (TrialState.COMPLETE, TrialState.PRUNED)
                   or (t.state == TrialState.FAIL and t.user_attrs.get("tuketti")))

    def tamamlanan(self):
        return self._denemeler((TrialState.COMPLETE,))

    def duvar_toplam(self):
        top, n = 0.0, 0
        for t in self._denemeler((TrialState.COMPLETE, TrialState.FAIL, TrialState.PRUNED)):
            dv = t.user_attrs.get("duvar_sn") or []
            top += sum(dv) + sum(t.user_attrs.get("basarisiz_duvar_sn") or [])
            if t.state == TrialState.COMPLETE:
                n += len(dv)
        ort = top / n if n else 0.0
        return top, ort

    def _devam_mi(self):
        n = len(self.tamamlanan())
        top, ort = self.duvar_toplam()
        if self.gpu_sa_tavan is not None and n >= 1:
            if top + 2 * ort + N_DOGRULAMA * ort > self.gpu_sa_tavan * 3600:
                return False, "gpu_sa_tavan"
        if n < self.n_hedef:
            return True, "sayi"
        if self.gpu_sa_hedef is not None and top + N_DOGRULAMA * ort < self.gpu_sa_hedef * 3600:
            return True, "gpu_sa_hedef"
        return False, "tamam"

    # ---- değerlendirme ----
    def _degerlendir(self, istek, basarisiz_duvar):
        r = self.indeks.bul(istek["varyant"], istek["seed"])
        if r:
            r["yeniden_kullanildi"] = True
            return r
        son = None
        for _ in range(2):
            son = self.kosucu.kos(istek)
            self.indeks.ekle(son["run_dir"])
            if son["rc"] == 0 and son.get("metrics") and "val_acc" in son["metrics"]:
                son["yeniden_kullanildi"] = False
                return son
            basarisiz_duvar.append(float(son.get("duvar_sn") or 0.0))
            self._bildir(f"B2-DEGERLENDIRME-BASARISIZ {istek['varyant']} s{istek['seed']} rc={son['rc']} oom={son.get('oom')}")
            if son.get("oom"):
                break
        return son

    def _istek(self, varyant, seed, p, ep, hyp, ozet):
        return {"varyant": varyant, "seed": seed, "params": p, "epoch": ep, "hyp": hyp, "ozet": ozet,
                "kuyruk": self.kuyruk, "etiket": f"B2 TPE {self.calisma} (eşit-HPO airbench, T={self.T:g}s)"}

    def _bir_deneme(self):
        k = self.karara_baglanan()
        self.study.sampler = self._sampler(k)
        if k == 0 and not self._denemeler((TrialState.WAITING,)):
            self.study.enqueue_trial(dict(B0), user_attrs={"b0_receti": True})
        elif (k == 1 and self.ek_baslangic is not None and not self.ek_bilgi.get("b0_ile_ozdes")
              and not self._denemeler((TrialState.WAITING,))):
            # KARAR (c): B0'dan SONRA ikinci başlangıç = donmuş T_94 konfigürasyonu; normal deneme olarak sayılır
            self.study.enqueue_trial(dict(self.ek_baslangic),
                                     user_attrs={"ek_baslangic": True,
                                                 "ek_kaynak_ozet": (self.ek_bilgi or {}).get("kaynak_konfig_ozet")})
        trial = self.study.ask()
        p = oner(trial, self.uzay)
        trial.set_user_attr("k", k)
        p, gc = etkin_params(self.tablo, self.veri, p)   # bellek-uygunluk: ön-kayıtlı geri çekilme (R/kartlarla aynı fonksiyon)
        if gc:
            trial.set_user_attr("geri_cekilme", gc)
        trial.set_user_attr("params_etkin", p)
        try:
            ep = BD.epoch_doldur(self.T, self.tablo, p["genislik_carpani"], p["batch_size"], p["tta_level"],
                                 self.n_egitim, self.n_deger, p["cutout"],
                                 veri=self.veri if self.tablo.uygunluk_var else None)
        except BD.ButceHatasi as e:
            trial.set_user_attr("neden", f"butce_yetersiz: {e}")
            self.study.tell(trial, state=TrialState.PRUNED)  # değerlendirme YOK; TPE'ye "en kötü" bilgisi (budama değil)
            return
        except BD.KalibrasyonHatasi as e:
            trial.set_user_attr("neden", f"kalibrasyon_eksik: {e}")
            self.study.tell(trial, state=TrialState.FAIL)
            raise Durdur(4, str(e))
        hyp = hyp_kur(p, ep["epoch"])
        ozet = konfig_ozeti(hyp, p["norm"], self.veri, self.T)
        trial.set_user_attr("epoch", ep)
        trial.set_user_attr("konfig_ozet", ozet)
        trial.set_user_attr("hyp", hyp)
        varyant = f"B2_{self.calisma}_a{k:04d}_{ozet}"
        accs, sureler, gecerli, dirs, duvar, bduvar = [], [], [], [], [], []
        for s in ARAMA_SEEDLERI:
            r = self._degerlendir(self._istek(varyant, s, p, ep, hyp, ozet), bduvar)
            if r["rc"] != 0 or not r.get("metrics"):
                trial.set_user_attr("basarisiz_duvar_sn", bduvar)
                trial.set_user_attr("duvar_sn", duvar)
                trial.set_user_attr("neden", f"degerlendirme_basarisiz rc={r['rc']} oom={r.get('oom')} {r.get('run_dir')}")
                if r.get("oom"):
                    trial.set_user_attr("neden", f"bellek_yetersiz (6 GB) {r.get('run_dir')}")
                    self.study.tell(trial, state=TrialState.PRUNED)
                    return
                trial.set_user_attr("tuketti", True)
                self.study.tell(trial, state=TrialState.FAIL)
                nb = sum(1 for t in self._denemeler((TrialState.FAIL,)) if t.user_attrs.get("tuketti"))
                if nb > self.max_basarisiz:
                    raise Durdur(5, f"{nb} başarısız deneme (> {self.max_basarisiz}) — teşhis gerekir")
                return
            m = r["metrics"]
            a = float(m["val_acc"])
            accs.append(a if math.isfinite(a) else 0.0)
            if not math.isfinite(a):
                trial.set_user_attr("iraksama", True)
            dirs.append(r["run_dir"])
            duvar.append(float(r.get("duvar_sn") or 0.0))
            sureler.append(float(m["egitim_sure_sn"]))
            gecerli.append(int(m.get("sure_gecerli", 0)))
        g = BD.gecerlilik([s for s, v in zip(sureler, gecerli) if v == 1], self.T)
        trial.set_user_attr("val_acc_seed", accs)
        trial.set_user_attr("run_dir", dirs)
        trial.set_user_attr("duvar_sn", duvar)
        trial.set_user_attr("basarisiz_duvar_sn", bduvar)
        trial.set_user_attr("egitim_sure_sn", sureler)
        trial.set_user_attr("sure_denetim", g)
        if g["gecerli"] is False:
            red = list(self.study.user_attrs.get("reddedilen_dizinler", [])) + dirs
            self.study.set_user_attr("reddedilen_dizinler", red)
            self.indeks.haric |= {str(Path(x)) for x in dirs}
            t_ad = (g["medyan"] - ep["t_sabit_sn"]) / ep["adim_toplam"]
            trial.set_user_attr("neden", f"butce_disi: medyan {g['medyan']:.3f}s, T={self.T:g}s (oran {g['oran']:.4f}); "
                                         f"ölçülen t_adim≈{t_ad:.5f}s (tablo {ep['t_adim_sn']:.5f}s)")
            self.study.tell(trial, state=TrialState.FAIL)
            raise Durdur(4, f"deneme k={k} bütçe dışı (±%5): medyan {g['medyan']:.2f}s vs T={self.T:g}s; konfig "
                            f"genislik={p['genislik_carpani']} batch={p['batch_size']} tta={p['tta_level']} cutout={p['cutout']}"
                            f" → kalibrasyonu yenile, --kalibrasyon-yenilendi ile sürdür")
        self.study.tell(trial, float(np.mean(accs)))

    def _kesintileri_kapat(self):
        for t in self._denemeler((TrialState.RUNNING,)):
            self.storage.set_trial_user_attr(t._trial_id, "neden", "kesinti (süreç öldü; aynı k yeniden önerilir)")
            self.study.tell(t.number, state=TrialState.FAIL)

    # ---- doğrulama ----
    def _dogrulama(self):
        tam = sorted(self.tamamlanan(), key=lambda t: (-t.value, t.number))
        secilen, gorulen = [], set()
        for t in tam:
            oz = t.user_attrs["konfig_ozet"]
            if oz not in gorulen:
                gorulen.add(oz)
                secilen.append(t)
            if len(secilen) == N_DOGRULAMA_KONFIG:
                break
        satirlar = []
        for sira, t in enumerate(secilen):
            p, ep, hyp, oz = (t.user_attrs.get("params_etkin") or t.params, t.user_attrs["epoch"], t.user_attrs["hyp"],
                              t.user_attrs["konfig_ozet"])
            varyant = f"B2_{self.calisma}_v_{oz}"
            v, sure, gec, duv = [], [], [], []
            for s in DOGRULAMA_SEEDLERI:
                bd = []
                r = self._degerlendir(self._istek(varyant, s, p, ep, hyp, oz), bd)
                if r["rc"] != 0 or not r.get("metrics"):
                    raise Durdur(5, f"doğrulama değerlendirmesi başarısız (aramada başarılı konfig): {varyant} s{s} "
                                    f"rc={r['rc']} {r.get('run_dir')} — altyapı teşhisi")
                a = float(r["metrics"]["val_acc"])
                v.append(a if math.isfinite(a) else 0.0)
                sure.append(float(r["metrics"]["egitim_sure_sn"]))
                gec.append(int(r["metrics"].get("sure_gecerli", 0)))
                duv.append(float(r.get("duvar_sn") or 0.0) + sum(bd))
            yedi = list(t.user_attrs["val_acc_seed"]) + v
            satirlar.append({"arama_sirasi": sira, "deneme": t.number, "k": t.user_attrs["k"], "konfig_ozet": oz,
                             "arama_ort": t.value, "dogrulama_ort": float(np.mean(v)), "yedi_ort": float(np.mean(yedi)),
                             "yedi_std": float(np.std(yedi, ddof=1)), "dogrulama_seed": v, "arama_seed":
                             t.user_attrs["val_acc_seed"], "params": p, "epoch": ep, "hyp": hyp,
                             "sure_denetim_dogrulama": BD.gecerlilik([s for s, g in zip(sure, gec) if g == 1], self.T),
                             "duvar_sn": duv})
        return satirlar

    # ---- kuyruk taklidi (kuyruk.py izle uyumu) ----
    def _yollar(self):
        kd = self.runs_kok / "kuyruklar"
        return kd / f"{self.kuyruk}.baslat.json", kd / f"{self.kuyruk}.KUYRUK.done"

    def _bildir(self, satir):
        try:
            self.runs_kok.mkdir(parents=True, exist_ok=True)
            with open(self.runs_kok / "BILDIRIM.log", "a", encoding="utf-8") as f:
                f.write(f"{simdi()} {satir}\n")
        except OSError:
            pass

    def _kilit(self):
        kf = self.sonuc_kok / f"{self.calisma}.kilit"
        if kf.exists():
            try:
                pid = int(json.loads(kf.read_text(encoding="utf-8")).get("pid", 0))
            except (OSError, json.JSONDecodeError, ValueError):
                pid = 0
            if pid != os.getpid() and pid_canli(pid):
                raise Durdur(3, f"çalışma {self.calisma} başka bir sürücüde koşuyor (pid {pid})")
        atomik_json(kf, {"pid": os.getpid(), "baslangic": simdi(), "makine": platform.node()})
        return kf

    # ---- ana akış ----
    def calis(self):
        kf = self._kilit()
        baslat, done = self._yollar()
        if done.exists():
            done.unlink()
        atomik_json(baslat, {"pid": os.getpid(), "baslangic": simdi(), "toplam": self.n_hedef * 2 + N_DOGRULAMA,
                             "paralel": 1, "makine": platform.node(), "tur": "b2_tpe"})
        self.indeks = KosumIndeksi(self.runs_kok, self.kuyruk, self.study.user_attrs.get("reddedilen_dizinler", []))
        self._bildir(f"KUYRUK-BAŞLADI {self.kuyruk} toplam={self.n_hedef * 2 + N_DOGRULAMA} paralel=1 pid={os.getpid()} (b2_tpe)")
        t0 = time.time()
        rc, neden, durum = 0, "", "BITTI"
        try:
            self._kesintileri_kapat()
            while True:
                devam, gerekce = self._devam_mi()
                if not devam:
                    break
                self._bir_deneme()
                self._ara_cikti()
            if gerekce == "gpu_sa_tavan":
                self.study.set_user_attr("azaltilmis", True)
            satirlar = self._dogrulama()
            self._dondur(satirlar, gerekce)
        except Durdur as e:
            rc, neden, durum = e.rc, e.neden, f"b2-durdu-rc{e.rc}"
            self._bildir(f"B2-DURDU {self.kuyruk} rc={e.rc} {e.neden}")
        self._ara_cikti()
        n_c = len(self.tamamlanan())
        atomik_json(done, {"kuyruk": self.kuyruk, "toplam": self.n_hedef * 2 + N_DOGRULAMA, "basarili": n_c,
                           "basarisiz": 0 if rc == 0 else 1, "sure_sn": round(time.time() - t0, 1), "bitis": simdi(),
                           "kademeli": False, "durduruldu_asama": None if rc == 0 else durum, "kapi_raporlari": [],
                           "neden": neden, "tur": "b2_tpe"})
        self._bildir(f"KUYRUK-BİTTİ {self.kuyruk} rc={rc} tamamlanan_deneme={n_c} sure={round(time.time() - t0, 1)}s")
        try:
            kf.unlink()
        except OSError:
            pass
        return rc

    def kapat(self):
        """sqlite bağlantılarını bırakır (Windows'ta dosya kilidi; testlerde geçici dizin silinebilsin)."""
        try:
            self.storage.engine.dispose()
        except Exception:
            pass

    def butce_ozeti(self):
        tam = self.tamamlanan()
        top, ort = self.duvar_toplam()
        fail = self._denemeler((TrialState.FAIL,))
        return {"n_b2_verilen": self.n_b2, "deneme_hedef": self.n_hedef, "deneme_tamam": len(tam),
                "degerlendirme_arama": 2 * len(tam), "elenen_butce_yetersiz_veya_bellek":
                len(self._denemeler((TrialState.PRUNED,))),
                "basarisiz_tuketen": sum(1 for t in fail if t.user_attrs.get("tuketti")),
                "kesinti_veya_butce_disi": sum(1 for t in fail if not t.user_attrs.get("tuketti")),
                "duvar_sn_arama_toplam": top, "duvar_sn_degerlendirme_ort": ort}

    def _ara_cikti(self):
        alanlar = ["k", "deneme", "durum", "deger", "konfig_ozet", "epoch", "sure_medyan", "sure_gecerli", "neden"] + \
                  [a for a, *_ in UZAY]
        with open(self.dir / "denemeler.csv.tmp", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=alanlar)
            w.writeheader()
            for t in self._denemeler():
                sd = t.user_attrs.get("sure_denetim") or {}
                w.writerow({"k": t.user_attrs.get("k"), "deneme": t.number, "durum": t.state.name,
                            "deger": (MASKE if t.value is not None else None) if self.maske else t.value,
                            "konfig_ozet": t.user_attrs.get("konfig_ozet"),
                            "epoch": (t.user_attrs.get("epoch") or {}).get("epoch"), "sure_medyan": sd.get("medyan"),
                            "sure_gecerli": sd.get("gecerli"), "neden": t.user_attrs.get("neden", ""),
                            **{a: t.params.get(a) for a, *_ in UZAY}})
        os.replace(self.dir / "denemeler.csv.tmp", self.dir / "denemeler.csv")
        atomik_json(self.dir / "durum.json", {"zaman": simdi(), "ayarlar": self.study.user_attrs.get("ayarlar"),
                                              "butce": self.butce_ozeti()})

    def _dondur(self, satirlar, gerekce):
        en = max(satirlar, key=lambda s: (s["yedi_ort"], -s["arama_sirasi"]))
        ozet = self.butce_ozeti()
        n_dog = sum(len(s["dogrulama_seed"]) for s in satirlar)
        ozet.update({"degerlendirme_dogrulama": n_dog, "n_b2_gerceklesen": ozet["degerlendirme_arama"] + n_dog,
                     "arama_bitis_gerekcesi": gerekce, "azaltilmis": bool(self.study.user_attrs.get("azaltilmis"))})
        with open(self.dir / "dogrulama.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["arama_sirasi", "deneme", "k", "konfig_ozet", "arama_ort", "dogrulama_ort",
                                              "yedi_ort", "yedi_std", "donmus"])
            w.writeheader()
            for s in satirlar:
                w.writerow({**{k: (MASKE if (self.maske and k in DOGRULAMA_DOGRULUK_ALANLARI) else s[k])
                               for k in ("arama_sirasi", "deneme", "k", "konfig_ozet", "arama_ort",
                                         "dogrulama_ort", "yedi_ort", "yedi_std")},
                            "donmus": int(s is en)})
        dg = ([{k: v for k, v in s.items() if k not in DOGRULAMA_DOGRULUK_ALANLARI} for s in satirlar] if self.maske
              else satirlar)
        donmus = {
            "calisma": self.calisma, "kip": self.kip, "zaman": simdi(), "veri": self.veri, "T": self.T,
            "konfig_ozet": en["konfig_ozet"], "params": en["params"], "hyp_json": en["hyp"], "norm": en["params"]["norm"],
            "epoch": en["epoch"], "varyant_yolu": self.varyant_yolu, "yedi_ort": en["yedi_ort"],
            "yedi_seed": en["arama_seed"] + en["dogrulama_seed"], "dogrulama": dg, "butce": ozet,
            "ayarlar": self.study.user_attrs.get("ayarlar"), "ayar_gecmisi": self.study.user_attrs.get("ayar_gecmisi"),
            "rakip_kos_ornek": f"rakip_kos.py --betik airbench94 --varyant {self.varyant_yolu} --veri {self.veri} "
                               f"--bolum val --seed <s> --cihaz cuda --isinma --isinma-epoch 1 --isinma-birak "
                               f"--norm {en['params']['norm']} "
                               f"--hyp-json <dondurulmus.json:hyp_json> --cikti {{RUN_DIR}}",
            "not": "SAHTE amaç fonksiyonu — ÖLÇÜM DEĞİL" if self.kip == "sahte" else "val seçimi; test K5'te kilit açılınca"}
        if self.maske:   # ON-KAYIT §1: hedef val doğruluğu dondurma özetine de yazılmaz (yalnız DB + koşum metrics.json)
            donmus.pop("yedi_ort")
            donmus.pop("yedi_seed")
            donmus["dogruluk_maskeli"] = True
        atomik_json(self.dir / "dondurulmus.json", donmus)
        self.study.set_user_attr("donduruldu", en["konfig_ozet"])


def durum_yaz(calisma, sonuc_kok=None):
    sk = Path(sonuc_kok) if sonuc_kok else SONUC_KOK
    db = sk / f"{calisma}.db"
    if not db.exists():
        print(f"çalışma yok: {db}")
        return 2
    st = optuna.load_study(study_name=calisma, storage="sqlite:///" + str(db.resolve()).replace("\\", "/"))
    say = {}
    for t in st.get_trials(deepcopy=False):
        say[t.state.name] = say.get(t.state.name, 0) + 1
    a = st.user_attrs.get("ayarlar", {})
    print(f"{calisma}: {say}  hedef deneme={deneme_sayisi(a['n_b2']) if a else '?'}  T={a.get('T')}  veri={a.get('veri')}")
    tam = [t for t in st.get_trials(deepcopy=False) if t.state == TrialState.COMPLETE]
    if tam:
        b = max(tam, key=lambda t: t.value)
        deger = MASKE if a.get("maske") else f"{b.value:.4f}"   # B2-hedef: hedef val doğruluğu konsola basılmaz
        print(f"en iyi arama değeri {deger} (deneme {b.number}, k={b.user_attrs.get('k')}, {b.user_attrs.get('konfig_ozet')})")
    print(f"dondurulmuş: {st.user_attrs.get('donduruldu', 'henüz yok')}")
    if a.get("ek_baslangic"):
        print(f"ek başlangıç (deneme k=1): {(a.get('ek_baslangic_bilgi') or {}).get('kaynak_konfig_ozet')} "
              f"← {(a.get('ek_baslangic_bilgi') or {}).get('yol')}")
    return 0


def _json_params(yol):
    """JSON dosyası → {ad: değer}; {'params': {...}} biçimi de kabul (dondurulmus.json / R hyp özeti)."""
    try:
        j = json.loads(Path(yol).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise UzayHatasi(f"{yol} okunamadı: {e}")
    j = j.get("params", j) if isinstance(j, dict) else j
    if not isinstance(j, dict):
        raise UzayHatasi(f"{yol}: sözlük değil")
    return j


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    a = sp.add_parser("ara")
    a.add_argument("--kip", required=True, choices=["gercek", "sahte"])
    a.add_argument("--calisma", required=True)
    a.add_argument("--n-b2", type=int, required=True, help="N_B2 (= N_dev; mühürde yazılır)")
    a.add_argument("--T", type=float, required=True, help="süre bütçesi sn (T_94 vb., ölçülmüş medyan)")
    a.add_argument("--kalibrasyon", required=True)
    a.add_argument("--veri", default="cifar100", choices=sorted(BD.VERI_BOYUT))
    a.add_argument("--tohum", type=int, default=TPE_TOHUM)
    a.add_argument("--gpu-sa-hedef", type=float, default=None, help="cömertlik: B2 GPU-saati ≥ geliştirme GPU-saati")
    a.add_argument("--gpu-sa-tavan", type=float, default=None, help="B2-hedef (Tiny) azaltılmış bütçe tavanı")
    a.add_argument("--varyant-yolu", default=VARSAYILAN_VARYANT)
    a.add_argument("--kalibrasyon-yenilendi", action="store_true")
    a.add_argument("--max-basarisiz", type=int, default=10)
    a.add_argument("--zaman-siniri-dk", type=float, default=30)
    a.add_argument("--sonuc-kok", default=None)
    a.add_argument("--ek-baslangic", default=None,
                   help="dondurulmus.json (T_94 araması): B0'dan sonra 2. başlangıç denemesi (ON-KAYIT §2.3 KARAR c; ½T/2T)")
    a.add_argument("--head-lr-m-yildiz", type=float, default=None,
                   help="m* (R'nin CIFAR-100 head-lr çarpanı) → u = max(10, 2·m*, m_max_test) (ON-KAYIT §2.3; ŞEF 2026-10-19b)")
    a.add_argument("--head-lr-m-max-test", type=float, default=None,
                   help="K4'te CIFAR-100'de bütün seed'lerde ıraksamasız sınanan en büyük m")
    a.add_argument("--hedef-genislet", default=None,
                   help="JSON {ad: θ} (ya da {'params': {...}}): R'nin bu veride üreteceği değerler → uzay mekanik genişler")
    u = sp.add_parser("uzay", help="uzayı ve özetini yazdır (mühür/kapsama denetimi; GPU yok)")
    u.add_argument("--head-lr-m-yildiz", type=float, default=None)
    u.add_argument("--head-lr-m-max-test", type=float, default=None)
    u.add_argument("--hedef-genislet", default=None)
    u.add_argument("--kapsama", default=None, help="JSON {ad: değer}: bu değerlerin uzayda olup olmadığı (boş liste = kapsıyor)")
    d = sp.add_parser("durum")
    d.add_argument("--calisma", required=True)
    d.add_argument("--sonuc-kok", default=None)
    b = sp.add_parser("butce")
    b.add_argument("--n-b2", type=int, required=True)
    pp = sp.add_parser("pareto-pay")
    pp.add_argument("--n-b2", type=int, required=True)
    pp.add_argument("--dev-sureler", required=True, help="JSON liste (sn) — geliştirme koşumlarının egitim_sure_sn'leri")
    pp.add_argument("--G", type=float, nargs="+", required=True, help="bütçe ızgarası sn (ör. ½·T_94 T_94 2·T_94)")
    pp.add_argument("--yuvarlama", default="tavan", choices=["tavan", "hamilton"])
    pp.add_argument("--taban", type=int, default=MIN_N_B2,
                    help=f"0 < pay < taban olan G'de pay=taban; dev_sayim=0 → aktarim (varsayılan {MIN_N_B2}; 0 = eski davranış)")
    x = p.parse_args(argv)
    if x.komut == "butce":
        n = deneme_sayisi(x.n_b2)
        print(json.dumps({"n_b2": x.n_b2, "deneme": n, "arama_degerlendirme": 2 * n, "dogrulama": N_DOGRULAMA,
                          "toplam": 2 * n + N_DOGRULAMA}, ensure_ascii=False))
        return 0
    if x.komut == "pareto-pay":
        s = json.loads(Path(x.dev_sureler).read_text(encoding="utf-8"))
        print(json.dumps(pareto_pay(x.n_b2, s, x.G, x.yuvarlama, x.taban), ensure_ascii=False, indent=2))
        return 0
    if x.komut == "durum":
        return durum_yaz(x.calisma, x.sonuc_kok)
    try:
        hg = _json_params(x.hedef_genislet) if x.hedef_genislet else None
        if x.komut == "uzay":
            uz = uzay_kur(x.head_lr_m_yildiz, x.head_lr_m_max_test, hg)
            out = {"uzay": [list(t) for t in uz], "uzay_ozeti": uzay_ozeti(uz),
                   "uzay_parametreleri": uzay_parametreleri_temiz(x.head_lr_m_yildiz, x.head_lr_m_max_test, hg),
                   "varsayilan_mi": uz is UZAY}
            if x.kapsama:
                out["kapsanmayan"] = uzay_kapsama(uz, _json_params(x.kapsama))
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if not out.get("kapsanmayan") else 1
        s = Surucu(x.calisma, x.n_b2, x.T, x.kalibrasyon, x.kip, x.veri, x.tohum, x.sonuc_kok,
                   gpu_sa_hedef=x.gpu_sa_hedef, gpu_sa_tavan=x.gpu_sa_tavan, varyant_yolu=x.varyant_yolu,
                   kalibrasyon_yenilendi=x.kalibrasyon_yenilendi, max_basarisiz=x.max_basarisiz,
                   zaman_siniri_dk=x.zaman_siniri_dk, ek_baslangic=x.ek_baslangic,
                   head_lr_m_yildiz=x.head_lr_m_yildiz, head_lr_m_max_test=x.head_lr_m_max_test, hedef_genislet=hg)
    except UzayHatasi as e:
        print(f"[b2_tpe] DURDU rc=2: uzay: {e}", file=sys.stderr)
        return 2
    except Durdur as e:
        print(f"[b2_tpe] DURDU rc={e.rc}: {e.neden}", file=sys.stderr)
        return e.rc
    rc = s.calis()
    s.kapat()
    print(f"[b2_tpe] {x.calisma} rc={rc} {json.dumps(s.butce_ozeti(), ensure_ascii=False)}")
    return rc


if __name__ == "__main__":
    sys.exit(main())

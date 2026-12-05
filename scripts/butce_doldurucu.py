# -*- coding: utf-8 -*-
"""
butce_doldurucu.py — Φ_T ORTAK bütçe doldurucusu (ON-KAYIT-TASLAK §3.1, §4). B1, B2, R ve kartlar AYNI fonksiyonu kullanır.

    E = (T − t_sabit) / t_epoch(konfig, N)

  T        : süre bütçesi (sn; ör. T_94 = B0_ab94'ün geçerli koşumlarının MEDYAN egitim_sure_sn'si)
  t_sabit  : epoch sayısından bağımsız zamanlanan süre = whitening init + final TTA (rakibin CUDA-event bölgeleri)
  t_epoch  : t_adim(genişlik, batch) × adım/epoch(N, batch);  adım/epoch = N // batch  (airbench eğitim yükleyicisi drop_last)

Model (doğrusal, rakibin zamanlanan bölgesi):  S(konfig, adım) = t_sabit(genişlik, tta, n_deger) + t_adim(genişlik, batch) · adım.
Neden adım başına: t_adim N'den bağımsızdır (aynı batch şekli); N yalnız adım/epoch'u değiştirir → aynı tablo farklı veri
boyutlarına ölçeklenir. t_sabit'in TTA parçası n_deger ile ölçeklenir → tablo n_deger başına kayıt tutar (ekstrapolasyon YOK).

Kalibrasyon tablosu (JSON; K3'te ÖLÇÜLEREK doldurulur — `uydur` alt komutu koşum dizinlerinden en küçük kareler):
  {"sema_surumu": 1, "durum": "OLCULMUS" | "SAHTE", "aciklama": "...", "makine": "...", "olcum_tarihi": "...",
   "cutout_ayri": false,                       # true → adım kaydı cutout açık/kapalı ayrı (K3 dumanında fark ≥%1 ise)
   "adim":  [{"genislik_carpani": 1.0, "batch_size": 1024, ["cutout_acik": false,] "t_adim_sn": ..., "n_olcum": ..,
              "kaynak": "..."}],
   "sabit": [{"genislik_carpani": 1.0, "tta_level": 2, "n_deger": 5000, "t_sabit_sn": ..., "n_olcum": .., "kaynak": "..."}],
   "olcumler": [...ham ölçümler (uydur çıktısı)...], "artik": {...uydurma artıkları...}}
"SAHTE" tablo yalnız CPU testleri ve sahte amaç fonksiyonu içindir; gerçek kip (b2_tpe.py --kip gercek, R/B1 koşumu) REDDEDER.

±%5 geçerlilik (§2.3, §4): bir kolun/denemenin ölçülen MEDYAN süresi [0.95·T, 1.05·T] içinde değilse geçersiz → yeniden kalibrasyon.

ORTAK SÜRE TANIMI (bağlayıcı; B0/kartlar/R/B2 = scripts/rakip_kos.py, B1 = scripts/b1_kos.py). T, t_sabit, t_adim ve metrics
`egitim_sure_sn` AYNI ölçüdür; T_k = B0_ab94 geçerli (sure_gecerli=1) koşumlarının MEDYAN egitim_sure_sn'si.
  saat     : CUDA event (torch.cuda.Event, bölge başına kaydedilip toplanır). CPU yolu perf_counter → sure_gecerli=0 (bütçeye girmez).
  KAPSANAN : ölçülen koşumun bütün eğitim GPU işi = t_sabit (adım sayısından bağımsız) + t_adim · adım.
             airbench: whitening init (ilk 5000 eğitim görüntüsü) + epoch döngüleri (yükleyici/GPU augmentation, ileri/geri/SGD,
             lookahead) + final TTA değerlendirmesi (tta_level) → t_sabit = whitening init + final TTA.
             B1: eğitim adımları (cihazda shuffle, GPU augmentation, ileri/geri/SGD, her kontrol_her adımda bütçe-denetim senkronu)
             + final değerlendirme (TTA yok; whitening yok) → t_sabit = t_eval.
  HARİÇ    : ısınma (--isinma: derleme/cudnn.benchmark; B1'de ek olarak kalibrasyon adımları), model/optimizatör kurulumu, veri
             yükleme ve GPU'ya taşıma, epoch-içi (TTA'sız) ara değerlendirme, tahmin/metrik/FLOP hesabı, dosya yazımı.
  Φ_T      : birim sayısı = doldur(T, t_sabit, t_birim) = (T − t_sabit)/t_birim — İKİ kol da bu çekirdeği çağırır.
             airbench: birim = epoch (epoch_doldur; kesirli train_epochs), rakip adıma ⌈ape·E⌉ ile çevirir → beklenen süre ∈ [T, T+t_adim).
             B1: birim = adım (adim_doldur = ⌊·⌋, ön kayıt §2.2; b1_egitim.planla_adim bunu çağırır) + T − t_eval'de sert kesme
             (her kontrol_her adımda denetim) → beklenen süre ∈ (T−t_adim, T]. Fark ≤ 1 adım (t_adim ≪ %5·T); geçerlilik her kolda
             aynı: gecerlilik() (medyan egitim_sure_sn ∈ [0.95T, 1.05T]). Denklik birim testi: test_b1.py
             J4_SabitSaniyePlan.test_planla_adim_ortak_doldurucu_ile_ayni.
  t kaynağı: airbench/B2/R/kartlar → K3 kalibrasyon tablosu (çevrimdışı, en küçük kareler, aynı saat/kapsam); B1 → koşum içi
             kalibrasyon (ısınmadan sonra --kalibrasyon-adim adım + bir değerlendirme; aynı saat/kapsam). Formül ve kapsam aynı;
             yalnız t parametrelerinin ölçüldüğü an farklı.

Komutlar (GPU'suz; torch import edilmez):
  python scripts/butce_doldurucu.py hesapla --T 60 --kalibrasyon <tablo.json> --genislik 1 --batch 1024 --tta 2 \
         --n-egitim 45000 --n-deger 5000
  python scripts/butce_doldurucu.py uydur --kok WS --desen '^KAL_' --cikti sonuclar/kalibrasyon/butce_kalibrasyon.json
  python scripts/butce_doldurucu.py uydur ... --maks-sure 157.3      # yalnız egitim_sure_sn ≤ 157.3 s koşumlar (kullanım
         bölgesi 1.5·2·T_94 sınırı; K3-KAL-TESHIS seçenek i). Varsayılan: filtre YOK (eski davranış). Filtre tabloya
         "filtre" alanı olarak yazılır (yalnız verilince).
  python scripts/butce_doldurucu.py uygunluk --kok WS --desen '^KAL2_' [--cikti sonuclar/kalibrasyon/hucre_uygunluk.json]
  python scripts/butce_doldurucu.py uydur ... --uygunluk-desen '^KAL2_'   # uygunluk tabloya gömülür; uygun olmayan hücre uydurulmaz
  python scripts/butce_doldurucu.py denetle --T 60 --sureler 59.2 60.8 61.0
BELLEK-UYGUNLUK (ON-KAYIT §3.1-Φ, K3-KAL-TESHIS §D): tabloda 'uygunluk' varsa tüketiciler (b2_tpe, b2_aktarim, hesapla = R/kartlar)
  önce KalibrasyonTablosu.geri_cekil(veri, w, B) uygular; epoch_doldur(..., veri=...) uygun olmayan hücreyi REDDEDER.
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
TOLERANS = 0.05                       # ±%5 (ön kayıt)
TABAN_GENISLIK = {"block1": 64, "block2": 256, "block3": 256}   # airbench94 reçetesi (genişlik çarpanı 1)
SAHTE_ORNEK = WS / "scripts" / "sablonlar" / "butce_kalibrasyon.SAHTE.json"
VERI_BOYUT = {  # (n_egitim = train_split, n_deger = val) — data/data_manifest.md (2026-10-13)
    "cifar100": (45000, 5000),
    "cifar10": (45000, 5000),
    "tinyimagenet32": (90000, 10000),
    "imagenet32_100": (121689, 5000),
}


class KalibrasyonHatasi(ValueError):
    pass


class ButceHatasi(ValueError):
    pass


class UygunlukHatasi(KalibrasyonHatasi):
    """Bellek-uygun OLMAYAN hücre doldurulmak istendi (geri çekilme uygulanmamış) ya da geri çekilecek uygun hücre yok."""
    pass


def _esit(a, b):
    return abs(float(a) - float(b)) < 1e-9


def genislikler(carpan):
    """Genişlik çarpanı → airbench94 net.widths (üçü birden; tam sayıya yuvarlanır)."""
    w = {k: int(round(v * float(carpan))) for k, v in TABAN_GENISLIK.items()}
    if any(v <= 0 for v in w.values()):
        raise ButceHatasi(f"geçersiz genişlik çarpanı {carpan}")
    return w


def adim_per_epoch(n_egitim, batch_size):
    a = int(n_egitim) // int(batch_size)
    if a <= 0:
        raise ButceHatasi(f"n_egitim={n_egitim} < batch={batch_size}")
    return a


def doldur(T, t_sabit, t_birim):
    """ÇEKİRDEK Φ_T: bütçeyi dolduran birim sayısı (T − t_sabit)/t_birim (kesirli). Birim epoch ise epoch, adım ise adım."""
    T, t_sabit, t_birim = float(T), float(t_sabit), float(t_birim)
    if not (math.isfinite(T) and math.isfinite(t_sabit) and math.isfinite(t_birim)):
        raise ButceHatasi("sonlu olmayan girdi")
    if t_birim <= 0:
        raise ButceHatasi(f"t_birim={t_birim} ≤ 0")
    if T <= t_sabit:
        raise ButceHatasi(f"bütçe yetersiz: T={T:.3f} ≤ t_sabit={t_sabit:.3f}")
    return (T - t_sabit) / t_birim


def adim_doldur(T, t_sabit, t_adim):
    """B1 biçimi (ön kayıt §2.2): N = ⌊(T − t_eval)/t̂⌋ adım. Aynı çekirdek. B1 (varyantlar/b1/b1_egitim.planla_adim) bunu
    çağırır; N<1 reddini orası ekler."""
    return int(math.floor(doldur(T, t_sabit, t_adim)))


class KalibrasyonTablosu:
    def __init__(self, veri, yol=None):
        self.veri = veri
        self.yol = Path(yol) if yol else None
        self._dogrula()

    @classmethod
    def yukle(cls, yol):
        yol = Path(yol)
        try:
            veri = json.loads(yol.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise KalibrasyonHatasi(f"kalibrasyon tablosu okunamadı: {yol}: {e}")
        return cls(veri, yol)

    @property
    def durum(self):
        return self.veri.get("durum")

    @property
    def sahte(self):
        return self.durum != "OLCULMUS"

    @property
    def cutout_ayri(self):
        return bool(self.veri.get("cutout_ayri", False))

    def sha256(self):
        b = json.dumps(self.veri, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(b).hexdigest()

    def _dogrula(self):
        v = self.veri
        if not isinstance(v, dict) or v.get("sema_surumu") != 1:
            raise KalibrasyonHatasi("sema_surumu 1 olmalı")
        if v.get("durum") not in ("OLCULMUS", "SAHTE"):
            raise KalibrasyonHatasi("durum OLCULMUS ya da SAHTE olmalı")
        for ad, alan, zorunlu in (("adim", "t_adim_sn", ("genislik_carpani", "batch_size")),
                                  ("sabit", "t_sabit_sn", ("genislik_carpani", "tta_level", "n_deger"))):
            if not isinstance(v.get(ad), list) or not v[ad]:
                raise KalibrasyonHatasi(f"'{ad}' boş olmayan liste olmalı")
            gorulen = set()
            for g in v[ad]:
                for z in zorunlu + (alan,):
                    if z not in g:
                        raise KalibrasyonHatasi(f"'{ad}' kaydında '{z}' yok: {g}")
                x = float(g[alan])
                if not (math.isfinite(x) and x > 0 if ad == "adim" else math.isfinite(x) and x >= 0):
                    raise KalibrasyonHatasi(f"'{ad}' kaydında geçersiz {alan}={x}")
                anahtar = tuple(round(float(g[z]), 9) for z in zorunlu) + (
                    (bool(g.get("cutout_acik", False)),) if ad == "adim" and self.cutout_ayri else ())
                if anahtar in gorulen:
                    raise KalibrasyonHatasi(f"'{ad}' yinelenen anahtar {anahtar}")
                gorulen.add(anahtar)
            if ad == "adim" and self.cutout_ayri and any("cutout_acik" not in g for g in v[ad]):
                raise KalibrasyonHatasi("cutout_ayri=true iken her adım kaydı cutout_acik içermeli")
        if "uygunluk" in v:
            u = v["uygunluk"]
            if not isinstance(u, dict) or not isinstance(u.get("hucreler"), list):
                raise KalibrasyonHatasi("'uygunluk' sözlük olmalı ve 'hucreler' listesi içermeli")
            gorulen = set()
            for h in u["hucreler"]:
                for z in ("veri", "genislik_carpani", "batch_size", "uygun"):
                    if z not in h:
                        raise KalibrasyonHatasi(f"uygunluk hücresinde '{z}' yok: {h}")
                if h["uygun"] not in (True, False, None):
                    raise KalibrasyonHatasi(f"uygunluk 'uygun' True/False/None olmalı: {h}")
                k = (h["veri"], round(float(h["genislik_carpani"]), 9), int(h["batch_size"]))
                if k in gorulen:
                    raise KalibrasyonHatasi(f"uygunluk yinelenen hücre {k}")
                gorulen.add(k)

    # ---- bellek-uygunluk (ON-KAYIT §3.1-Φ; rakip/K3-KAL-TESHIS.md §D) ----
    @property
    def uygunluk_var(self):
        return "uygunluk" in self.veri

    def uygun(self, veri, genislik_carpani, batch_size):
        """Tabloda uygunluk YOKSA True (eski davranış). Varsa: hücre ölçülüp uygun bulunduysa True; uygun değilse ya da
        ÖLÇÜLMEDİYSE False (muhafazakâr: ölçülmemiş hücre doldurulmaz)."""
        if not self.uygunluk_var:
            return True
        return uygun_mu(self.veri["uygunluk"], veri, genislik_carpani, batch_size)

    def geri_cekil(self, veri, genislik_carpani, batch_size):
        """Önceden kayıtlı geri çekilme → (w', B', neden|None). Uygunluk yoksa girdi aynen döner."""
        if not self.uygunluk_var:
            return float(genislik_carpani), int(batch_size), None
        return geri_cekil(self.veri["uygunluk"], veri, genislik_carpani, batch_size)

    def t_adim(self, genislik_carpani, batch_size, cutout=0):
        for g in self.veri["adim"]:
            if _esit(g["genislik_carpani"], genislik_carpani) and int(g["batch_size"]) == int(batch_size):
                if self.cutout_ayri and bool(g["cutout_acik"]) != (float(cutout) > 0):
                    continue
                return float(g["t_adim_sn"])
        raise KalibrasyonHatasi(f"kalibrasyon eksik: adım kaydı yok (genislik={genislik_carpani}, batch={batch_size}"
                                f"{', cutout_acik=' + str(float(cutout) > 0) if self.cutout_ayri else ''}) — K3'te ölçülmeli")

    def t_sabit(self, genislik_carpani, tta_level, n_deger):
        for g in self.veri["sabit"]:
            if (_esit(g["genislik_carpani"], genislik_carpani) and int(g["tta_level"]) == int(tta_level)
                    and int(g["n_deger"]) == int(n_deger)):
                return float(g["t_sabit_sn"])
        raise KalibrasyonHatasi(f"kalibrasyon eksik: sabit kaydı yok (genislik={genislik_carpani}, tta={tta_level}, "
                                f"n_deger={n_deger}) — K3'te ölçülmeli (ekstrapolasyon yapılmaz)")


def epoch_doldur(T, tablo, genislik_carpani, batch_size, tta_level, n_egitim, n_deger, cutout=0, veri=None):
    """Konfigürasyon için T'yi dolduran epoch (kesirli; airbench `train_epochs`). Dönüş: ayrıntı sözlüğü.
    veri verilir VE tabloda 'uygunluk' varsa: bellek-uygun olmayan hücre → UygunlukHatasi (çağıran önce geri_cekil uygular).
    veri=None → eski davranış (uygunluk denetlenmez)."""
    if veri is not None and not tablo.uygun(veri, genislik_carpani, batch_size):
        raise UygunlukHatasi(f"hücre bellek-uygun değil ya da ölçülmedi: veri={veri} genislik={genislik_carpani} "
                             f"batch={batch_size} — önce KalibrasyonTablosu.geri_cekil (ön-kayıtlı geri çekilme)")
    ts = tablo.t_sabit(genislik_carpani, tta_level, n_deger)
    ta = tablo.t_adim(genislik_carpani, batch_size, cutout)
    ape = adim_per_epoch(n_egitim, batch_size)
    t_epoch = ta * ape
    E = doldur(T, ts, t_epoch)
    adim_toplam = math.ceil(ape * E)  # rakip: total_train_steps = ceil(len(train_loader) * epochs)
    return {"epoch": E, "adim_toplam": adim_toplam, "adim_per_epoch": ape, "t_sabit_sn": ts, "t_adim_sn": ta,
            "t_epoch_sn": t_epoch, "beklenen_sure_sn": ts + ta * adim_toplam, "T": float(T),
            "kalibrasyon_durum": tablo.durum}


def gecerlilik(sureler, T, tol=TOLERANS):
    """±%5 denetimi: ölçülen MEDYAN süre [ (1−tol)T, (1+tol)T ] içinde mi. Boş liste → gecerli=None (denetlenemedi)."""
    s = sorted(float(x) for x in sureler if x is not None and math.isfinite(float(x)))
    T = float(T)
    alt, ust = (1 - tol) * T, (1 + tol) * T
    if not s:
        return {"n": 0, "medyan": None, "oran": None, "alt": alt, "ust": ust, "gecerli": None}
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {"n": n, "medyan": med, "oran": med / T, "alt": alt, "ust": ust, "gecerli": bool(alt <= med <= ust)}


# ───────────── bellek-uygunluk kuralı (ON-KAYIT §3.1-Φ; rakip/K3-KAL-TESHIS.md §D; sonuclar/k3-kal-teshis.md) ─────────────
# Bir (veri, genişlik, batch) hücresi kalibrasyon koşumlarında aşağıdakilerden BİRİNİ sağlarsa UYGUN DEĞİL → bütün kollar (B2 TPE,
# B2-aktarım, R, kartlar) için uzaydan çıkar; öneren kol ön-kayıtlı geri çekilmeyi uygular (geri_cekil). Eşikler KAL2'den ÖNCE sabit.
UYGUNLUK_ESIK = {
    "tek_cift_oran": 1.10,   # (a) tek/çift epoch ms/adım medyan oranı > → WDDM taşması imzası (normal hücreler ≤ 1.02)
    "ornek_basi_kat": 1.5,   # (b) örnek-başı adım süresi > kat × aynı genişliğin (her iki veri) en küçük örnek-başı süresi (normal ≤ 1.34)
    "ayrilan_oran": 0.92,    # (c) gpu_bellek_ayrilan_tepe_mb ≥ oran × gpu_toplam_mb
}
GENISLIK_SIRASI = (0.75, 1.0, 1.5, 2.0)
# Teşhisle (koşum ÖNCESİ kararla) KAL2'ye hiç alınmayan hücreler: (veri, w, B) → neden. Daha büyük veride kalıtılır (aşağıda).
DISLANAN_VARSAYILAN = {("cifar100", 2.0, 2048): "K3-KAL-TESHIS T10: --isinma-birak ile bile 1254 ms/adım > 822 eşik, ayrılan "
                                                  "tepe 6196/6141 MB (sonuclar/k3-kal-teshis.md) — şef kararı 2026-10-19"}
_SATIR_RX = re.compile(r"^\|\s*(\S*)\s*\|\s*(\S+)\s*\|.*\|\s*([\d.]+)\s*\|\s*$")


def epoch_sureleri(stdout_metni):
    """rakip_kos stdout'u (rakibin tablo logu) → ölçülen koşumun epoch başına süresi (s); ısınma tablosu ve 'eval' satırı hariç.
    Kaynak: son sütun = kümülatif CUDA-event süresi (epoch-içi değerlendirme hariç)."""
    bolum, onceki, out = "warm", 0.0, []
    for ln in stdout_metni.splitlines():
        if ln.startswith("-----"):
            bolum = "olc" if bolum == "warm" else "son"
            continue
        m = _SATIR_RX.match(ln)
        if not m or bolum != "olc" or m.group(2) == "eval":
            continue
        t = float(m.group(3))
        out.append(t - onceki)
        onceki = t
    return out


def _medyan(x):
    s = sorted(x)
    n = len(s)
    return None if not n else (s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def epoch_ms_adim(ep_sureleri, n_egitim, batch_size, adim=None):
    """Epoch süreleri → epoch başına ms/adım (son epoch kesirli olabilir: adim verilirse son epoch'un adımı ondan)."""
    ape = adim_per_epoch(n_egitim, batch_size)
    out = []
    for i, s in enumerate(ep_sureleri):
        a = ape
        if adim and i == len(ep_sureleri) - 1:
            a = int(adim) - ape * (len(ep_sureleri) - 1)
        if a > 0:
            out.append(1000.0 * s / a)
    return out


def tek_cift_orani(ms):
    """Tek epoch'ların (1,3,..) medyan ms/adım'ı ÷ çift epoch'ların (2,4,..; 0 = whitening dahil, hariç). <3 epoch → None."""
    tek = [x for i, x in enumerate(ms) if i % 2 == 1]
    cift = [x for i, x in enumerate(ms) if i % 2 == 0 and i > 0]
    return (_medyan(tek) / _medyan(cift)) if (tek and cift) else None


def uygunluk_olcumleri(runs_kok, desen):
    """WS/runs/*: .done rc=0, varyant ~ desen → hücre ölçümleri (sure_gecerli şartı YOK: bellek imzası termalden bağımsız)."""
    rx = re.compile(desen)
    out = []
    for d in sorted(Path(runs_kok).iterdir()):
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            done = json.loads((d / ".done").read_text(encoding="utf-8"))
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            log = (d / "stdout.log").read_text(encoding="utf-8", errors="replace")
        except (OSError, json.JSONDecodeError, NotADirectoryError):
            continue
        if not rx.search(str(cfg.get("varyant", ""))) or done.get("rc") != 0 or any(k.startswith("test_") for k in m):
            continue
        h = meta["hyp_etkin"]
        w = h["net"]["widths"]["block3"] / TABAN_GENISLIK["block3"]
        B = int(h["opt"]["batch_size"])
        ms = epoch_ms_adim(epoch_sureleri(log), int(m["n_egitim"]), B, m.get("adim"))
        ay, top = m.get("gpu_bellek_ayrilan_tepe_mb"), m.get("gpu_toplam_mb")
        out.append({"veri": (meta.get("veri") or {}).get("veri"), "genislik_carpani": w, "batch_size": B,
                    "n_egitim": int(m["n_egitim"]), "ep_ms": ms, "tek_cift": tek_cift_orani(ms),
                    "ms_adim": _medyan(ms[1:] or ms), "ayrilan_oran": (ay / top) if (ay and top) else None,
                    "isinma_birak": bool(meta.get("isinma_birak")), "kaynak": d.name})
    return out


def uygunluk_tablosu(olcumler, esik=None, dislanan=None):
    """Mekanik kural → {'esik','dislanan','hucreler':[{veri,genislik_carpani,batch_size,uygun,neden,olcum}], 'kural'}.
    uygun=None: ölçülmedi (tüketici UYGUN SAYMAZ). Kalıtım: daha küçük n_egitim'li bir veride UYGUN DEĞİL olan (w,B) hücresi,
    ölçülmemişse daha büyük veride de uygun değildir (veri tensörleri büyüdükçe bellek artar)."""
    esik = dict(UYGUNLUK_ESIK, **(esik or {}))
    dislanan = dict(DISLANAN_VARSAYILAN if dislanan is None else dislanan)
    hucre = {}
    for o in olcumler:
        if o.get("veri") is None or not o.get("ms_adim"):
            continue
        hucre.setdefault((o["veri"], float(o["genislik_carpani"]), int(o["batch_size"])), []).append(o)
    ornek = {k: _medyan([o["ms_adim"] for o in v]) / k[2] for k, v in hucre.items()}
    ref = {}
    for (veri, w, B), x in ornek.items():
        ref[w] = min(ref.get(w, x), x)
    n_veri = {o["veri"]: o["n_egitim"] for v in hucre.values() for o in v}
    n_veri.update({k: v[0] for k, v in VERI_BOYUT.items() if k not in n_veri})
    out = {}
    for k, v in hucre.items():
        veri, w, B = k
        neden = []
        oran = [o["tek_cift"] for o in v if o["tek_cift"] is not None]
        ay = [o["ayrilan_oran"] for o in v if o["ayrilan_oran"] is not None]
        if oran and max(oran) > esik["tek_cift_oran"]:
            neden.append(f"(a) tek/çift {max(oran):.2f} > {esik['tek_cift_oran']}")
        kat = ornek[k] / ref[w]
        if kat > esik["ornek_basi_kat"]:
            neden.append(f"(b) örnek-başı {kat:.2f}× en hızlı w={w:g} hücresi > {esik['ornek_basi_kat']}")
        if not ay:
            neden.append("(c) ayrılan bellek ölçümü YOK (KAL2 öncesi koşum?) — değerlendirilemedi")
        elif max(ay) >= esik["ayrilan_oran"]:
            neden.append(f"(c) ayrılan tepe {max(ay):.3f}·kart ≥ {esik['ayrilan_oran']}")
        out[k] = {"veri": veri, "genislik_carpani": w, "batch_size": B, "uygun": not neden, "neden": neden,
                  "olcum": {"n": len(v), "tek_cift_maks": max(oran) if oran else None, "ornek_basi_kat": round(kat, 4),
                            "ms_adim_medyan": _medyan([o["ms_adim"] for o in v]), "ayrilan_oran_maks": max(ay) if ay else None,
                            "isinma_birak": all(o["isinma_birak"] for o in v), "kaynak": [o["kaynak"] for o in v]}}
    for (veri, w, B), n in dislanan.items():
        out[(veri, float(w), int(B))] = {"veri": veri, "genislik_carpani": float(w), "batch_size": int(B), "uygun": False,
                                         "neden": [f"dışlandı: {n}"], "olcum": None}
    # kalıtım (küçük veride uygun değil → büyük veride ölçülmemişse uygun değil)
    for (veri, w, B), h in list(out.items()):
        if h["uygun"] is not False:
            continue
        for v2, n2 in n_veri.items():
            if n2 > n_veri.get(veri, 0) and (v2, w, B) not in out:
                out[(v2, w, B)] = {"veri": v2, "genislik_carpani": w, "batch_size": B, "uygun": False,
                                   "neden": [f"kalıtım: {veri} (n={n_veri.get(veri)}) hücresi uygun değil; {v2} daha büyük"],
                                   "olcum": None}
    return {"esik": esik, "dislanan": [{"veri": a, "genislik_carpani": b, "batch_size": c, "neden": n}
                                       for (a, b, c), n in sorted(dislanan.items())],
            "kural": "ON-KAYIT §3.1-Φ bellek-uygunluk: (a) tek/çift > 1.10 VEYA (b) örnek-başı > 1.5× aynı w'nin en hızlı hücresi "
                     "VEYA (c) ayrılan tepe ≥ 0.92·kart → uygun değil; ölçülmemiş = uygun sayılmaz; geri çekilme: aynı B'de alt "
                     "genişlik, yoksa B=1024'te w ve altı",
            "hucreler": [out[k] for k in sorted(out, key=lambda x: (x[0], x[1], x[2]))]}


def uygun_mu(uygunluk, veri, genislik_carpani, batch_size):
    for h in uygunluk["hucreler"]:
        if h["veri"] == veri and _esit(h["genislik_carpani"], genislik_carpani) and int(h["batch_size"]) == int(batch_size):
            return h["uygun"] is True
    return False   # ölçülmedi → uygun sayılmaz


def geri_cekil(uygunluk, veri, genislik_carpani, batch_size):
    """ÖN-KAYITLI geri çekilme: hücre uygunsa aynen; değilse (1) aynı B'de bir alt genişlik (azalan sırayla ilk uygun),
    (2) yoksa B=1024'te w ve altı (azalan). Hiçbiri yoksa UygunlukHatasi. Dönüş (w', B', neden|None)."""
    w, B = float(genislik_carpani), int(batch_size)
    if uygun_mu(uygunluk, veri, w, B):
        return w, B, None
    alt = [x for x in sorted(GENISLIK_SIRASI, reverse=True) if x < w - 1e-9]
    for x in alt:
        if uygun_mu(uygunluk, veri, x, B):
            return x, B, f"geri çekilme (1): ({veri}, w={w:g}, B={B}) uygun değil → aynı B'de w={x:g}"
    for x in [y for y in sorted(GENISLIK_SIRASI, reverse=True) if y <= w + 1e-9]:
        if uygun_mu(uygunluk, veri, x, 1024):
            return x, 1024, f"geri çekilme (2): ({veri}, w={w:g}, B={B}) ve aynı B'de alt genişlik uygun değil → w={x:g}, B=1024"
    raise UygunlukHatasi(f"geri çekilecek uygun hücre yok: veri={veri} w={w:g} B={B}")


def uygunluk_md(uygunluk):
    L = ["| veri | w | B | uygun | tek/çift maks | örnek-başı kat | ayrılan/kart | n | neden |", "|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, s="{:.3f}": "–" if x is None else s.format(x)  # noqa: E731
    for h in uygunluk["hucreler"]:
        o = h.get("olcum") or {}
        L.append(f"| {h['veri']} | {h['genislik_carpani']:g} | {h['batch_size']} | "
                 f"{'EVET' if h['uygun'] else ('HAYIR' if h['uygun'] is False else 'ölçülmedi')} | {f(o.get('tek_cift_maks'), '{:.2f}')} | "
                 f"{f(o.get('ornek_basi_kat'), '{:.2f}')} | {f(o.get('ayrilan_oran_maks'))} | {o.get('n', '–')} | "
                 f"{'; '.join(h['neden']) or '–'} |")
    return "\n".join(L)


# ───────────── kalibrasyon uydurma (K3 ölçümlerinden) ─────────────
def kalibrasyon_uydur(olcumler, cutout_ayri=False, makine="", aciklama=""):
    """olcumler: [{"genislik_carpani","batch_size","tta_level","n_deger","adim","sure"[,"cutout"],"kaynak"}...]
    Ortak en küçük kareler: sure = t_sabit[w,tta,nd] + t_adim[w,B(,c)] · adim. Tanımlanamayan sütun → KalibrasyonHatasi
    (ör. bir (w,B) yalnız tek bir t_sabit anahtarıyla ve tek adım sayısıyla ölçülmüşse ayrışmaz)."""
    import numpy as np
    if not olcumler:
        raise KalibrasyonHatasi("ölçüm yok")
    s_anah, a_anah = [], []
    for o in olcumler:
        sk = (float(o["genislik_carpani"]), int(o["tta_level"]), int(o["n_deger"]))
        ak = (float(o["genislik_carpani"]), int(o["batch_size"])) + ((float(o.get("cutout", 0)) > 0,) if cutout_ayri else ())
        if sk not in s_anah:
            s_anah.append(sk)
        if ak not in a_anah:
            a_anah.append(ak)
    X = np.zeros((len(olcumler), len(s_anah) + len(a_anah)))
    y = np.zeros(len(olcumler))
    for i, o in enumerate(olcumler):
        sk = (float(o["genislik_carpani"]), int(o["tta_level"]), int(o["n_deger"]))
        ak = (float(o["genislik_carpani"]), int(o["batch_size"])) + ((float(o.get("cutout", 0)) > 0,) if cutout_ayri else ())
        X[i, s_anah.index(sk)] = 1.0
        X[i, len(s_anah) + a_anah.index(ak)] = float(o["adim"])
        y[i] = float(o["sure"])
    rank = np.linalg.matrix_rank(X)
    if rank < X.shape[1]:
        raise KalibrasyonHatasi(f"tanımlanamayan model: rank {rank} < {X.shape[1]} sütun. Her genişlik için en az bir "
                                f"(batch, tta) çiftini iki farklı epoch sayısıyla ölç; diğer batch/tta'ları bu çiftle bağla.")
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    tahmin = X @ b
    artik = (y - tahmin) / y
    say = lambda kol: int((X[:, kol] != 0).sum())  # noqa: E731
    tablo = {"sema_surumu": 1, "durum": "OLCULMUS", "aciklama": aciklama, "makine": makine,
             "cutout_ayri": bool(cutout_ayri),
             "adim": [dict({"genislik_carpani": k[0], "batch_size": k[1], "t_adim_sn": float(b[len(s_anah) + j]),
                            "n_olcum": say(len(s_anah) + j), "kaynak": "kalibrasyon_uydur (en küçük kareler)"},
                           **({"cutout_acik": k[2]} if cutout_ayri else {}))
                      for j, k in enumerate(a_anah)],
             "sabit": [{"genislik_carpani": k[0], "tta_level": k[1], "n_deger": k[2], "t_sabit_sn": float(b[j]),
                        "n_olcum": say(j), "kaynak": "kalibrasyon_uydur (en küçük kareler)"} for j, k in enumerate(s_anah)],
             "olcumler": olcumler,
             "artik": {"bagil_rms": float(np.sqrt(np.mean(artik ** 2))), "bagil_maks": float(np.max(np.abs(artik))),
                       "serbestlik": int(len(y) - X.shape[1])}}
    for g in tablo["sabit"]:
        if g["t_sabit_sn"] < 0:
            raise KalibrasyonHatasi(f"negatif t_sabit uydu: {g} (ölçüm gürültüsü/eksik tasarım)")
    KalibrasyonTablosu(tablo)  # şema denetimi
    return tablo


def olcumleri_oku(runs_kok, desen, maks_sure=None):
    """WS/runs/*: .done rc=0, config.json varyant ~ desen, metrics.sure_gecerli=1 → ölçüm satırları (meta.json'dan hyp).
    maks_sure (sn, isteğe bağlı): egitim_sure_sn > maks_sure olan koşumlar ATLANIR (kullanım bölgesi sınırı; None → filtre yok)."""
    if maks_sure is not None and not (math.isfinite(float(maks_sure)) and float(maks_sure) > 0):
        raise KalibrasyonHatasi(f"maks_sure pozitif sonlu olmalı: {maks_sure}")
    rx = re.compile(desen)
    out = []
    for d in sorted(Path(runs_kok).iterdir()):
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            done = json.loads((d / ".done").read_text(encoding="utf-8"))
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, NotADirectoryError):
            continue
        if not rx.search(str(cfg.get("varyant", ""))) or done.get("rc") != 0 or int(m.get("sure_gecerli", 0)) != 1:
            continue
        if any(k.startswith("test_") for k in m):
            continue  # kalibrasyon yalnız val/duman koşumlarından
        if maks_sure is not None and float(m["egitim_sure_sn"]) > float(maks_sure):
            continue  # kullanım bölgesi dışı (açık filtre)
        h = meta["hyp_etkin"]
        w = h["net"]["widths"]["block3"] / TABAN_GENISLIK["block3"]
        out.append({"genislik_carpani": w, "batch_size": int(h["opt"]["batch_size"]), "tta_level": int(m["tta_level"]),
                    "n_deger": int(m["n_deger"]), "adim": int(m["adim"]), "sure": float(m["egitim_sure_sn"]),
                    "cutout": float(h.get("aug", {}).get("cutout", 0) or 0), "kaynak": d.name,
                    "veri": (meta.get("veri") or {}).get("veri")})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    h = sp.add_parser("hesapla")
    h.add_argument("--T", type=float, required=True)
    h.add_argument("--kalibrasyon", required=True)
    h.add_argument("--genislik", type=float, default=1.0)
    h.add_argument("--batch", type=int, default=1024)
    h.add_argument("--tta", type=int, default=2)
    h.add_argument("--cutout", type=float, default=0)
    h.add_argument("--veri", choices=sorted(VERI_BOYUT), default="cifar100")
    h.add_argument("--geri-cekme-yok", action="store_true",
                   help="tabloda uygunluk varken uygun olmayan hücrede geri çekilme UYGULAMA → UygunlukHatasi (rc=4)")
    h.add_argument("--n-egitim", type=int, default=None)
    h.add_argument("--n-deger", type=int, default=None)
    u = sp.add_parser("uydur")
    u.add_argument("--kok", default=str(WS))
    u.add_argument("--desen", required=True, help="kalibrasyon koşumlarının varyant regex'i")
    u.add_argument("--cutout-ayri", action="store_true")
    u.add_argument("--cikti", required=True)
    u.add_argument("--aciklama", default="")
    u.add_argument("--uygunluk-desen", default=None,
                   help="bellek-uygunluk tablosunu bu desene uyan koşumlardan üret, tabloya 'uygunluk' olarak göm ve UYGUN "
                        "OLMAYAN hücrelerin ölçümlerini uydurmadan çıkar (varsayılan: yok = eski davranış)")
    u.add_argument("--maks-sure", type=float, default=None,
                   help="yalnız egitim_sure_sn ≤ bu değer (sn) olan koşumları kullan (varsayılan: filtre yok)")
    y = sp.add_parser("uygunluk", help="KAL koşumlarından bellek-uygunluk tablosu (markdown; --cikti verilirse JSON)")
    y.add_argument("--kok", default=str(WS))
    y.add_argument("--desen", required=True)
    y.add_argument("--cikti", default=None)
    d = sp.add_parser("denetle")
    d.add_argument("--T", type=float, required=True)
    d.add_argument("--sureler", type=float, nargs="+", required=True)
    d.add_argument("--tol", type=float, default=TOLERANS)
    a = p.parse_args(argv)
    if a.komut == "hesapla":
        tb = KalibrasyonTablosu.yukle(a.kalibrasyon)
        ne, nd = VERI_BOYUT[a.veri]
        w, B, gc_neden = (a.genislik, a.batch, None) if a.geri_cekme_yok else tb.geri_cekil(a.veri, a.genislik, a.batch)
        try:
            r = epoch_doldur(a.T, tb, w, B, a.tta, a.n_egitim or ne, a.n_deger or nd, a.cutout,
                             veri=a.veri if tb.uygunluk_var else None)
        except UygunlukHatasi as e:
            print(f"UYGUNLUK: {e}", file=sys.stderr)
            return 4
        if tb.uygunluk_var:
            r.update({"istenen": {"genislik_carpani": a.genislik, "batch_size": a.batch},
                      "etkin": {"genislik_carpani": w, "batch_size": B}, "geri_cekilme": gc_neden})
        if tb.sahte:
            r["UYARI"] = "SAHTE kalibrasyon tablosu — gerçek koşumda kullanılamaz"
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0
    if a.komut == "uydur":
        import platform
        olc = olcumleri_oku(Path(a.kok) / "runs", a.desen, a.maks_sure)
        uyg, atilan = None, []
        if a.uygunluk_desen:
            uyg = uygunluk_tablosu(uygunluk_olcumleri(Path(a.kok) / "runs", a.uygunluk_desen))
            atilan = [o["kaynak"] for o in olc if not uygun_mu(uyg, o.get("veri"), o["genislik_carpani"], o["batch_size"])]
            olc = [o for o in olc if o["kaynak"] not in atilan]
        tb = kalibrasyon_uydur(olc, a.cutout_ayri, makine=platform.node(), aciklama=a.aciklama)
        if uyg is not None:
            uyg.update({"desen": a.uygunluk_desen, "uydurmadan_atilan": atilan})
            tb["uygunluk"] = uyg
            KalibrasyonTablosu(tb)  # şema denetimi (uygunluk dahil)
        if a.maks_sure is not None:
            tb["filtre"] = {"desen": a.desen, "maks_sure_sn": float(a.maks_sure)}
        Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
        Path(a.cikti).write_text(json.dumps(tb, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(olc)} ölçüm → {a.cikti}; artık bağıl RMS {tb['artik']['bagil_rms']:.4f}, maks {tb['artik']['bagil_maks']:.4f}")
        return 0
    if a.komut == "uygunluk":
        uyg = uygunluk_tablosu(uygunluk_olcumleri(Path(a.kok) / "runs", a.desen))
        uyg["desen"] = a.desen
        print(uygunluk_md(uyg))
        if a.cikti:
            Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
            Path(a.cikti).write_text(json.dumps(uyg, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    r = gecerlilik(a.sureler, a.T, a.tol)
    print(json.dumps(r, ensure_ascii=False))
    return 0 if r["gecerli"] else 1


if __name__ == "__main__":
    sys.exit(main())

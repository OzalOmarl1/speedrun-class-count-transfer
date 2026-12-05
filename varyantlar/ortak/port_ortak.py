# -*- coding: utf-8 -*-
"""
port_ortak.py — airbench CIFAR-K portlarının paylaşılan çalışma zamanı (rakip DIŞI; R2).

Port dosyaları (airbench94.py, airbench95.py, airbench96.py, airbench94_muon.py, airbench96_faster.py)
rakip betiklerin kopyasıdır; yalnız şu noktalarda bu modüle başvururlar (YAMALAR.md P1–P8):
  veri_al(train)        P1  sözleşmeden okuma (torchvision indirmesi yerine)
  norm_istat(m, s)      P2  normalizasyon istatistiği ('kaynak' = rakip sabitleri, 'egitim' = eğitim alt kümesinden)
  num_classes()         P3  sınıf sayısı (çıkış katmanı + ısınma koşusundaki rastgele etiketler)
  cihaz()               P4  açık cihaz (sessiz 'cuda if available' düşüşü YOK)
  Olay / senkron()      P5  CUDA event zamanlayıcısı; CPU yolunda perf_counter (süre GEÇERSİZ sayılır)
  kaydet(locals())      P6  main()'in yerellerini köprüye bırakır (dönüş değeri değişmez)
  derle_gec(f) / ham(m) P7  torch.compile isteğe bağlı (Windows/CPU) ve derlenmiş sarmalayıcıdan ham modül
  hyp_birlestir         P8  hyp override (bilinmeyen anahtar = hata)
AYAR'ı köprü (WS/scripts/rakip_kos.py) doldurur; port betiğini doğrudan koşturan, AYAR'ın varsayılanını alır.
"""
import copy
import time
from contextlib import contextmanager

import torch

import veri_sozlesmesi as vs

AYAR = {
    "veri": "cifar10",
    "bolum": "test",            # 'val' | 'test' — değerlendirme kümesi
    "egitim_kumesi": None,      # 'split' | 'tam' (None → bolum'a göre varsayılan; vs.alt_kumeler)
    "veri_kok": None,           # None → WS/data/hazir
    "split_yolu": None,         # None → WS/data/splits/<veri>_val.json
    "cihaz": "cuda",            # 'cuda' | 'cpu' — açıkça verilir
    "norm": "kaynak",           # 'kaynak' (rakip CIFAR-10 sabitleri) | 'egitim' (eğitim alt kümesinden hesap)
    "derle": False,             # torch.compile (rakipte airbench94_muon/airbench96_faster'da açık; bkz. KURULUM.md)
    "num_classes": None,        # None → veri dosyasındaki sınıf sayısı
    "isinma_rastgele_etiket": False,  # köprü ısınma koşusunda True yapar (eğitim etiketleri rastgele)
}

SON = {}          # P6: son main() çağrısının yerelleri (köprü okur)
_ONBELLEK = {}    # (veri, bolum, egitim_kumesi, veri_kok, split) → (egitim, deger, bilgi), CPU'da


def _anahtar():
    return (AYAR["veri"], AYAR["bolum"], AYAR["egitim_kumesi"], str(AYAR["veri_kok"]), str(AYAR["split_yolu"]))


def alt_kumeler():
    k = _anahtar()
    if k not in _ONBELLEK:
        _ONBELLEK.clear()
        _ONBELLEK[k] = vs.alt_kumeler(AYAR["veri"], AYAR["bolum"], AYAR["egitim_kumesi"],
                                      AYAR["veri_kok"], AYAR["split_yolu"])
    return _ONBELLEK[k]


def cihaz():
    c = AYAR["cihaz"]
    if c not in ("cuda", "cpu"):
        raise ValueError(f"cihaz 'cuda' | 'cpu' olmalı; gelen {c}")
    if c == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cihaz='cuda' istendi ama CUDA yok — CPU'ya sessiz düşüş YAPILMAZ")
    return torch.device(c)


@contextmanager
def gecici_cihaz(c):
    """FLOP sayımı gibi yan işler için modeli geçici olarak başka cihazda kurmak (ör. CPU kopyası)."""
    eski = AYAR["cihaz"]
    AYAR["cihaz"] = c
    try:
        yield
    finally:
        AYAR["cihaz"] = eski


def veri_al(train):
    """P1: rakipteki `torch.load(train.pt|test.pt, map_location=cuda)` karşılığı. train=False → değerlendirme kümesi
    (bolum='val' ise train'den ayrılan val, 'test' ise resmî test)."""
    egitim, deger, _ = alt_kumeler()
    d = egitim if train else deger
    dev = cihaz()
    labels = d["labels"]
    if train and AYAR.get("isinma_rastgele_etiket"):
        # Isınma koşusu (airbench: "dummy data" ile warmup). Ayrı üreteç → küresel RNG durumu değişmez.
        g = torch.Generator().manual_seed(2_6_0)
        labels = torch.randint(0, num_classes(), (len(labels),), generator=g, dtype=labels.dtype)
    return {"images": d["images"].to(dev), "labels": labels.to(dev), "classes": list(d["classes"])}


def num_classes():
    """P3."""
    if AYAR.get("num_classes"):
        return int(AYAR["num_classes"])
    return alt_kumeler()[2]["num_classes"]


_NORM = {}


def norm_istat(kaynak_mean, kaynak_std):
    """P2: 'kaynak' → rakibin CIFAR-10 sabitleri aynen (bit-bit); 'egitim' → kanal ortalaması/std'si YALNIZ eğitim
    alt kümesinden (V5: val/test istatistiği sızmaz). Hesap ölçülen bölgenin dışındadır (rakipte sabit = bedava)."""
    if AYAR["norm"] == "kaynak":
        return kaynak_mean, kaynak_std
    if AYAR["norm"] != "egitim":
        raise ValueError(f"norm 'kaynak' | 'egitim' olmalı; gelen {AYAR['norm']}")
    k = _anahtar()
    if k not in _NORM:
        im = alt_kumeler()[0]["images"]  # uint8 NHWC, CPU
        # Parçalı float64 toplam (bellek: 45k görüntüde tek seferde ~1 GB olurdu).
        s1 = torch.zeros(3, dtype=torch.float64)
        s2 = torch.zeros(3, dtype=torch.float64)
        for parca in im.split(4096):
            x = parca.to(torch.float64).div_(255).reshape(-1, 3)
            s1 += x.sum(0)
            s2 += (x * x).sum(0)
        n = im.shape[0] * im.shape[1] * im.shape[2]
        mean = s1 / n
        # rakip sabitleri (0.2470, ...) piksel-düzeyi std'dir; aynı tanım (n-1 düzeltmeli)
        std = ((s2 - n * mean * mean) / (n - 1)).sqrt()
        _NORM.clear()
        _NORM[k] = (mean.to(kaynak_mean.dtype), std.to(kaynak_std.dtype))
    return _NORM[k]


class _CpuOlay:
    """torch.cuda.Event arayüzünün CPU karşılığı (perf_counter). CPU süresi makalede SÜRE olarak kullanılmaz."""

    def __init__(self, enable_timing=True):
        self.t = None

    def record(self, stream=None):
        self.t = time.perf_counter()

    def elapsed_time(self, son):
        return 1e3 * (son.t - self.t)


def Olay(enable_timing=True):
    """P5: torch.cuda.Event(enable_timing=True) yerine."""
    if AYAR["cihaz"] == "cuda":
        return torch.cuda.Event(enable_timing=enable_timing)
    return _CpuOlay(enable_timing)


def senkron():
    """P5: torch.cuda.synchronize() yerine."""
    if AYAR["cihaz"] == "cuda":
        torch.cuda.synchronize()


def derle_gec(f):
    """P7: `@torch.compile` yerine. Karar ilk çağrıda AYAR['derle']'ye göre verilir (import anında değil)."""
    kutu = {}

    def g(*a, **k):
        if "f" not in kutu:
            kutu["f"] = torch.compile(f) if AYAR["derle"] else f
        return kutu["f"](*a, **k)

    g.__wrapped__ = f
    g.__name__ = getattr(f, "__name__", "derle_gec")
    return g


def ham(model):
    """P7: torch.compile sarmalayıcısından (OptimizedModule) ham modül; derlenmemişse kendisi."""
    return getattr(model, "_orig_mod", model)


def kaydet(yereller):
    """P6: main()'in sonunda çağrılır; dönüş değerini değiştirmez."""
    SON.clear()
    SON.update(yereller)


def hyp_birlestir(taban, override, _yol="hyp"):
    """P8: override'ı taban hyp'e derin birleştirir; YENİ sözlük döndürür (taban değişmez).
    Bilinmeyen anahtar → KeyError (yazım hatası sessizce yutulmaz). Override boşsa sonuç == taban."""
    sonuc = copy.deepcopy(taban)
    for k, v in (override or {}).items():
        if k not in sonuc:
            raise KeyError(f"bilinmeyen hyp anahtarı: {_yol}.{k} (mevcut: {sorted(sonuc)})")
        if isinstance(sonuc[k], dict):
            if not isinstance(v, dict):
                raise TypeError(f"{_yol}.{k} sözlük olmalı")
            sonuc[k] = hyp_birlestir(sonuc[k], v, f"{_yol}.{k}")
        else:
            sonuc[k] = copy.deepcopy(v)
    return sonuc

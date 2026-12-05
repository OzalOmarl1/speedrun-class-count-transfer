# -*- coding: utf-8 -*-
"""
b1_model.py — B1 (ResNet-18, DeVries & Taylor 2017) modelini RAKİP DOSYASINDAN doğrudan yükler (kopya YOK; R2).

Kaynak: WS/rakip/Cutout/model/resnet.py @ uoguelph-mlrg/Cutout 287f934ea5fa00d4345c2cccecf3552e2b1c33e3 (ECL-2.0).
Dosya `importlib` ile benzersiz modül adıyla ("cutout_rakip_resnet") içe aktarılır; `sys.dont_write_bytecode` geçici
olarak açılır → rakip dizinine __pycache__ yazılmaz (çalışma ağacı temiz kalır; test J10).
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
RAKIP_B1 = WS / "rakip" / "Cutout"
RESNET_YOL = RAKIP_B1 / "model" / "resnet.py"
PIN = "287f934ea5fa00d4345c2cccecf3552e2b1c33e3"
MODUL_AD = "cutout_rakip_resnet"

# train.py (pin) — CIFAR-10/100 için AYNI sabitler (yazar CIFAR-100'de de bunları kullanır)
KAYNAK_MEAN = (125.3 / 255.0, 123.0 / 255.0, 113.9 / 255.0)
KAYNAK_STD = (63.0 / 255.0, 62.1 / 255.0, 66.7 / 255.0)


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rakip_commit():
    try:
        return (RAKIP_B1 / ".git" / "HEAD").read_text().strip()
    except OSError:
        return "?"


def rakip_resnet_modul():
    """rakip/Cutout/model/resnet.py'yi modül olarak döndürür (önbellekli)."""
    if MODUL_AD in sys.modules:
        return sys.modules[MODUL_AD]
    if not RESNET_YOL.exists():
        raise FileNotFoundError(f"rakip dosyası yok: {RESNET_YOL} (rakip/KURULUM.md §B1: git clone + checkout {PIN[:8]})")
    eski = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(MODUL_AD, RESNET_YOL)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[MODUL_AD] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(MODUL_AD, None)
            raise
    finally:
        sys.dont_write_bytecode = eski
    return mod


def resnet18(num_classes):
    """Rakibin `ResNet18(num_classes)`'ı — değişiklik yok (yalnız çıkış K sınıf, rakibin kendi argümanı)."""
    return rakip_resnet_modul().ResNet18(num_classes=num_classes)


def flop_say(num_classes):
    """Örnek başına (ileri, ileri+geri) FLOP: FlopCounterMode, CPU float32 kopya, batch=2, train modu, channels_last.
    rakip_kos.flop_say ile AYNI yöntem (yalnız matmul/conv; eleman-bazlı hariç). CUDA'ya dokunmaz."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    m = resnet18(num_classes).float().train().to(memory_format=torch.channels_last)
    x = torch.randn(2, 3, 32, 32).to(memory_format=torch.channels_last)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            m(x)
    ileri = fc.get_total_flops() / 2
    with FlopCounterMode(display=False) as fc:
        m(x).float().sum().backward()
    return ileri, fc.get_total_flops() / 2

# -*- coding: utf-8 -*-
"""rakip_kos.gpu_baska_surecler ayrıştırma testi (CPU; nvidia-smi çağrılmaz, örnek çıktı verilir).
2026-10-18 K3 düzeltmesi: Windows WDDM C+G masaüstü süreçleri rakip SAYILMAZ; Type C ve python/kosum adlı süreçler SAYILIR."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rakip_kos as R  # noqa: E402

BAS = """+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
"""
SON = "+-----------------------------------------------------------------------------------------+\n"


def satir(pid, tip, ad):
    return f"|    0   N/A  N/A    {pid:>12}    {tip:>3}   {ad:<36}  N/A      |\n"


def test_cg_masaustu_sayilmaz():
    c = BAS + satir(1424, "C+G", "....0.4283.60\\msedgewebview2.exe") + satir(10460, "C+G", "...yb3d8bbwe\\WindowsTerminal.exe") + SON
    assert R.gpu_baska_surecler(c) == []


def test_saf_cuda_sayilir():
    c = BAS + satir(1424, "C+G", "...WidgetBoard.exe") + satir(22744, "C", "...indows-x86_64-none\\python.exe") + SON
    assert R.gpu_baska_surecler(c) == ["22744, C, ...indows-x86_64-none\\python.exe"]


def test_cg_python_muhafazakar_sayilir():
    c = BAS + satir(555, "C+G", "...\\python.exe") + SON
    assert len(R.gpu_baska_surecler(c)) == 1


def test_kendi_pid_haric():
    c = BAS + satir(os.getpid(), "C", "...\\python.exe") + SON
    assert R.gpu_baska_surecler(c) == []


def test_bos_tablo_ve_bozuk_cikti():
    assert R.gpu_baska_surecler(BAS + "|  No running processes found                                                             |\n" + SON) == []
    assert R.gpu_baska_surecler("nvidia-smi hata") is None


if __name__ == "__main__":
    n = 0
    for ad, fn in list(globals().items()):
        if ad.startswith("test_"):
            fn(); n += 1; print("GEÇTİ", ad)
    print(f"{n}/{n} GEÇTİ")

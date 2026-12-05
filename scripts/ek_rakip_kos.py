# -*- coding: utf-8 -*-
"""
ek_rakip_kos.py — EK veri setleri (imagenet32_50, imagenet32_200) için rakip_kos.py GİRİŞ NOKTASI (mühür dışı; mühürlü rakip_kos.py
DEĞİŞMEZ). Argümanlar rakip_kos.py ile birebir aynıdır. Sıra:
  1) EK MÜHÜR denetimi (ek_veri_kayit.ek_muhur_sorunlari): sonuclar/muhur/EK-MUHUR-IN32.json yoksa ya da mühürlü bir dosya değiştiyse
     veri okunmadan rc=2 (EK ön-kayıt mühürlenmeden hiçbir EK koşumu başlamaz).
  2) --veri EK veri değilse rc=2 (ana çalışmanın verileri yalnız mühürlü rakip_kos.py ile koşulur).
  3) Kayıt: veri_sozlesmesi.VERI_K + rakip_kos.VERILER (yalnız yeni anahtar).
  4) rakip_kos.main(argv) AYNEN (test kilidi, cihaz, ısınma, süre, termal, maske — hepsi mühürlü kod).
Yalnız CPU testi için: --ek-muhur <yol> (varsayılan gerçek EK mühür) — kuyruk komutları bu bayrağı TAŞIMAZ.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ek_veri_kayit as EK  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    muhur = EK.EK_MUHUR
    if "--ek-muhur" in argv:
        i = argv.index("--ek-muhur")
        muhur = Path(argv[i + 1])
        del argv[i:i + 2]
    veri = argv[argv.index("--veri") + 1] if "--veri" in argv else None
    if veri not in EK.EK_VERILER:
        print(f"[ek_rakip_kos] HATA: --veri {veri!r} EK veri değil ({sorted(EK.EK_VERILER)}); ana veriler rakip_kos.py ile.",
              file=sys.stderr)
        return 2
    sorun = EK.ek_muhur_sorunlari(muhur)
    if sorun:
        print("[ek_rakip_kos] REDDEDİLDİ (rc=2) — EK MÜHÜR: " + " | ".join(sorun[:5]), file=sys.stderr)
        return 2
    RK = EK.kaydet_rakip()
    return RK.main(argv)


if __name__ == "__main__":
    sys.exit(main())

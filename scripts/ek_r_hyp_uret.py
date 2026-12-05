# -*- coding: utf-8 -*-
"""
ek_r_hyp_uret.py — mühürlü r_hyp_uret.py'nin EK veri kayıtlı GİRİŞ NOKTASI (mühür dışı; r_hyp_uret.py DEĞİŞMEZ).
R'nin kuralı AYNEN mühürlüdür; burada yalnız VERI_TANIM'a imagenet32_50 / imagenet32_200 eklenir ve EK kalibrasyonun bellek-uygunluk
hücreleri / eksik t_sabit kaydı (ek_veri_kayit yaması) devreye girer.

  "$PY" scripts/ek_r_hyp_uret.py uret --veri in32_50  --aday B --cikti sonuclar/r_hyp/ek/R_in32_50_params.json
  "$PY" scripts/ek_r_hyp_uret.py uret --veri in32_200 --aday B --cikti sonuclar/r_hyp/ek/R_in32_200_params.json
  (--T verilmezse T-parametrik; --n-deger verilmezse val = test boyu.) EK kalibrasyon dosyası yoksa geri_cekil uygun hücre
  bulamaz → RHatasi (rc=2): önce `ek_kalibrasyon.py uydur`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ek_veri_kayit as EK  # noqa: E402


def main(argv=None):
    R = EK.kaydet_r()
    return R.main(argv)


if __name__ == "__main__":
    sys.exit(main())

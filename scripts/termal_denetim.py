# -*- coding: utf-8 -*-
"""
termal_denetim.py — Bir koşumun [baslangic, bitis] aralığında termal bekçinin (P25) askı/dondurma kaydı var mı?

Protokol (IKINCI-CALISMA-PROMPT §5.3): bekçinin duraklattığı koşumun SÜRE ölçümü geçersizdir (doğruluğu geçerli);
süre için o koşum yeniden koşulur. Bu modül termal_log.csv'yi YALNIZ OKUR (P25 klasörüne yazmaz).

termal_log.csv biçimi (P25 scripts/termal_bekci.py, 2026-10-12 incelendi):
  zaman,cpu_c,gpu_c,gpu_kullanim,gpu_w,ac,pil,egitim_surec,durum
  2026-10-12T15:23:02,42.1,36.0,6.0,2.34,1,80,0,NORMAL
  durum ∈ {NORMAL, DURAKLATILDI, PIL}; zaman yerel saat (naive ISO, saniye çözünürlüğü); aralık ~10 sn.
  ÖNEMLİ: bekçi satırı, o yinelemedeki durum GEÇİŞİNDEN ÖNCE yazar. t0 anında başlayan askı ilk kez
  t0+aralik satırında görünür. Bu yüzden pencere, bitişten SONRAKİ ilk satırı da kapsamalıdır.

Karar:
  GECERSIZ_ASKI  — (baslangic, ilk_satir≥bitis+1] aralığında durum ≠ NORMAL satır var  → sure_gecerli=0
  DOGRULANAMADI  — log yok / başlangıçtan önce yakın kayıt yok / bitişten sonra kayıt yok / pencere içinde
                   2.5×aralık'tan uzun boşluk (bekçi ölü ya da makine uykuda)          → sure_gecerli=0
  GECERLI        — aksi hâlde                                                         → sure_gecerli=1
Muhafazakârdır: pencere içindeki herhangi bir askı (başka projenin süreci için olsa bile) süreyi geçersiz kılar.

CLI:
  python scripts/termal_denetim.py tek --bas <epoch> --bit <epoch> [--csv ...]
  python scripts/termal_denetim.py yeniden --kok <WS> [--csv ...]   # runs/*/metrics.json'u yeniden denetler,
         {RUN_DIR}/termal_denetim.json yazar (köprü koşum sonunda log henüz yazılmamışsa sonradan düzeltmek için)
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

VARSAYILAN_CSV = Path(r"C:\Users\SİLİCON VALLEY BOY\Desktop\yzmakaleuretimskill\deney_workspace"
                      r"\2-5-agent-guided-dynamic-augmentation-search-for-lic\sonuclar\termal\termal_log.csv")
BEKLENEN_BASLIK = ["zaman", "cpu_c", "gpu_c", "gpu_kullanim", "gpu_w", "ac", "pil", "egitim_surec", "durum"]


def oku_log(csv_yolu):
    """[(epoch_sn, durum)] — salt-okunur, artan zamana göre."""
    satirlar = []
    with open(csv_yolu, "r", encoding="utf-8", newline="") as f:
        baslik = f.readline().strip().split(",")
        if baslik != BEKLENEN_BASLIK:
            raise ValueError(f"termal_log başlığı beklenmedik: {baslik}")
        iz = baslik.index("zaman"), baslik.index("durum")
        for ln in f:
            p = ln.strip().split(",")
            if len(p) != len(baslik):
                continue  # yarım yazılmış son satır vb.
            try:
                t = datetime.fromisoformat(p[iz[0]]).timestamp()
            except ValueError:
                continue
            satirlar.append((t, p[iz[1]].strip()))
    satirlar.sort()
    return satirlar


def denetle(bas, bit, csv_yolu=VARSAYILAN_CSV, aralik=10.0, bekle_sn=0.0, _satirlar=None):
    """bas/bit: epoch saniyesi (time.time()). bekle_sn>0 ise bitişten sonraki satır gelene dek en çok bu kadar bekler."""
    sonuc = {"sure_gecerli": 0, "termal_durum": "DOGRULANAMADI", "neden": "", "askida_satir": 0,
             "pencere_satir": 0, "csv": str(csv_yolu)}
    son_bekleme = time.time() + max(0.0, bekle_sn)
    while True:
        if _satirlar is not None:
            satirlar = _satirlar
        else:
            if not Path(csv_yolu).exists():
                sonuc["neden"] = "termal_log.csv yok"
                return sonuc
            satirlar = oku_log(csv_yolu)
        post = next((s for s in satirlar if s[0] >= bit + 1), None)
        if post is not None or time.time() >= son_bekleme or _satirlar is not None:
            break
        time.sleep(1.0)
    onceki = [s for s in satirlar if s[0] <= bas]
    if not onceki:
        sonuc["neden"] = "başlangıçtan önce termal kayıt yok"
        return sonuc
    pre = onceki[-1]
    if bas - pre[0] > 1.5 * aralik + 1:
        sonuc["neden"] = f"başlangıçtan önceki son kayıt {bas - pre[0]:.0f} sn önce (bekçi ölü olabilir)"
        return sonuc
    if post is None:
        sonuc["neden"] = "bitişten sonra termal kayıt yok (bekçi ölü ya da log henüz yazılmadı; `yeniden` ile tekrar denetle)"
        return sonuc
    pencere = [s for s in satirlar if pre[0] <= s[0] <= post[0]]
    sonuc["pencere_satir"] = len(pencere)
    for a, b in zip(pencere, pencere[1:]):
        if b[0] - a[0] > 2.5 * aralik:
            sonuc["neden"] = f"pencere içinde {b[0] - a[0]:.0f} sn termal kayıt boşluğu"
            return sonuc
    askida = [s for s in pencere if s[0] > bas and s[1] != "NORMAL"]
    sonuc["askida_satir"] = len(askida)
    if askida:
        sonuc.update(termal_durum="GECERSIZ_ASKI",
                     neden=f"{len(askida)} askı satırı ({', '.join(sorted({s[1] for s in askida}))}) "
                           f"ilk {datetime.fromtimestamp(askida[0][0]).isoformat(timespec='seconds')}")
        return sonuc
    sonuc.update(sure_gecerli=1, termal_durum="GECERLI", neden="pencerede askı yok")
    return sonuc


def yeniden(kok, csv_yolu):
    n = {"GECERLI": 0, "GECERSIZ_ASKI": 0, "DOGRULANAMADI": 0}
    for m in sorted((Path(kok) / "runs").glob("*/metrics.json")):
        j = json.loads(m.read_text(encoding="utf-8"))
        if "baslangic_epoch" not in j or not str(j.get("cihaz", "")).startswith("cuda"):
            continue
        s = denetle(j["baslangic_epoch"], j["bitis_epoch"], csv_yolu)
        s["denetim_zamani"] = datetime.now().isoformat(timespec="seconds")
        (m.parent / "termal_denetim.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        n[s["termal_durum"]] += 1
        print(f"{m.parent.name:<48} {s['termal_durum']:<14} {s['neden']}")
    print("ÖZET: " + ", ".join(f"{k}={v}" for k, v in n.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("komut", choices=["tek", "yeniden"])
    p.add_argument("--csv", default=str(VARSAYILAN_CSV))
    p.add_argument("--bas", type=float)
    p.add_argument("--bit", type=float)
    p.add_argument("--kok")
    a = p.parse_args()
    if a.komut == "tek":
        print(json.dumps(denetle(a.bas, a.bit, a.csv), ensure_ascii=False, indent=2))
    else:
        yeniden(a.kok, a.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())

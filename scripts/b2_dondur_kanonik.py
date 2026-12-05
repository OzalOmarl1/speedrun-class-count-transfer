# -*- coding: utf-8 -*-
"""
b2_dondur_kanonik.py — `muhur.py b2-dondur` için kalibrasyon-sha KÖPRÜSÜ (mühür DIŞI; mühürlü muhur.py DEĞİŞTİRİLMEZ).

Sorun (2026-10-25 22:30, şef): muhur.py b2-dondur, dondurulmus.json:ayarlar.kalibrasyon_sha256'yı MUHUR.json'daki DOSYA-BAYT
sha256'sıyla karşılaştırır; b2_tpe ise `KalibrasyonTablosu.sha256()` = sıralı-anahtarlı JSON İÇERİK sha256'sı yazar. Aynı dosya için
iki farklı özet → rc=2 (yanlış alarm). Kalibrasyon yenilenmedi; `--kalibrasyon-yenilendi-kabul` yolu bu yüzden KULLANILMAZ.

Bu köprü, mühürlü fonksiyonu AYNEN çağırmadan önce iki şeyi doğrular, ikisi de tutmazsa rc=2:
  1. diskteki butce_kalibrasyon.json'un DOSYA sha256'sı == MUHUR.json'daki mühürlü değer (dosya değişmedi);
  2. aynı dosyanın İÇERİK sha256'sı (butce_doldurucu.KalibrasyonTablosu.sha256 ile aynı kural) == her dondurulmus.json'un kaydı.
Sonra muhur.b2_dondur'u, yalnız BELLEKTE MUHUR.json'un butce_kalibrasyon sha'sı içerik sha'sıyla değiştirilmiş olarak çağırır
(diğer bütün denetimler mühürlü kodla aynen koşar). Köprü kaydı sonuclar/muhur/B2_DONMUS_<kume>.kopru.json'a yazılır (üzerine yazmaz).

Tiny ek köprüsü (2026-10-26 21:55, şef): muhur.b2_dondur her çalışmada `deneme_tamam ≥ deneme_hedef` ister; B2-hedef Tiny ise ON-KAYIT
[R-2026-10-19] gereği `--gpu-sa-tavan 8` ile "azaltılmış" koşar ve tavanda durur (62 < 224 beklenen sonuç). Mühürlü denetim bu ön-kayıtlı
durumu tanımıyor. YALNIZ --kume tiny için ve YALNIZ şu dördü birlikte tutarsa deneme_hedef bellekte deneme_tamam'a eşitlenir (dosya değişmez):
butce.azaltilmis True · butce.arama_bitis_gerekcesi "gpu_sa_tavan" · ayarlar.gpu_sa_tavan == 8.0 · butce.degerlendirme_dogrulama == 50.

Kullanım (Git Bash, env.sh):  "$PY" $WS/scripts/b2_dondur_kanonik.py --kume c100
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muhur  # noqa: E402


def icerik_sha(yol):
    v = json.loads(Path(yol).read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--kok", default=str(Path(__file__).resolve().parent.parent))
    p.add_argument("--kume", choices=["c100", "tiny"], required=True)
    a = p.parse_args(argv)
    y = muhur.Yollar(a.kok)
    mj = muhur.jyukle(y.muhur_json)
    if not mj:
        print("[kopru] DUR rc=2: MUHUR.json yok")
        return 2
    muhurlu = next(x["sha256"] for x in mj["dosyalar"] if x["ad"] == "butce_kalibrasyon")
    dosya = muhur.sha256(y.kal)
    if dosya != muhurlu:
        print(f"[kopru] DUR rc=2: kalibrasyon dosyası mühürden sonra DEĞİŞTİ ({dosya[:8]}… ≠ {muhurlu[:8]}…)")
        return 2
    icerik = icerik_sha(y.kal)
    calismalar = (["c100_T94", "c100_T94x05", "c100_T94x2"] if a.kume == "c100" else ["tiny_T94"])
    kayit = {}
    for cal in calismalar:
        j = muhur.jyukle(y.b2dir / cal / "dondurulmus.json") or {}
        s = (j.get("ayarlar") or {}).get("kalibrasyon_sha256")
        kayit[cal] = s
        if s != icerik:
            print(f"[kopru] DUR rc=2: {cal} kalibrasyon içerik sha {str(s)[:8]}… ≠ mühürlü dosyanın içerik sha'sı {icerik[:8]}…")
            return 2
    kopru = y.mdir / f"B2_DONMUS_{a.kume}.kopru.json"
    if kopru.exists():
        print(f"[kopru] DUR rc=2: {kopru} zaten var")
        return 2

    azaltilmis = {}
    if a.kume == "tiny":
        j = muhur.jyukle(y.b2dir / "tiny_T94" / "dondurulmus.json") or {}
        b, ay = j.get("butce") or {}, j.get("ayarlar") or {}
        if not (b.get("azaltilmis") is True and b.get("arama_bitis_gerekcesi") == "gpu_sa_tavan"
                and float(ay.get("gpu_sa_tavan") or -1) == 8.0 and b.get("degerlendirme_dogrulama") == 50):
            print("[kopru] DUR rc=2: tiny_T94 ön-kayıtlı azaltılmış-tavan koşulları tutmuyor "
                  f"(azaltilmis={b.get('azaltilmis')}, gerekce={b.get('arama_bitis_gerekcesi')}, tavan={ay.get('gpu_sa_tavan')}, "
                  f"dogrulama={b.get('degerlendirme_dogrulama')})")
            return 2
        azaltilmis = {"deneme_hedef_kayitli": b.get("deneme_hedef"), "deneme_tamam": b.get("deneme_tamam"),
                      "arama_bitis_gerekcesi": b.get("arama_bitis_gerekcesi"), "gpu_sa_tavan": ay.get("gpu_sa_tavan")}

    asil = muhur.jyukle
    tiny_yol = y.b2dir / "tiny_T94" / "dondurulmus.json"

    def jyukle_kopru(yol):
        v = asil(yol)
        if v is not None and Path(yol) == Path(y.muhur_json):
            for x in v.get("dosyalar", []):
                if x.get("ad") == "butce_kalibrasyon":
                    x["sha256"] = icerik
        if v is not None and azaltilmis and Path(yol) == tiny_yol:
            v["butce"]["deneme_hedef"] = v["butce"]["deneme_tamam"]
        return v

    muhur.jyukle = jyukle_kopru
    try:
        out = muhur.b2_dondur(a.kok, a.kume)
    except muhur.MuhurHatasi as e:
        print(f"[kopru] muhur.b2_dondur DUR rc={e.rc}: {e.neden}")
        return int(e.rc)
    finally:
        muhur.jyukle = asil
    muhur.jyaz_yeni(kopru, {"zaman": muhur.simdi(), "kume": a.kume,
                            "neden": "muhur.b2_dondur dosya-bayt sha ile b2_tpe içerik sha'sını karşılaştırıyor (aynı dosya, iki özet kuralı)",
                            "kalibrasyon_dosya_sha256_muhurlu": muhurlu, "kalibrasyon_dosya_sha256_disk": dosya,
                            "kalibrasyon_icerik_sha256": icerik, "dondurulmus_kayitlari": kayit,
                            "azaltilmis_tavan_kopru": azaltilmis or None,
                            "b2_donmus_sha256": muhur.sha256(y.mdir / f"B2_DONMUS_{a.kume}.json")})
    print(f"[kopru] rc=0 B2_DONMUS_{a.kume}.json yazıldı; toplam GPU-sa ≈ {out['toplam_gpu_sa_yaklasik']:.2f}")
    for c in out["calismalar"]:
        print(f"  {c['calisma']}: {c['konfig_ozet']} T={c['T']} n_b2={c['n_b2']} GPU-sa≈{c['gpu_sa_yaklasik']:.2f} sha={c['sha256'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

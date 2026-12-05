# -*- coding: utf-8 -*-
"""
b2_tpe_bellek_kopru.py — `b2_tpe.py ara` için BELLEK-UYGUNLUK köprüsü (mühür DIŞI; mühürlü b2_tpe.py / butce_doldurucu.py DEĞİŞTİRİLMEZ).

Sorun (2026-10-25 23:48/23:55, B2-hedef Tiny): deneme k=8 (w2, B1024, E 3.72, translate 3, cutout 8) iki kez bütçe dışı (121.3 / 120.7 s,
T 107.06 s) → rc=4. Teşhis: kart RTX 4050 Laptop 6141 MB; koşumun ayrılan tepesi 5792 MB = 0.943·kart, son boş bellek 0 MB → WDDM
paylaşılan belleğe taşma (yavaşlama). ON-KAYIT §3.1-Φ (c): "ayrılan tepe ≥ 0.92·kart → uygun değil". Hücre (Tiny, w2, B1024) KAL2'de
uygundu (5524 MB = 0.90); aşımı bu denemenin artırma ayarı (translate 3 → ek tampon) yapıyor. Yeniden kalibrasyon (RUNBOOK rc=4 ii)
YANLIŞ olurdu: hücrenin t_adim'ini şişirir, belleği taşmayan diğer w2/B1024 denemelerini −%5 bandının altına iter.

Köprü kuralı (dar): bir arama denemesi süre bandı dışına düştüğünde (BD.gecerlilik → gecerli False) VE o denemenin BÜTÜN değerlendirme
koşumlarında gpu_bellek_ayrilan_tepe_mb / gpu_toplam_mb ≥ hucre_uygunluk.json esik.ayrilan_oran (0.92) ise deneme rc=4 ile durdurulmaz;
sürücünün kendi bellek-yetersiz yolundaki gibi PRUNED ("bellek_uygunsuz") işaretlenir (TPE'ye "en kötü" bilgisi), koşum dizinleri
reddedilenlere eklenir, duvar süreleri GPU-sa hesabına girer, arama sürer. Bellek eşiğinin altındaki bütçe dışı denemeler AYNEN rc=4
(mühürlü davranış). Süre bandı içindeki denemelere dokunulmaz (CIFAR-100 B2 ile aynı: deneme başına bellek denetimi yok).

Kullanım: `b2_tpe.py ara` ile AYNI argümanlar:  "$PY" $WS/scripts/b2_tpe_bellek_kopru.py ara --kip gercek --calisma tiny_T94 ...
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b2_tpe as M  # noqa: E402
from optuna.trial import TrialState  # noqa: E402

ESIK = float(json.loads((HERE.parent / "sonuclar" / "kalibrasyon" / "hucre_uygunluk.json").read_text(encoding="utf-8"))
             ["esik"]["ayrilan_oran"])
AKTIF = None


class BellekUygunsuz(Exception):
    pass


_asil_degerlendir = M.Surucu._degerlendir
_asil_bir_deneme = M.Surucu._bir_deneme
_asil_gecerlilik = M.BD.gecerlilik


def bellek_orani(metrics):
    m = metrics or {}
    ay, top = m.get("gpu_bellek_ayrilan_tepe_mb"), m.get("gpu_toplam_mb")
    return (float(ay) / float(top)) if (ay and top) else None


def _degerlendir(self, istek, basarisiz_duvar):
    r = _asil_degerlendir(self, istek, basarisiz_duvar)
    if getattr(self, "_kopru", None) is not None and r:
        self._kopru["oran"].append(bellek_orani(r.get("metrics")))
        self._kopru["dirs"].append(r.get("run_dir"))
        self._kopru["duvar"].append(float(r.get("duvar_sn") or 0.0))
    return r


def gecerlilik(sureler, T, *a, **k):
    g = _asil_gecerlilik(sureler, T, *a, **k)
    s = AKTIF
    if g.get("gecerli") is False and s is not None:
        o = s._kopru["oran"]
        if o and all(x is not None and x >= ESIK for x in o):
            raise BellekUygunsuz(f"medyan {g['medyan']:.3f}s, T={float(T):g}s (oran {g['oran']:.4f}); ayrılan/kart "
                                 f"{', '.join(f'{x:.3f}' for x in o)} ≥ {ESIK} (ON-KAYIT §3.1-Φ c)")
    return g


def _bir_deneme(self):
    global AKTIF
    self._kopru = {"oran": [], "dirs": [], "duvar": []}
    AKTIF = self
    try:
        return _asil_bir_deneme(self)
    except BellekUygunsuz as e:
        kos = self._denemeler((TrialState.RUNNING,))
        if len(kos) != 1:
            raise M.Durdur(4, f"bellek köprüsü: RUNNING deneme sayısı {len(kos)} ≠ 1 ({e})")
        t = kos[0]
        dirs = [d for d in self._kopru["dirs"] if d]
        self.storage.set_trial_user_attr(t._trial_id, "neden", f"bellek_uygunsuz (bütçe dışı + ayrılan ≥ {ESIK}·kart): {e}")
        self.storage.set_trial_user_attr(t._trial_id, "bellek_kopru", {"oran": self._kopru["oran"], "esik": ESIK, "run_dir": dirs})
        self.storage.set_trial_user_attr(t._trial_id, "duvar_sn", self._kopru["duvar"])
        self.storage.set_trial_user_attr(t._trial_id, "run_dir", dirs)
        red = list(self.study.user_attrs.get("reddedilen_dizinler", [])) + dirs
        self.study.set_user_attr("reddedilen_dizinler", red)
        self.indeks.haric |= {str(Path(x)) for x in dirs}
        self.study.tell(t.number, state=TrialState.PRUNED)
        self._bildir(f"B2-BELLEK-UYGUNSUZ {self.calisma} deneme {t.number}: {e}")
        return None
    finally:
        AKTIF = None
        self._kopru = None


M.Surucu._degerlendir = _degerlendir
M.Surucu._bir_deneme = _bir_deneme
M.BD.gecerlilik = gecerlilik

if __name__ == "__main__":
    sys.exit(M.main())

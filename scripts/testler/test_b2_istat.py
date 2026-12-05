# -*- coding: utf-8 -*-
"""B2 sürücüsü + bütçe doldurucu + istatistik + Pareto — CPU testleri (GPU YOK, torch İÇE AKTARILMAZ, SAHTE amaç).

Koşturma (Git Bash, env.sh yüklü; tek süreç, BelowNormal, 2 iş parçacığı):
  CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_b2_istat.py            # hepsi → scripts/testler/SONUC_B2.md
  CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_b2_istat.py -k Holm    # ad deseni (unittest -k)
Geçici dosyalar E:\\yzmakaleuretimskill\\.tmp altında (C: yazılmaz); test sonunda silinir.
"""
import os
import platform
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"
if platform.system() == "Windows":
    import ctypes
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL

import copy  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

TESTLER = Path(__file__).resolve().parent
WS = TESTLER.parents[1]
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402
import optuna  # noqa: E402
from optuna.trial import TrialState  # noqa: E402

import b2_tpe as B  # noqa: E402
import butce_doldurucu as BD  # noqa: E402
import istatistik as S  # noqa: E402
import pareto as P  # noqa: E402

TMP_KOK = Path(r"E:\yzmakaleuretimskill\.tmp")
SAHTE_TABLO = WS / "scripts" / "sablonlar" / "butce_kalibrasyon.SAHTE.json"
N_B2_TEST = 100   # → 25 deneme (20 rastgele başlangıç + 5 TPE) + 50 doğrulama
T_TEST = 60.0


def gecici():
    TMP_KOK.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="b2test_", dir=str(TMP_KOK)))


def surucu(kok, calisma="SAHTE_t", n_b2=N_B2_TEST, tohum=B.TPE_TOHUM, kosucu=None, **kw):
    runs = kok / "ws" / "runs"
    return B.Surucu(calisma, n_b2, T_TEST, SAHTE_TABLO, "sahte", tohum=tohum, sonuc_kok=kok / "b2",
                    kosucu=kosucu or B.SahteKosucu(runs), runs_kok=runs, **kw)


def kos(kok, **kw):
    s = surucu(kok, **kw)
    try:
        rc = s.calis()
    finally:
        s.kapat()
    return rc


class _DonukCalisma:
    """load_study sonucu (deneme listesi + user_attrs) — bağlantı hemen kapatılır (Windows sqlite kilidi)."""

    def __init__(self, st):
        self._t = st.get_trials()
        self.user_attrs = dict(st.user_attrs)

    def get_trials(self):
        return list(self._t)


def tamamlananlar(kok, calisma="SAHTE_t"):
    stor = optuna.storages.RDBStorage("sqlite:///" + str((kok / "b2" / f"{calisma}.db").resolve()).replace("\\", "/"))
    try:
        st = _DonukCalisma(optuna.load_study(study_name=calisma, storage=stor))
    finally:
        stor.engine.dispose()
    tr = sorted([t for t in st.get_trials() if t.state == TrialState.COMPLETE], key=lambda t: t.user_attrs["k"])
    return st, tr


def dondurulmus(kok, calisma="SAHTE_t"):
    return json.loads((kok / "b2" / calisma / "dondurulmus.json").read_text(encoding="utf-8"))


# ═════════════════════ bütçe doldurucu ═════════════════════
class A_ButceDoldurucu(unittest.TestCase):
    def test_doldur_cekirdek_ve_hata(self):
        self.assertAlmostEqual(BD.doldur(60, 3, 5.59), 57 / 5.59, places=12)
        self.assertEqual(BD.adim_doldur(60, 3, 0.13), math.floor(57 / 0.13))
        with self.assertRaises(BD.ButceHatasi):
            BD.doldur(3, 3, 1)
        with self.assertRaises(BD.ButceHatasi):
            BD.doldur(10, 1, 0)

    def test_epoch_doldur_sahte_tablo(self):
        tb = BD.KalibrasyonTablosu.yukle(SAHTE_TABLO)
        self.assertTrue(tb.sahte)
        r = BD.epoch_doldur(60, tb, 1.0, 1024, 2, 45000, 5000)
        self.assertEqual(r["adim_per_epoch"], 43)
        self.assertAlmostEqual(r["epoch"], (60 - 3.0) / (0.13 * 43), places=9)
        self.assertEqual(r["adim_toplam"], math.ceil(43 * r["epoch"]))
        self.assertTrue(BD.gecerlilik([r["beklenen_sure_sn"]], 60)["gecerli"])
        with self.assertRaises(BD.KalibrasyonHatasi):   # ekstrapolasyon yok
            BD.epoch_doldur(60, tb, 1.0, 1024, 2, 45000, 7000)
        with self.assertRaises(BD.KalibrasyonHatasi):
            BD.epoch_doldur(60, tb, 1.25, 1024, 2, 45000, 5000)

    def test_gecerlilik_yuzde5_sinirlar(self):
        self.assertTrue(BD.gecerlilik([57.0, 60.0, 63.0], 60)["gecerli"])
        self.assertTrue(BD.gecerlilik([57.0], 60)["gecerli"])
        self.assertTrue(BD.gecerlilik([63.0], 60)["gecerli"])
        self.assertFalse(BD.gecerlilik([63.5, 64.0], 60)["gecerli"])
        self.assertFalse(BD.gecerlilik([56.9], 60)["gecerli"])
        self.assertEqual(BD.gecerlilik([50, 61, 62, 99], 60)["medyan"], 61.5)
        self.assertIsNone(BD.gecerlilik([], 60)["gecerli"])

    def test_kalibrasyon_uydur_bilinen_degerler(self):
        gercek_s = {(1.0, 2): 3.0, (1.0, 0): 1.0, (2.0, 2): 8.0}
        gercek_a = {(1.0, 1024): 0.13, (1.0, 512): 0.07, (2.0, 1024): 0.5}
        olc = []
        for (w, tta, B_, adim) in [(1.0, 2, 1024, 100), (1.0, 2, 1024, 400), (1.0, 0, 1024, 200), (1.0, 2, 512, 300),
                                   (2.0, 2, 1024, 50), (2.0, 2, 1024, 150)]:
            olc.append({"genislik_carpani": w, "batch_size": B_, "tta_level": tta, "n_deger": 5000, "adim": adim,
                        "sure": gercek_s[(w, tta)] + gercek_a[(w, B_)] * adim})
        tb = BD.kalibrasyon_uydur(olc)
        t = BD.KalibrasyonTablosu(tb)
        self.assertFalse(t.sahte)
        for (w, tta), v in gercek_s.items():
            self.assertAlmostEqual(t.t_sabit(w, tta, 5000), v, places=8)
        for (w, B_), v in gercek_a.items():
            self.assertAlmostEqual(t.t_adim(w, B_), v, places=10)
        self.assertLess(tb["artik"]["bagil_maks"], 1e-9)
        with self.assertRaises(BD.KalibrasyonHatasi):   # tek adım sayısı → t_sabit ile t_adim ayrışmaz
            BD.kalibrasyon_uydur([{**olc[0]}, {**olc[0]}])

    def test_olcumleri_oku_maks_sure_filtresi(self):
        """K3-KAL-TESHIS seçenek (i): --maks-sure yalnız açıkça verilince uzun koşumları atar; varsayılan = eski davranış
        (filtre yok, tabloda 'filtre' alanı yok)."""
        import shutil
        import tempfile
        od = Path(tempfile.mkdtemp(prefix="maks_sure_"))
        try:
            runs = od / "runs"
            gercek_s, gercek_a = 2.0, 0.1
            for i, (adim, var) in enumerate([(100, "KAL_a"), (300, "KAL_b"), (2000, "KAL_c"), (500, "BASKA")]):
                d = runs / f"r{i}"
                d.mkdir(parents=True)
                (d / "config.json").write_text(json.dumps({"varyant": var}), encoding="utf-8")
                (d / ".done").write_text(json.dumps({"rc": 0}), encoding="utf-8")
                (d / "metrics.json").write_text(json.dumps({"sure_gecerli": 1, "tta_level": 2, "n_deger": 5000, "adim": adim,
                                                            "egitim_sure_sn": gercek_s + gercek_a * adim}), encoding="utf-8")
                (d / "meta.json").write_text(json.dumps({"hyp_etkin": {"net": {"widths": {"block3": 256}},
                                                                       "opt": {"batch_size": 1024}, "aug": {}}}),
                                             encoding="utf-8")
            hepsi = BD.olcumleri_oku(runs, "^KAL_")
            self.assertEqual(sorted(o["adim"] for o in hepsi), [100, 300, 2000])
            self.assertEqual(BD.olcumleri_oku(runs, "^KAL_", None), hepsi)
            kisa = BD.olcumleri_oku(runs, "^KAL_", maks_sure=50.0)       # 2000 adım = 202 s atılır
            self.assertEqual(sorted(o["adim"] for o in kisa), [100, 300])
            self.assertEqual(len(BD.olcumleri_oku(runs, "^KAL_", maks_sure=32.0)), 2)   # sınır dahil (≤)
            with self.assertRaises(BD.KalibrasyonHatasi):
                BD.olcumleri_oku(runs, "^KAL_", maks_sure=0)
            c0, c1 = od / "t0.json", od / "t1.json"
            self.assertEqual(BD.main(["uydur", "--kok", str(od), "--desen", "^KAL_", "--cikti", str(c0)]), 0)
            self.assertEqual(BD.main(["uydur", "--kok", str(od), "--desen", "^KAL_", "--cikti", str(c1),
                                      "--maks-sure", "50"]), 0)
            t0, t1 = (json.loads(c.read_text(encoding="utf-8")) for c in (c0, c1))
            self.assertNotIn("filtre", t0)
            self.assertEqual(t1["filtre"], {"desen": "^KAL_", "maks_sure_sn": 50.0})
            self.assertEqual(len(t0["olcumler"]), 3)
            self.assertEqual(len(t1["olcumler"]), 2)
            self.assertAlmostEqual(BD.KalibrasyonTablosu(t1).t_adim(1.0, 1024), gercek_a, places=9)
            self.assertAlmostEqual(BD.KalibrasyonTablosu(t1).t_sabit(1.0, 2, 5000), gercek_s, places=8)
        finally:
            shutil.rmtree(od, ignore_errors=True)

    # ---- bellek-uygunluk (ON-KAYIT §3.1-Φ; K3-KAL-TESHIS) ----
    @staticmethod
    def _log(ep_sureleri):
        """rakip stdout tablosu taklidi: ısınma bloğu + ölçülen kümülatif süreler."""
        L = ["|  warmup  |      0  |  4.6  |  0.01  |  0.01  |        |   23.8  |", "-" * 20]
        t = 0.0
        for i, s in enumerate(ep_sureleri):
            t += s
            L.append(f"|       {'0' if i == 0 else ' '}  |      {i}  |  3.7  |  0.2  |  0.2  |        |   {t:.4f}  |")
        L += [f"|          |   eval  |  1.7  |  0.9  |  0.7  |  0.74  |   {t + 1.5:.4f}  |", "-" * 20, "[rakip_kos] ..."]
        return "\n".join(L)

    def _uyg_run(self, runs, ad, veri, w, B_, ep_ms, ayrilan_mb, n=45000, birak=True):
        d = runs / ad
        d.mkdir(parents=True)
        ape = n // B_
        (d / "config.json").write_text(json.dumps({"varyant": ad}), encoding="utf-8")
        (d / ".done").write_text(json.dumps({"rc": 0}), encoding="utf-8")
        (d / "metrics.json").write_text(json.dumps({"n_egitim": n, "adim": ape * len(ep_ms), "sure_gecerli": 1, "tta_level": 2,
                                                    "n_deger": 5000, "egitim_sure_sn": sum(ep_ms) * ape / 1000 + 1.5,
                                                    "gpu_bellek_ayrilan_tepe_mb": ayrilan_mb, "gpu_toplam_mb": 6141.0}),
                                         encoding="utf-8")
        (d / "meta.json").write_text(json.dumps({"veri": {"veri": veri}, "isinma_birak": birak,
                                                 "hyp_etkin": {"net": {"widths": BD.genislikler(w)},
                                                               "opt": {"batch_size": B_}, "aug": {}}}), encoding="utf-8")
        (d / "stdout.log").write_text(self._log([m * ape / 1000 for m in ep_ms]), encoding="utf-8")

    def test_epoch_sureleri_ve_tek_cift(self):
        ep = BD.epoch_sureleri(self._log([14.2, 49.5, 14.2]))
        self.assertEqual([round(x, 4) for x in ep], [14.2, 49.5, 14.2])          # ısınma ve eval hariç, kümülatiften fark
        ms = BD.epoch_ms_adim(ep, 45000, 1024)
        self.assertAlmostEqual(BD.tek_cift_orani(ms), 49.5 / 14.2, places=9)
        self.assertIsNone(BD.tek_cift_orani(ms[:2]))                               # < 3 epoch → değerlendirilemez
        self.assertEqual(len(BD.epoch_ms_adim([10.0, 10.0, 2.0], 45000, 1024, adim=43 * 2 + 9)), 3)

    def test_uygunluk_kurali_esikler_dislanan_kalitim(self):
        od = gecici()
        try:
            runs = od / "runs"
            self._uyg_run(runs, "r1", "cifar100", 1.0, 1024, [125, 124, 124], 2750)    # normal
            self._uyg_run(runs, "r2", "cifar100", 2.0, 1024, [331, 1150, 329], 4000)   # (a) parite
            self._uyg_run(runs, "r3", "cifar100", 2.0, 512, [145, 145, 145], 3000)     # w2 referansı (örnek-başı en hızlı)
            self._uyg_run(runs, "r4", "tinyimagenet32", 2.0, 1024, [540, 538, 537], 4500, n=90000)  # (b) 1.85×
            self._uyg_run(runs, "r5", "tinyimagenet32", 1.0, 1024, [124, 124, 124], 5700, n=90000)  # (c) 0.928·kart
            self._uyg_run(runs, "r6", "cifar100", 1.0, 2048, [284, 284, 284], 3300)    # normal (örnek-başı 1.15×)
            self._uyg_run(runs, "r7", "cifar100", 1.0, 1024, [125, 124, 124, 124, 124, 124], 2750)   # 2. epoch sayısı
            self._uyg_run(runs, "r8", "cifar100", 2.0, 512, [145] * 6, 3000)                         # (tanımlanabilirlik)
            u = BD.uygunluk_tablosu(BD.uygunluk_olcumleri(runs, "^r"))
            U = {(h["veri"], h["genislik_carpani"], h["batch_size"]): h for h in u["hucreler"]}
            self.assertTrue(U[("cifar100", 1.0, 1024)]["uygun"])
            self.assertTrue(U[("cifar100", 1.0, 2048)]["uygun"])
            self.assertTrue(U[("cifar100", 2.0, 512)]["uygun"])
            self.assertFalse(U[("cifar100", 2.0, 1024)]["uygun"])
            self.assertTrue(U[("cifar100", 2.0, 1024)]["neden"][0].startswith("(a)"))
            self.assertFalse(U[("tinyimagenet32", 2.0, 1024)]["uygun"])
            self.assertTrue(any(n.startswith("(b)") for n in U[("tinyimagenet32", 2.0, 1024)]["neden"]))
            self.assertFalse(U[("tinyimagenet32", 1.0, 1024)]["uygun"])
            self.assertTrue(any(n.startswith("(c)") for n in U[("tinyimagenet32", 1.0, 1024)]["neden"]))
            self.assertFalse(U[("cifar100", 2.0, 2048)]["uygun"])                   # varsayılan dışlanan (teşhis T10)
            for v in ("tinyimagenet32", "imagenet32_100"):                           # kalıtım: küçük veride uygun değil → büyükte de
                self.assertFalse(U[(v, 2.0, 2048)]["uygun"])
            self.assertFalse(U[("imagenet32_100", 2.0, 1024)]["uygun"])
            self.assertNotIn(("cifar10", 2.0, 1024), U)                               # aynı boy veri kalıtım almaz
            # geri çekilme: (1) aynı B'de alt genişlik, (2) yoksa B=1024; ölçülmemiş = uygun değil
            self.assertEqual(BD.geri_cekil(u, "cifar100", 1.0, 1024), (1.0, 1024, None))
            w, B_, n = BD.geri_cekil(u, "cifar100", 2.0, 2048)
            self.assertEqual((w, B_), (1.0, 2048))                                  # 1.5×2048 ölçülmedi → 1.0×2048
            self.assertIn("(1)", n)
            w, B_, n = BD.geri_cekil(u, "cifar100", 2.0, 1024)
            self.assertEqual((w, B_), (1.0, 1024))
            with self.assertRaises(BD.UygunlukHatasi):
                BD.geri_cekil(u, "tinyimagenet32", 2.0, 512)                          # Tiny'de uygun hücre yok
            self.assertIn("| cifar100 | 2 | 1024 | HAYIR |", BD.uygunluk_md(u))
            # tabloya gömülü: şema, uygun(), geri_cekil(), epoch_doldur(veri=...) reddi; uygunluk yoksa eski davranış
            sahte = json.loads(SAHTE_TABLO.read_text(encoding="utf-8"))
            t0 = BD.KalibrasyonTablosu(sahte)
            self.assertTrue(t0.uygun("cifar100", 2.0, 2048))
            self.assertEqual(t0.geri_cekil("cifar100", 2.0, 2048), (2.0, 2048, None))
            BD.epoch_doldur(60, t0, 2.0, 2048, 2, 45000, 5000, veri="cifar100")
            t1 = BD.KalibrasyonTablosu(dict(sahte, uygunluk=u))
            with self.assertRaises(BD.UygunlukHatasi):
                BD.epoch_doldur(60, t1, 2.0, 2048, 2, 45000, 5000, veri="cifar100")
            BD.epoch_doldur(60, t1, 2.0, 2048, 2, 45000, 5000)                       # veri=None → denetim yok (eski çağrılar)
            self.assertEqual(t1.geri_cekil("cifar100", 2.0, 1024)[:2], (1.0, 1024))
            with self.assertRaises(BD.KalibrasyonHatasi):                            # bozuk uygunluk şeması reddi
                BD.KalibrasyonTablosu(dict(sahte, uygunluk={"hucreler": [{"veri": "cifar100"}]}))
            # CLI: uydur --uygunluk-desen → gömülü tablo + uygun olmayan hücrenin ölçümü uydurulmaz; hesapla geri çeker
            c = od / "k.json"
            self.assertEqual(BD.main(["uydur", "--kok", str(od), "--desen", "^r[13678]", "--uygunluk-desen", "^r", "--cikti", str(c)]),
                             0)
            k = json.loads(c.read_text(encoding="utf-8"))
            self.assertEqual(k["uygunluk"]["desen"], "^r")
            self.assertEqual(k["uygunluk"]["uydurmadan_atilan"], [])
            c2 = od / "k2.json"
            self.assertEqual(BD.main(["uydur", "--kok", str(od), "--desen", "^r[123678]", "--uygunluk-desen", "^r", "--cikti",
                                      str(c2)]), 0)
            self.assertEqual(json.loads(c2.read_text(encoding="utf-8"))["uygunluk"]["uydurmadan_atilan"], ["r2"])
            self.assertNotIn("uygunluk", json.loads(json.dumps(BD.kalibrasyon_uydur(BD.olcumleri_oku(runs, "^r[13678]")))))
        finally:
            shutil.rmtree(od, ignore_errors=True)

    def test_hesapla_cli_geri_cekilme_R_kartlar(self):
        """R/kartların yolu (`hesapla`): uygunluk gömülü tabloda uygun olmayan hücre ön-kayıtlı geri çekilmeyle doldurulur
        (çıktıda istenen/etkin/geri_cekilme); --geri-cekme-yok ile rc=4; uygunluksuz tabloda çıktı şeması eski."""
        import contextlib
        import io
        od = gecici()
        try:
            sahte = json.loads(SAHTE_TABLO.read_text(encoding="utf-8"))
            u = {"hucreler": [{"veri": "cifar100", "genislik_carpani": w, "batch_size": b, "uygun": (w, b) != (2.0, 2048),
                               "neden": []} for w in (0.75, 1.0, 1.5, 2.0) for b in (512, 1024, 2048)]}
            y = od / "t.json"
            y.write_text(json.dumps(dict(sahte, uygunluk=u)), encoding="utf-8")
            arg = ["hesapla", "--T", "100", "--kalibrasyon", str(y), "--genislik", "2", "--batch", "2048", "--veri", "cifar100"]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(BD.main(arg), 0)
            r = json.loads(out.getvalue())
            self.assertEqual(r["etkin"], {"genislik_carpani": 1.5, "batch_size": 2048})
            self.assertIn("geri çekilme (1)", r["geri_cekilme"])
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(BD.main(arg + ["--geri-cekme-yok"]), 4)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(BD.main(["hesapla", "--T", "100", "--kalibrasyon", str(SAHTE_TABLO), "--genislik", "2",
                                          "--batch", "2048"]), 0)
            self.assertNotIn("etkin", json.loads(out.getvalue()))
        finally:
            shutil.rmtree(od, ignore_errors=True)

    def test_b2_etkin_params_geri_cekilme(self):
        sahte = json.loads(SAHTE_TABLO.read_text(encoding="utf-8"))
        p = dict(B.B0, genislik_carpani=2.0, batch_size=2048)
        q, gc = B.etkin_params(BD.KalibrasyonTablosu(sahte), "cifar100", p)          # uygunluk yok → aynen
        self.assertEqual((q, gc), (p, None))
        u = {"hucreler": [{"veri": "cifar100", "genislik_carpani": w, "batch_size": b, "uygun": (w, b) != (2.0, 2048), "neden": []}
                          for w in (0.75, 1.0, 1.5, 2.0) for b in (512, 1024, 2048)]}
        q, gc = B.etkin_params(BD.KalibrasyonTablosu(dict(sahte, uygunluk=u)), "cifar100", p)
        self.assertEqual((q["genislik_carpani"], q["batch_size"]), (1.5, 2048))
        self.assertEqual(gc["onerilen"], {"genislik_carpani": 2.0, "batch_size": 2048})
        self.assertEqual({k: v for k, v in q.items() if k not in ("genislik_carpani", "batch_size")},
                         {k: v for k, v in p.items() if k not in ("genislik_carpani", "batch_size")})

    def test_genislik_carpani(self):
        self.assertEqual(BD.genislikler(1.0), {"block1": 64, "block2": 256, "block3": 256})
        self.assertEqual(BD.genislikler(0.75), {"block1": 48, "block2": 192, "block3": 192})
        self.assertEqual(BD.genislikler(2.0), {"block1": 128, "block2": 512, "block3": 512})


# ═════════════════════ B2 bütçe sayımı ═════════════════════
class B_B2Butce(unittest.TestCase):
    def test_deneme_sayisi(self):
        self.assertEqual(B.deneme_sayisi(100), 25)
        self.assertEqual(B.deneme_sayisi(70), 10)
        self.assertEqual(B.deneme_sayisi(350), 150)
        self.assertEqual(B.deneme_sayisi(455), 203)   # (455−50)/2 = 202.5 → yukarı (cömertlik yönü)
        self.assertEqual(B.deneme_sayisi(456), 203)
        with self.assertRaises(ValueError):
            B.deneme_sayisi(69)

    def test_pareto_pay_oran_ve_yuvarlama(self):
        # 2026-10-14 GÜNCELLEME (gerekçe): pareto_pay'in varsayılanı artık taban=70 (şef KARARI, ON-KAYIT §2.3 / B2-KURULUM §6-6).
        # Bu test oran + yuvarlama mekaniğini (tabansız) sınar → beklenen değerler DEĞİŞMEDEN `taban=0` (= eski davranış) ile koşar.
        G = [30.0, 60.0, 120.0]
        dev = [29.0] * 6 + [31.0] * 4 + [58.0] * 20 + [63.0] * 5 + [119.0] * 3 + [125.0] * 2
        r = B.pareto_pay(400, dev, G, taban=0)
        self.assertEqual(r["dev_sayim"], [10, 25, 5])
        self.assertEqual(r["pay"], [100, 250, 50])
        self.assertEqual(r["yetersiz"], [120.0])          # 50 < 70 → tek başına TPE+10×5 yapılamaz (bayrak)
        r = B.pareto_pay(455, dev, G, taban=0)             # 113.75 / 284.375 / 56.875
        self.assertEqual(r["pay"], [114, 285, 57])
        self.assertEqual(r["toplam"], 456)
        r = B.pareto_pay(455, dev, G, yuvarlama="hamilton", taban=0)
        self.assertEqual(r["pay"], [114, 284, 57])
        self.assertEqual(r["toplam"], 455)

    DEV_10_25_5 = [29.0] * 6 + [31.0] * 4 + [58.0] * 20 + [63.0] * 5 + [119.0] * 3 + [125.0] * 2

    def test_pareto_pay_taban_57_70(self):
        """KARAR (a): 0 < pay < 70 → 70; toplam N_dev'i aşabilir, fazlalık `taban_ek`; yetersiz taban sonrası boş."""
        G = [30.0, 60.0, 120.0]
        r = B.pareto_pay(455, self.DEV_10_25_5, G)                  # varsayılan taban = MIN_N_B2 = 70
        self.assertEqual(r["taban"], 70)
        self.assertEqual(r["pay_tabansiz"], [114, 285, 57])
        self.assertEqual(r["pay"], [114, 285, 70])
        self.assertEqual((r["taban_ek"], r["toplam"]), (13, 469))
        self.assertEqual(r["deneme"], [32, 118, 10])
        self.assertEqual((r["yetersiz"], r["aktarim"]), ([], []))
        r = B.pareto_pay(455, self.DEV_10_25_5, G, yuvarlama="hamilton")
        self.assertEqual((r["pay"], r["toplam"], r["taban_ek"]), ([114, 284, 70], 468, 13))
        r = B.pareto_pay(455, self.DEV_10_25_5, G, taban=100)       # taban parametrik (oran ≥ taban olan nokta dokunulmaz)
        self.assertEqual((r["pay"], r["taban_ek"]), ([114, 285, 100], 43))
        with self.assertRaises(ValueError):
            B.pareto_pay(455, self.DEV_10_25_5, G, taban=-1)

    def test_pareto_pay_taban_sifir_pay_aktarim(self):
        """KARAR (b): dev_sayim = 0 → pay 0, arama YOK, `aktarim` listesinde; `yetersiz`e girmez."""
        G = [30.0, 60.0, 120.0]
        dev = [29.0] * 10 + [58.0] * 30                             # 120 sn'ye hiç geliştirme koşumu yok
        r = B.pareto_pay(200, dev, G)
        self.assertEqual(r["dev_sayim"], [10, 30, 0])
        self.assertEqual(r["pay"], [70, 150, 0])                    # 50 → 70 (taban), 0 → 0 (aktarım)
        self.assertEqual((r["aktarim"], r["yetersiz"], r["taban_ek"], r["toplam"]), ([120.0], [], 20, 220))
        self.assertEqual(r["deneme"], [10, 50, None])
        r0 = B.pareto_pay(200, dev, G, taban=0)                     # eski davranış: 0 ve 50 yetersiz, aktarım yalnız bilgi
        self.assertEqual((r0["pay"], r0["yetersiz"], r0["aktarim"], r0["taban_ek"], r0["toplam"]),
                         ([50, 150, 0], [30.0, 120.0], [120.0], 0, 200))

    def test_pareto_pay_taban0_eski_surumle_ayni(self):
        """taban=0 → yedekteki (karar öncesi) pareto_pay ile ESKİ alanların hepsi birebir aynı (rastgele 200 girdi)."""
        import importlib.util
        yedek = WS / "scripts" / "b2_tpe.py.mühür_karar_oncesi.bak"
        if not yedek.exists():
            self.skipTest("karar öncesi yedek yok")
        from importlib.machinery import SourceFileLoader
        spec = importlib.util.spec_from_loader("b2_tpe_eski", SourceFileLoader("b2_tpe_eski", str(yedek)))
        E = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(E)
        rng = np.random.default_rng(20261014)
        for _ in range(200):
            G = sorted(set(float(x) for x in rng.choice([15, 30, 45, 60, 90, 120, 240], size=rng.integers(1, 5), replace=False)))
            dev = list(np.exp(rng.uniform(np.log(10), np.log(300), size=int(rng.integers(1, 60)))))
            n = int(rng.integers(70, 800))
            for yv in ("tavan", "hamilton"):
                eski, yeni = E.pareto_pay(n, dev, G, yv), B.pareto_pay(n, dev, G, yv, taban=0)
                self.assertEqual(eski, {k: yeni[k] for k in eski})
                self.assertEqual((yeni["taban_ek"], yeni["pay_tabansiz"]), (0, yeni["pay"]))

    def test_pareto_pay_cli_taban(self):
        od = gecici()
        try:
            yol = od / "dev_sureler.json"
            yol.write_text(json.dumps(self.DEV_10_25_5), encoding="utf-8")
            taban = [sys.executable, str(WS / "scripts" / "b2_tpe.py"), "pareto-pay", "--n-b2", "455", "--dev-sureler",
                     str(yol), "--G", "30", "60", "120"]
            ortam = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            r = subprocess.run(taban, capture_output=True, text=True, encoding="utf-8", env=ortam, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            j = json.loads(r.stdout)
            self.assertEqual((j["pay"], j["taban"], j["taban_ek"], j["toplam"]), ([114, 285, 70], 70, 13, 469))
            r = subprocess.run(taban + ["--taban", "0"], capture_output=True, text=True, encoding="utf-8", env=ortam, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            j = json.loads(r.stdout)
            self.assertEqual((j["pay"], j["yetersiz"], j["toplam"]), ([114, 285, 57], [120.0], 456))
        finally:
            shutil.rmtree(od, ignore_errors=True)

    def test_pareto_pay_log_en_yakin_ve_esitlik(self):
        G = [30.0, 60.0, 120.0]
        orta = math.sqrt(30 * 60)                           # geometrik orta: eşitlik → küçük bütçe
        r = B.pareto_pay(100, [orta, 43.0, 41.0, 84.0, 86.0], G)
        self.assertEqual(r["dev_sayim"], [2, 2, 1])         # 42.43→30, 41→30, 43→60, 84→60 (√7200=84.85), 86→120


# ═════════════════════ B2 TPE sürücüsü (sahte amaç) ═════════════════════
class C_B2TPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok = gecici()
        cls.A, cls.Bk, cls.C, cls.D = (cls.kok / x for x in ("A", "B", "C", "D"))
        t = time.time()
        cls.rcA = kos(cls.A)
        cls.sure_tek = time.time() - t
        cls.rcB = kos(cls.Bk)
        # C: deneme k=5'in ikinci seed'inde süreç "ölür" → aynı ayarlarla sürdür
        cls.kesinti_atildi = False
        s = surucu(cls.C, kosucu=B.SahteKosucu(cls.C / "ws" / "runs", kes_at=("_a0005_", 3001)))
        try:
            s.calis()
        except B.SahteKesinti:
            cls.kesinti_atildi = True
        finally:
            s.kapat()
        st, tr = tamamlananlar(cls.C)
        cls.kesinti_aninda_tamam = len(tr)
        cls.rcC = kos(cls.C)
        cls.rcD = kos(cls.D, tohum=B.TPE_TOHUM + 1, n_b2=70)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def test_rc_sifir(self):
        self.assertEqual((self.rcA, self.rcB, self.rcC, self.rcD), (0, 0, 0, 0))

    def test_tpe_determinizm_ayni_tohum_ayni_oneri_dizisi(self):
        _, a = tamamlananlar(self.A)
        _, b = tamamlananlar(self.Bk)
        self.assertEqual(len(a), 25)
        self.assertEqual([t.params for t in a], [t.params for t in b])
        self.assertEqual([t.value for t in a], [t.value for t in b])
        self.assertEqual(dondurulmus(self.A)["konfig_ozet"], dondurulmus(self.Bk)["konfig_ozet"])
        _, d = tamamlananlar(self.D)                       # farklı tohum → farklı dizi (deneme 0 = B0 her ikisinde)
        self.assertEqual(d[0].params, a[0].params)
        self.assertNotEqual([t.params for t in d[1:10]], [t.params for t in a[1:10]])

    def test_tpe_sampler_ayarlari(self):
        s = surucu(self.A)
        try:
            smp = s._sampler(21)
            self.assertIsInstance(smp, optuna.samplers.TPESampler)
            self.assertTrue(smp._multivariate)
            self.assertEqual(smp._n_startup_trials, 20)
            self.assertIsInstance(s.study.pruner, optuna.pruners.NopPruner)  # budama YOK
            self.assertEqual(s.study.user_attrs["ayarlar"]["arama_seedleri"], [3000, 3001])
        finally:
            s.kapat()
        st, a = tamamlananlar(self.A)
        self.assertEqual(len(a[0].params), 15)
        self.assertTrue(all(len(t.intermediate_values) == 0 for t in a))  # budama/ara rapor yok

    def test_deneme0_B0_receti(self):
        st, a = tamamlananlar(self.A)
        t0 = min(st.get_trials(), key=lambda t: t.number)
        self.assertEqual(t0.number, 0)
        self.assertEqual(t0.user_attrs.get("b0_receti"), True)
        self.assertEqual(t0.params, B.B0)
        h = t0.user_attrs["hyp"]
        self.assertEqual(h["net"]["widths"], {"block1": 64, "block2": 256, "block3": 256})
        self.assertEqual((h["opt"]["lr"], h["opt"]["momentum"], h["opt"]["weight_decay"], h["opt"]["label_smoothing"],
                          h["opt"]["batch_size"], h["opt"]["head_lr_mult"], h["aug"]["cutout"], h["net"]["tta_level"]),
                         (11.5, 0.85, 0.0153, 0.2, 1024, 1.0, 0, 2))
        tb = BD.KalibrasyonTablosu.yukle(SAHTE_TABLO)
        self.assertAlmostEqual(h["opt"]["train_epochs"], BD.epoch_doldur(T_TEST, tb, 1.0, 1024, 2, 45000, 5000)["epoch"])

    def test_epoch_serbest_degil_butce_doldurucudan(self):
        st, a = tamamlananlar(self.A)
        tb = BD.KalibrasyonTablosu.yukle(SAHTE_TABLO)
        for t in a:
            p = t.params
            self.assertNotIn("train_epochs", p)
            e = BD.epoch_doldur(T_TEST, tb, p["genislik_carpani"], p["batch_size"], p["tta_level"], 45000, 5000, p["cutout"])
            self.assertAlmostEqual(t.user_attrs["hyp"]["opt"]["train_epochs"], e["epoch"], places=12)
            self.assertTrue(t.user_attrs["sure_denetim"]["gecerli"])

    def test_her_deneme_iki_seed_ortalama(self):
        st, a = tamamlananlar(self.A)
        for t in a:
            self.assertEqual(len(t.user_attrs["val_acc_seed"]), 2)
            self.assertAlmostEqual(t.value, float(np.mean(t.user_attrs["val_acc_seed"])), places=15)
            seeds = sorted(json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))["seed"]
                           for d in t.user_attrs["run_dir"])
            self.assertEqual(seeds, ["3000", "3001"])

    def test_durdur_devam_ayni_sonuc(self):
        self.assertTrue(self.kesinti_atildi)
        self.assertEqual(self.kesinti_aninda_tamam, 5)
        st, c = tamamlananlar(self.C)
        _, a = tamamlananlar(self.A)
        self.assertEqual([t.params for t in c], [t.params for t in a])
        self.assertEqual([t.value for t in c], [t.value for t in a])
        self.assertEqual(dondurulmus(self.C)["konfig_ozet"], dondurulmus(self.A)["konfig_ozet"])
        self.assertAlmostEqual(dondurulmus(self.C)["yedi_ort"], dondurulmus(self.A)["yedi_ort"], places=15)
        fail = [t for t in st.get_trials() if t.state == TrialState.FAIL]
        self.assertEqual(len(fail), 1)
        self.assertIn("kesinti", fail[0].user_attrs["neden"])
        runs = [p for p in (self.C / "ws" / "runs").iterdir() if "_a0005_" in p.name]
        # tamamlanmış seed 3000 dizini YENİDEN KULLANILDI (tek dizin); kesilen 3001 bir kez koşuldu
        self.assertEqual(sorted(p.name.split("_s")[-1].split("-")[0] for p in runs), ["3000", "3001"])
        self.assertEqual(len(list((self.C / "ws" / "runs").glob("*_s*-*"))), len(list((self.A / "ws" / "runs").glob("*_s*-*"))))

    def test_dogrulama_10x5_ve_dondurma(self):
        runs = self.A / "ws" / "runs"
        v = [json.loads((p / "config.json").read_text(encoding="utf-8")) for p in runs.iterdir() if "_v_" in p.name]
        self.assertEqual(len(v), 50)
        self.assertEqual(len({c["varyant"] for c in v}), 10)
        self.assertEqual({c["seed"] for c in v}, {str(s) for s in B.DOGRULAMA_SEEDLERI})
        self.assertFalse({int(c["seed"]) for c in v} & set(B.ARAMA_SEEDLERI))   # taze seed
        d = dondurulmus(self.A)
        self.assertEqual(len(d["dogrulama"]), 10)
        self.assertEqual(len(d["yedi_seed"]), 7)
        self.assertAlmostEqual(d["yedi_ort"], max(s["yedi_ort"] for s in d["dogrulama"]))
        st, a = tamamlananlar(self.A)
        ilk10 = [t.user_attrs["konfig_ozet"] for t in sorted(a, key=lambda t: (-t.value, t.number))][:10]
        self.assertEqual([s["konfig_ozet"] for s in d["dogrulama"]], ilk10)
        bt = d["butce"]
        self.assertEqual((bt["degerlendirme_arama"], bt["degerlendirme_dogrulama"], bt["n_b2_gerceklesen"]), (50, 50, 100))
        with open(self.A / "b2" / "SAHTE_t" / "dogrulama.csv", encoding="utf-8") as f:
            self.assertEqual(sum(int(r["donmus"]) for r in csv.DictReader(f)), 1)

    def test_kuyruk_izle_uyumu(self):
        """Sürücünün kuyruk taklidi SK/kuyruk.py izle ile (değiştirilmeden) okunur → KUYRUK-BİTTİ, rc=0."""
        kuyruk = B.SK / "kuyruk.py"
        if not kuyruk.exists():
            self.skipTest("SK/kuyruk.py yok")
        r = subprocess.run([sys.executable, str(kuyruk), "--kok", str(self.A / "ws"), "izle", "b2-SAHTE_t", "--aralik", "1"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("KUYRUK-BİTTİ b2-SAHTE_t", r.stdout)
        self.assertEqual(r.stdout.count("BİTTİ B2_SAHTE_t_"), 100)


class D_B2Kenar(unittest.TestCase):
    def setUp(self):
        self.kok = gecici()

    def tearDown(self):
        shutil.rmtree(self.kok, ignore_errors=True)

    def test_butce_disi_durur_sayilmaz_sonra_yeniden_kosar(self):
        k1 = B.SahteKosucu(self.kok / "ws" / "runs", sure_carpani={"_a0003_": 1.20})
        self.assertEqual(kos(self.kok, n_b2=70, kosucu=k1), 4)
        st, tr = tamamlananlar(self.kok)
        self.assertEqual(len(tr), 3)
        f = [t for t in st.get_trials() if t.state == TrialState.FAIL]
        self.assertEqual(len(f), 1)
        self.assertIn("butce_disi", f[0].user_attrs["neden"])
        done = json.loads((self.kok / "ws" / "runs" / "kuyruklar" / "b2-SAHTE_t.KUYRUK.done").read_text(encoding="utf-8"))
        self.assertEqual(done["durduruldu_asama"], "b2-durdu-rc4")
        self.assertEqual(kos(self.kok, n_b2=70, kalibrasyon_yenilendi=True), 0)
        st, tr = tamamlananlar(self.kok)
        self.assertEqual(len(tr), 10)
        a3 = [p for p in (self.kok / "ws" / "runs").iterdir() if "_a0003_" in p.name]
        self.assertEqual(len(a3), 4)                       # reddedilen 2 dizin yeniden kullanılmadı → 2 yeni koşum
        self.assertEqual(dondurulmus(self.kok)["butce"]["kesinti_veya_butce_disi"], 1)

    def test_gercek_kip_onucus_ve_komut(self):
        with self.assertRaises(B.Durdur) as c:             # SAHTE tablo gerçek kipte REDDEDİLİR
            B.Surucu("c100_T60", 100, 60, SAHTE_TABLO, "gercek", sonuc_kok=self.kok / "b2")
        self.assertEqual(c.exception.rc, 2)
        olc = json.loads(SAHTE_TABLO.read_text(encoding="utf-8"))
        olc["durum"] = "OLCULMUS"
        tyol = self.kok / "tablo.json"
        tyol.write_text(json.dumps(olc), encoding="utf-8")
        with self.assertRaises(B.Durdur) as c:             # birleşik varyant yoksa başlamaz
            B.Surucu("c100_T60", 100, 60, tyol, "gercek", sonuc_kok=self.kok / "b2", varyant_yolu="varyantlar/YOK/x.py")
        self.assertEqual(c.exception.rc, 2)
        with self.assertRaises(B.Durdur):                  # sahte kipte gerçek ad yasak
            B.Surucu("c100_T60", 100, 60, SAHTE_TABLO, "sahte", sonuc_kok=self.kok / "b2")
        g = B.GercekKosucu(WS, "varyantlar/B2_birlesik/airbench94_b2.py", "cifar100", self.kok / "hyp")
        ist = {"varyant": "B2_c100_a0001_abc", "seed": 3000, "params": dict(B.B0), "kuyruk": "b2-c100", "etiket": "e"}
        k = g.komut(ist, self.kok / "hyp" / "x.json")
        i = k.index("--")
        self.assertTrue(k[1].endswith("kosum.py"))
        for bayrak in ("--gpu-zorunlu", "--kuyruk", "--zaman-siniri-dk", "--kural"):
            self.assertIn(bayrak, k[:i])
        alt = k[i + 1:]
        self.assertTrue(alt[1].endswith("rakip_kos.py"))
        for a, b in (("--bolum", "val"), ("--cihaz", "cuda"), ("--veri", "cifar100"), ("--betik", "airbench94"),
                     ("--norm", "kaynak"), ("--isinma-epoch", "1"), ("--seed", "3000"), ("--cikti", "{RUN_DIR}")):
            self.assertEqual(alt[alt.index(a) + 1], b)
        self.assertIn("--isinma", alt)
        self.assertIn("--isinma-birak", alt)        # ON-KAYIT §8, şef kararı 2026-10-19 (K3-KAL-TESHIS)
        self.assertFalse([x for x in alt if x.startswith("--") and "test" in x])
        self.assertNotIn("test", alt)
        self.assertFalse(json.loads(k[k.index("--kural") + 1])["nan_kes"])

    def test_ayar_degisikligi_surdurmede_reddedilir(self):
        self.assertEqual(kos(self.kok, n_b2=70), 0)
        with self.assertRaises(B.Durdur) as c:
            surucu(self.kok, n_b2=72)
        self.assertEqual(c.exception.rc, 2)
        with self.assertRaises(B.Durdur):
            surucu(self.kok, n_b2=70, tohum=1)


# ═════════════════════ --ek-baslangic (KARAR c: ½T/2T'de T_94 donmuş konfig = 2. başlangıç) ═════════════════════
class G_EkBaslangic(unittest.TestCase):
    """Sahte kip. E1 = T_94 benzeri sahte arama (n_b2=70) → dondurulmus.json (bu sahte yüzeyde B0 kazanır → donmuş = B0).
    'donmus_alt' = E1'in doğrulama listesindeki B0'dan FARKLI ilk gerçek aranmış konfig (dondurulmus.json biçiminde).
    E2 = donmus_alt ile --ek-baslangic (farklı TPE tohumu: E1'in rastgele başlangıç denemeleriyle çakışmasın); E3 = E2 + k=1'in
    2. seed'inde kesinti → sürdürme; E4 = E1'in donmuş (= B0) dosyasıyla --ek-baslangic → B0 ile özdeş, yeniden enqueue YOK."""
    TOHUM2 = B.TPE_TOHUM + 7

    @classmethod
    def setUpClass(cls):
        cls.kok = gecici()
        cls.E1, cls.E2, cls.E3, cls.E4 = (cls.kok / x for x in ("E1", "E2", "E3", "E4"))
        cls.rcE1 = kos(cls.E1, n_b2=70)
        cls.donmus_b0 = cls.E1 / "b2" / "SAHTE_t" / "dondurulmus.json"
        d = json.loads(cls.donmus_b0.read_text(encoding="utf-8"))
        alt = next(s for s in d["dogrulama"] if s["params"] != B.B0)
        cls.donmus = cls.kok / "donmus_alt.json"
        cls.donmus.write_text(json.dumps({**{k: d[k] for k in ("calisma", "kip", "veri", "T")}, "konfig_ozet": alt["konfig_ozet"],
                                          "params": alt["params"]}), encoding="utf-8")
        cls.rcE2 = kos(cls.E2, n_b2=70, tohum=cls.TOHUM2, ek_baslangic=cls.donmus)
        cls.kesinti = False
        s = surucu(cls.E3, n_b2=70, tohum=cls.TOHUM2, ek_baslangic=cls.donmus,
                   kosucu=B.SahteKosucu(cls.E3 / "ws" / "runs", kes_at=("_a0001_", 3001)))
        try:
            s.calis()
        except B.SahteKesinti:
            cls.kesinti = True
        finally:
            s.kapat()
        cls.rcE3 = kos(cls.E3, n_b2=70, tohum=cls.TOHUM2, ek_baslangic=cls.donmus)
        cls.rcE4 = kos(cls.E4, n_b2=70, ek_baslangic=cls.donmus_b0)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def _yaz(self, ad, params, **ust):
        yol = self.kok / f"{ad}.json"
        yol.write_text(json.dumps({"kip": "sahte", "calisma": "SAHTE_x", "konfig_ozet": "elle", "veri": "cifar100", "T": 60.0,
                                   **ust, "params": params}),
                       encoding="utf-8")
        return yol

    def test_rc_sifir(self):
        self.assertEqual((self.rcE1, self.rcE2, self.rcE3, self.rcE4), (0, 0, 0, 0))

    def test_deneme0_B0_deneme1_donmus_konfig(self):
        d = json.loads(self.donmus.read_text(encoding="utf-8"))
        self.assertNotEqual(d["params"], B.B0)                      # anlamlı sınama: donmuş ≠ B0
        st, tr = tamamlananlar(self.E2)
        t0, t1 = tr[0], tr[1]
        self.assertEqual((t0.user_attrs["k"], t1.user_attrs["k"]), (0, 1))
        self.assertEqual((t0.number, t1.number), (0, 1))
        self.assertEqual(t0.params, B.B0)
        self.assertTrue(t0.user_attrs.get("b0_receti"))
        self.assertEqual(t1.params, d["params"])
        self.assertTrue(t1.user_attrs.get("ek_baslangic"))
        self.assertEqual(t1.user_attrs.get("ek_kaynak_ozet"), d["konfig_ozet"])
        tb = BD.KalibrasyonTablosu.yukle(SAHTE_TABLO)               # epoch yeni T'de doldurucudan (konfigde epoch yok)
        p = t1.params
        self.assertAlmostEqual(t1.user_attrs["hyp"]["opt"]["train_epochs"],
                               BD.epoch_doldur(T_TEST, tb, p["genislik_carpani"], p["batch_size"], p["tta_level"], 45000,
                                               5000, p["cutout"])["epoch"], places=12)
        self.assertFalse(any(t.user_attrs.get("ek_baslangic") for t in tr[2:]))
        a = st.user_attrs["ayarlar"]
        self.assertEqual(a["ek_baslangic"], d["params"])
        self.assertEqual(a["ek_baslangic_bilgi"]["kaynak_konfig_ozet"], d["konfig_ozet"])
        self.assertFalse(a["ek_baslangic_bilgi"]["b0_ile_ozdes"])

    def test_butce_sayimi_degismez(self):
        _, tr = tamamlananlar(self.E2)
        self.assertEqual(len(tr), B.deneme_sayisi(70))               # 10 deneme (ek deneme bunlardan biri)
        self.assertEqual(len({t.user_attrs["konfig_ozet"] for t in tr}), 10)
        bt = dondurulmus(self.E2)["butce"]
        self.assertEqual((bt["degerlendirme_arama"], bt["degerlendirme_dogrulama"], bt["n_b2_gerceklesen"]), (20, 50, 70))
        self.assertEqual(json.loads((self.E2 / "ws" / "runs" / "kuyruklar" / "b2-SAHTE_t.baslat.json")
                                    .read_text(encoding="utf-8"))["toplam"], 70)

    def test_donmus_B0_ile_ozdes_ise_yeniden_eklenmez(self):
        """E1'in donmuş konfigü = B0 → k=1'de enqueue YOK (aynı noktayı 2. kez ölçmek bilgi eklemez, doğrulama 9×5'e düşerdi):
        E4, ek'siz E1 ile birebir aynı öneri dizisini üretir; ayar DB'de yine kayıtlı (sürdürme denetimi için)."""
        st, e4 = tamamlananlar(self.E4)
        _, e1 = tamamlananlar(self.E1)
        self.assertEqual([t.params for t in e4], [t.params for t in e1])
        self.assertFalse(any(t.user_attrs.get("ek_baslangic") for t in e4))
        self.assertEqual(dondurulmus(self.E4)["butce"]["n_b2_gerceklesen"], 70)
        a = st.user_attrs["ayarlar"]
        self.assertEqual(a["ek_baslangic"], B.B0)
        self.assertTrue(a["ek_baslangic_bilgi"]["b0_ile_ozdes"])

    def test_kesinti_sonrasi_ek_deneme_ayni(self):
        self.assertTrue(self.kesinti)
        st, c = tamamlananlar(self.E3)
        _, e2 = tamamlananlar(self.E2)
        self.assertEqual([t.params for t in c], [t.params for t in e2])
        self.assertEqual([t.value for t in c], [t.value for t in e2])
        fail = [t for t in st.get_trials() if t.state == TrialState.FAIL]
        self.assertEqual(len(fail), 1)
        self.assertIn("kesinti", fail[0].user_attrs["neden"])
        self.assertEqual(sum(1 for t in c if t.user_attrs.get("ek_baslangic")), 1)

    def test_surdurmede_farkli_deger_rc2(self):
        d = json.loads(self.donmus.read_text(encoding="utf-8"))
        baska = self._yaz("baska", {**d["params"], "lr": 20.0})
        for ad, kw in (("farkli_donmus_konfig", {"ek_baslangic": baska}), ("eksiz_surdurme", {})):
            with self.subTest(ad=ad):
                with self.assertRaises(B.Durdur) as c:
                    surucu(self.E2, n_b2=70, tohum=self.TOHUM2, **kw)
                self.assertEqual(c.exception.rc, 2)
                self.assertIn("ek_baslangic", c.exception.neden)
        with self.assertRaises(B.Durdur) as c:                       # ek'siz çalışmayı ek'le sürdürme
            surucu(self.E1, n_b2=70, ek_baslangic=self.donmus)
        self.assertEqual(c.exception.rc, 2)
        self.assertIn("ek_baslangic", c.exception.neden)
        for ad, v in (("veri_farkli", "tinyimagenet32"), ("veri_yok", None)):   # şef (5): veri ZORLANIR — sürdürmede de
            with self.subTest(ad=ad):
                j = json.loads(self.donmus.read_text(encoding="utf-8"))
                if v is None:
                    j.pop("veri")
                else:
                    j["veri"] = v
                yol = self.kok / f"{ad}.json"
                yol.write_text(json.dumps(j), encoding="utf-8")
                with self.assertRaises(B.Durdur) as c:
                    surucu(self.E2, n_b2=70, tohum=self.TOHUM2, ek_baslangic=yol)
                self.assertEqual(c.exception.rc, 2)
                self.assertIn("veri alanı", c.exception.neden)
        kopya = self.kok / "kopya_donmus.json"                       # aynı değer, farklı yol → kabul (yol serbest)
        shutil.copy(self.donmus, kopya)
        s = surucu(self.E2, n_b2=70, tohum=self.TOHUM2, ek_baslangic=kopya)
        s.kapat()

    def test_uzay_disi_ve_aralik_disi_rc2(self):
        b0 = dict(B.B0)
        kotu = {"uzay_disi_anahtar": {**b0, "train_epochs": 9.9},
                "eksik_anahtar": {k: v for k, v in b0.items() if k != "cutout"},
                "surekli_aralik_disi": {**b0, "lr": 11.5 * 4 + 0.01},
                "surekli_sonlu_degil": {**b0, "momentum": float("nan")},
                "kategorik_disi": {**b0, "batch_size": 4096},
                "kategorik_tur": {**b0, "norm": 1},
                "bool": {**b0, "tta_level": True}}
        for ad, p in kotu.items():
            with self.subTest(ad=ad):
                yol = self._yaz(ad, p)
                with self.assertRaises(B.Durdur) as c:
                    surucu(self.kok / f"kotu_{ad}", n_b2=70, ek_baslangic=yol)
                self.assertEqual(c.exception.rc, 2)
                self.assertFalse((self.kok / f"kotu_{ad}" / "b2" / "SAHTE_t.db").exists())   # çalışma OLUŞMADI
        p, _ = B.ek_baslangic_yukle(self._yaz("int_kat", {**b0, "genislik_carpani": 1, "lr": 46}))  # 1 → 1.0; üst uç (46) dahil
        self.assertEqual((p["genislik_carpani"], p["lr"]), (1.0, 46.0))
        with self.assertRaises(B.Durdur) as c:                       # gerçek kipte SAHTE donmuş dosya reddi
            B.ek_baslangic_yukle(self.donmus, "gercek")
        self.assertEqual(c.exception.rc, 2)
        self.assertIn("SAHTE", c.exception.neden)
        with self.assertRaises(B.Durdur) as c:                       # şef (5): yeni çalışmada veri uyuşmazlığı → rc=2, DB yok
            surucu(self.kok / "kotu_veri", n_b2=70, ek_baslangic=self._yaz("veri_tiny", b0, veri="tinyimagenet32"))
        self.assertEqual(c.exception.rc, 2)
        self.assertIn("veri alanı", c.exception.neden)
        self.assertFalse((self.kok / "kotu_veri" / "b2" / "SAHTE_t.db").exists())
        p, _ = B.ek_baslangic_yukle(self._yaz("veri_tiny_ok", b0, veri="tinyimagenet32"), veri="tinyimagenet32")
        self.assertEqual(p, B.B0)
        yol = self._yaz("cli_aralik_disi", {**b0, "weight_decay": 1.0})
        rc = B.main(["ara", "--kip", "sahte", "--calisma", "SAHTE_cli", "--n-b2", "70", "--T", "60", "--kalibrasyon",
                     str(SAHTE_TABLO), "--sonuc-kok", str(self.kok / "cli"), "--ek-baslangic", str(yol)])
        self.assertEqual(rc, 2)
        self.assertFalse((self.kok / "cli" / "SAHTE_cli.db").exists())


# ═════════════════════ b2_aktarim.py (şef 2026-10-14: aktarım noktaları + B2-aktarım komut üreticisi) ═════════════════════
class I_B2HedefMaske(unittest.TestCase):
    """B2-hedef 'yalnız konsol maskesi' (şef kararı 2026-10-19; ON-KAYIT §1): hedef veride doğruluk yalnız optuna DB'sinde ve
    koşum metrics.json'da; denemeler.csv / dogrulama.csv / dondurulmus.json / durum çıktısı maskeli; dondurma ve aktarım yalnız
    params (= params_etkin) okur; gerçek kip komutu --konsol-maske taşır (CIFAR-100'de taşımaz)."""

    @classmethod
    def setUpClass(cls):
        cls.kok = gecici()
        cls.rc = kos(cls.kok, n_b2=70, veri="tinyimagenet32")
        cls.dir = cls.kok / "b2" / "SAHTE_t"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def test_dosyalar_maskeli_db_dolu(self):
        self.assertEqual(self.rc, 0)
        with open(self.dir / "denemeler.csv", encoding="utf-8") as f:
            satir = list(csv.DictReader(f))
        self.assertTrue(satir and all(r["deger"] in ("***", "") for r in satir))
        self.assertTrue(any(r["deger"] == "***" for r in satir))
        with open(self.dir / "dogrulama.csv", encoding="utf-8") as f:
            dg = list(csv.DictReader(f))
        self.assertTrue(dg and all(r[k] == "***" for r in dg for k in ("arama_ort", "dogrulama_ort", "yedi_ort", "yedi_std")))
        d = json.loads((self.dir / "dondurulmus.json").read_text(encoding="utf-8"))
        self.assertTrue(d["dogruluk_maskeli"])
        self.assertNotIn("yedi_ort", d)
        self.assertNotIn("yedi_seed", d)
        self.assertFalse([k for s in d["dogrulama"] for k in s if k in B.DOGRULAMA_DOGRULUK_ALANLARI])
        self.assertNotIn("val_acc", json.dumps(d))
        st = optuna.load_study(study_name="SAHTE_t", storage="sqlite:///" + str((self.kok / "b2" / "SAHTE_t.db").resolve()).replace("\\", "/"))
        self.assertTrue(all(isinstance(t.value, float) for t in st.trials if t.state == TrialState.COMPLETE))   # DB'de doğruluk var
        self.assertTrue(st.user_attrs["ayarlar"]["maske"])
        donmus_t = next(t for t in st.trials if t.user_attrs.get("konfig_ozet") == d["konfig_ozet"])
        self.assertEqual(d["params"], donmus_t.user_attrs["params_etkin"])           # dondurma yalnız params_etkin
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            B.durum_yaz("SAHTE_t", self.kok / "b2")
        self.assertIn("en iyi arama değeri ***", out.getvalue())
        self.assertNotRegex(out.getvalue(), r"değeri 0\.\d")

    def test_aktarim_maskeli_donmusu_okur(self):
        import b2_aktarim as A
        d = self.dir / "dondurulmus.json"
        rc = A.main(["--donmus", str(d), "--T", "150", "--kalibrasyon", str(SAHTE_TABLO), "--veri", "tinyimagenet32",
                     "--seedler", "1000", "--cikti", str(self.kok / "akt" / "t.jsonl"), "--kip", "sahte",
                     "--bolum", "test", "--k5-test"])
        self.assertEqual(rc, 0)
        o = json.loads((self.kok / "akt" / "t.ozet.json").read_text(encoding="utf-8"))
        self.assertEqual(o["params"], json.loads(d.read_text(encoding="utf-8"))["params"])

    def test_gercek_komut_konsol_maske(self):
        ist = {"varyant": "B2_x", "seed": 3000, "kuyruk": "b2-x", "etiket": "e", "params": dict(B.B0)}
        for veri, beklenen in (("tinyimagenet32", True), ("imagenet32_100", True), ("cifar100", False)):
            g = B.GercekKosucu(WS, B.VARSAYILAN_VARYANT, veri, self.kok / "hyp")
            k = g.komut(ist, self.kok / "hyp" / "x.json")
            self.assertEqual("--konsol-maske" in k, beklenen, veri)
            self.assertEqual(k[-2:], ["--cikti", "{RUN_DIR}"])


class H_Aktarim(unittest.TestCase):
    PARAMS = {**B.B0, "lr": 20.0, "cutout": 8, "genislik_carpani": 1.5, "batch_size": 512, "tta_level": 1, "norm": "egitim"}

    def setUp(self):
        import b2_aktarim
        self.A = b2_aktarim
        self.kok = gecici()
        self.donmus = self.kok / "dondurulmus.json"
        self.donmus.write_text(json.dumps({"calisma": "SAHTE_c100", "kip": "sahte", "veri": "cifar100", "T": 60.0,
                                           "konfig_ozet": "donmusozet01", "params": self.PARAMS,
                                           "hyp_json": B.hyp_kur(self.PARAMS, 9.9), "varyant_yolu": B.VARSAYILAN_VARYANT}),
                               encoding="utf-8")
        self.ws_once = {d: sorted(p.name for p in (WS / d).iterdir()) if (WS / d).exists() else [] for d in ("kuyruk", "runs")}

    def tearDown(self):
        shutil.rmtree(self.kok, ignore_errors=True)
        self.assertEqual(self.ws_once, {d: sorted(p.name for p in (WS / d).iterdir()) if (WS / d).exists() else []
                                        for d in ("kuyruk", "runs")})          # WS/kuyruk ve WS/runs'a HİÇ yazılmadı

    def _main(self, *ek, cikti="out/akt.jsonl", veri="cifar100", T=("30", "120")):
        return self.A.main(["--donmus", str(self.donmus), "--T", *T, "--kalibrasyon", str(SAHTE_TABLO), "--veri", veri,
                            "--seedler", "1000", "1001", "--cikti", str(self.kok / cikti), "--kip", "sahte", *ek])

    def test_pareto_aktarim_satirlari_epoch_ve_hyp(self):
        self.assertEqual(self._main(), 0)
        cikti = self.kok / "out" / "akt.jsonl"
        sat = [json.loads(x) for x in cikti.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(sat), 4)                                            # 2 T × 2 seed
        tb = BD.KalibrasyonTablosu.yukle(SAHTE_TABLO)
        donmus_h = json.loads(self.donmus.read_text(encoding="utf-8"))["hyp_json"]
        for s in sat:
            self.assertEqual(set(s), {"varyant", "seed", "etiket", "hipotez", "ebeveyn", "gpu_zorunlu", "asama", "zaman_siniri_dk",
                                      "kural", "komut"})                        # kuyruk.py ekle satır şeması
            self.assertTrue(s["varyant"].startswith("B2_akt_cifar100_T"))       # B2_ öneki → N_dev'e sayılmaz
            self.assertTrue(s["gpu_zorunlu"])
            k = s["komut"]
            self.assertTrue(k[1].endswith("rakip_kos.py"))
            for a, b in (("--veri", "cifar100"), ("--bolum", "val"), ("--cihaz", "cuda"), ("--norm", "egitim"),
                         ("--seed", s["seed"]), ("--cikti", "{RUN_DIR}"), ("--betik", "airbench94"),
                         ("--varyant", B.VARSAYILAN_VARYANT)):
                self.assertEqual(k[k.index(a) + 1], b)
            self.assertIn("--isinma-birak", k)                                  # şef kararı 2026-10-19
            T = float(s["varyant"].split("_T")[1].split("_")[0])
            h = json.loads(Path(k[k.index("--hyp-json") + 1]).read_text(encoding="utf-8"))
            e = BD.epoch_doldur(T, tb, 1.5, 512, 1, 45000, 5000, 8)["epoch"]
            self.assertAlmostEqual(h["opt"]["train_epochs"], e, places=12)      # epoch Φ_T doldurucudan
            h["opt"].pop("train_epochs"); d = copy.deepcopy(donmus_h); d["opt"].pop("train_epochs")
            self.assertEqual(h, d)                                               # diğer her şey donmuş konfigle AYNI
        self.assertEqual({s["seed"] for s in sat}, {"1000", "1001"})
        o = json.loads((self.kok / "out" / "akt.ozet.json").read_text(encoding="utf-8"))
        self.assertEqual([n["T"] for n in o["noktalar"]], [30.0, 120.0])
        self.assertLess(o["noktalar"][0]["epoch"]["epoch"], o["noktalar"][1]["epoch"]["epoch"])
        kuy = B.SK / "kuyruk.py"                                                 # SK/kuyruk.py okuyucusu satırları kabul eder
        if kuy.exists():
            import importlib.util
            sp = importlib.util.spec_from_file_location("kuyruk_sk", str(kuy))
            KM = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(KM)
            self.assertEqual(len(KM.oku_kuyruk(cikti)), 4)

    def test_aktarim_bellek_uygunluk_geri_cekilme(self):
        """Tabloda uygunluk varken donmuş (w1.5, B512) hedef veride uygun değilse aynı B'de alt genişliğe (w1) çekilir;
        özet geri_cekilme kaydı taşır; uygun hücre yoksa rc=4."""
        tb = json.loads(SAHTE_TABLO.read_text(encoding="utf-8"))
        tb["uygunluk"] = {"hucreler": [
            {"veri": "cifar100", "genislik_carpani": w, "batch_size": B_, "uygun": not (w == 1.5 and B_ == 512), "neden": []}
            for w in (0.75, 1.0, 1.5, 2.0) for B_ in (512, 1024, 2048)]}
        yol = self.kok / "uyg_tablo.json"
        yol.write_text(json.dumps(tb), encoding="utf-8")
        rc = self.A.main(["--donmus", str(self.donmus), "--T", "60", "--kalibrasyon", str(yol), "--veri", "cifar100",
                          "--seedler", "1000", "--cikti", str(self.kok / "u" / "a.jsonl"), "--kip", "sahte"])
        self.assertEqual(rc, 0)
        o = json.loads((self.kok / "u" / "a.ozet.json").read_text(encoding="utf-8"))
        self.assertEqual(o["geri_cekilme"]["etkin"], {"genislik_carpani": 1.0, "batch_size": 512})
        self.assertEqual((o["params"]["genislik_carpani"], o["params"]["batch_size"]), (1.0, 512))
        s = json.loads((self.kok / "u" / "a.jsonl").read_text(encoding="utf-8").splitlines()[0])
        h = json.loads(Path(s["komut"][s["komut"].index("--hyp-json") + 1]).read_text(encoding="utf-8"))
        self.assertEqual(h["net"]["widths"], BD.genislikler(1.0))
        rc = self.A.main(["--donmus", str(self.donmus), "--T", "60", "--kalibrasyon", str(yol), "--veri", "tinyimagenet32",
                          "--seedler", "1000", "--cikti", str(self.kok / "u" / "t.jsonl"), "--kip", "sahte",
                          "--bolum", "test", "--k5-test"])
        self.assertEqual(rc, 4)                                                   # Tiny hücreleri ölçülmemiş → uygun değil

    def test_hedef_val_reddi(self):
        """ON-KAYIT §1 (şef kararı 2026-10-19): hedef veride --bolum val rc=2, hiçbir dosya yazılmaz; CIFAR-100 val serbest."""
        for v in ("tinyimagenet32", "imagenet32_100"):
            with self.subTest(veri=v):
                self.assertEqual(self._main(cikti=f"hv_{v}/x.jsonl", veri=v, T=("150",)), 2)
                self.assertFalse((self.kok / f"hv_{v}").exists())
        self.assertEqual(self._main(cikti="hv_c100/x.jsonl", T=("60",)), 0)

    def test_b2_aktarim_hedef_veri_tiny(self):
        self.assertEqual(self._main("--bolum", "test", "--k5-test", cikti="tiny/t.jsonl", veri="tinyimagenet32", T=("150",)), 0)
        sat = [json.loads(x) for x in (self.kok / "tiny" / "t.jsonl").read_text(encoding="utf-8").splitlines()]
        k = sat[0]["komut"]
        self.assertEqual(k[k.index("--veri") + 1], "tinyimagenet32")
        h = json.loads(Path(k[k.index("--hyp-json") + 1]).read_text(encoding="utf-8"))
        tb = BD.KalibrasyonTablosu.yukle(SAHTE_TABLO)
        self.assertAlmostEqual(h["opt"]["train_epochs"],
                               BD.epoch_doldur(150, tb, 1.5, 512, 1, 90000, 10000, 8)["epoch"], places=12)   # hedefin n'leri
        self.assertNotIn("num_classes", json.dumps(h))                          # K hyp'te yok: rakip_kos veri sözleşmesinden

    def test_hatalar(self):
        self.assertEqual(self._main("--n-deger", "7000"), 4)                    # kalibrasyon kaydı yok
        self.assertEqual(self._main(T=("1",)), 4)                               # T ≤ t_sabit
        self.assertEqual(self._main("--bolum", "test"), 2)                      # test kilidi
        self.assertEqual(self._main(cikti="x.json"), 2)                         # .jsonl değil
        k = self.A.main(["--donmus", str(self.donmus), "--T", "60", "--kalibrasyon", str(SAHTE_TABLO), "--veri", "cifar100",
                         "--seedler", "0", "--cikti", str(WS / "kuyruk" / "YASAK_akt.jsonl"), "--kip", "sahte"])
        self.assertEqual(k, 2)                                                   # WS/kuyruk/ altına yazmaz
        self.assertFalse((WS / "kuyruk" / "YASAK_akt.jsonl").exists())
        self.assertEqual(self._main(cikti="g/g.jsonl", T=("60",)), 0)
        self.assertEqual(self._main(cikti="g/g.jsonl", T=("60",)), 2)           # var olan çıktı ezilmez
        self.assertEqual(self._main("--uzerine-yaz", cikti="g/g.jsonl", T=("60",)), 0)
        self.assertEqual(self.A.main(["--donmus", str(self.donmus), "--T", "60", "--kalibrasyon", str(SAHTE_TABLO), "--veri",
                                      "cifar100", "--seedler", "0", "--cikti", str(self.kok / "r.jsonl")]), 2)  # gerçek kip: SAHTE ret
        j = json.loads(self.donmus.read_text(encoding="utf-8"))
        j["hyp_json"]["opt"]["lr"] = 1.0
        self.donmus.write_text(json.dumps(j), encoding="utf-8")
        self.assertEqual(self._main(cikti="b/b.jsonl"), 2)                      # hyp_json ↔ params tutarsız
        j["params"]["lr"] = 999.0
        self.donmus.write_text(json.dumps(j), encoding="utf-8")
        self.assertEqual(self._main(cikti="c/c.jsonl"), 2)                      # uzay dışı değer


# ═════════════════════ B2 uzayı: head-lr formülü + hedef genişletmesi (ŞEF 2026-10-19b) ═════════════════════
class J_UzayTur2(unittest.TestCase):
    def test_varsayilan_eski_uzay_birebir(self):
        self.assertIs(B.uzay_kur(), B.UZAY)
        self.assertEqual(B.uzay_ozeti(), B.uzay_ozeti(B.UZAY))
        self.assertEqual(dict((x[0], x) for x in B.UZAY)["head_lr_mult"], ("head_lr_mult", "log", 0.25, 10.0))
        self.assertIsNone(B.uzay_parametreleri_temiz())
        self.assertIs(B.uzay_kur(1.0, None), B.UZAY)            # H05 ÖLDÜR → m* = 1 → u = 10 (değişiklik yok)

    def test_head_lr_ust_formulu(self):
        f = B.head_lr_ust
        self.assertEqual([f(), f(1), f(10), f(40), f(80), f(10, 80), f(20, 15), f(None, 80), f(5, 12)],
                         [10, 10, 20, 80, 160, 80, 40, 80, 12])
        for kotu in (-1, 0, float("nan"), float("inf"), True, "10"):
            with self.assertRaises(B.UzayHatasi):
                f(kotu)
        u = dict((x[0], x) for x in B.uzay_kur(10, 80))
        self.assertEqual(u["head_lr_mult"], ("head_lr_mult", "log", 0.25, 80.0))
        self.assertEqual({k: v for k, v in u.items() if k != "head_lr_mult"},
                         {x[0]: x for x in B.UZAY if x[0] != "head_lr_mult"})          # diğer 14 boyut aynı
        self.assertNotEqual(B.uzay_ozeti(B.uzay_kur(10, 80)), B.uzay_ozeti())

    def test_hedef_genisletme_kurali(self):
        uz = dict((x[0], x) for x in B.uzay_kur(10, None, {"head_lr_mult": 20.0, "lr": 11.5 * 20 ** 0.5,
                                                            "label_smoothing": 0.833, "batch_size": 512}))
        self.assertEqual(uz["head_lr_mult"][2:], (0.25, 40.0))                  # max(u_C100=20, 2·20)
        self.assertAlmostEqual(uz["lr"][3], 2 * 11.5 * 20 ** 0.5)               # 51.4 > 46 → 2θ
        self.assertAlmostEqual(uz["lr"][2], 11.5 / 4)                           # alt değişmez
        self.assertAlmostEqual(uz["label_smoothing"][3], 0.883)                 # min(0.95, θ+0.05)
        self.assertEqual(uz["batch_size"], ("batch_size", "kat", (512, 1024, 2048), None))
        uz = dict((x[0], x) for x in B.uzay_kur(hedef_genislet={"lr": 1.0, "label_smoothing": 0.3, "weight_decay": 0.02}))
        self.assertAlmostEqual(uz["lr"][2], 0.5)                                # alt sınırın altı → θ/2
        self.assertEqual(uz["label_smoothing"][3], 0.75)                        # içeride → taban 0.75
        self.assertEqual(uz["weight_decay"][2:], (0.0153 / 4, 0.0153 * 4))      # içeride → değişmez
        self.assertEqual(dict((x[0], x) for x in B.uzay_kur(hedef_genislet={"label_smoothing": 0.93}))["label_smoothing"][3],
                         0.95)
        for kotu in ({"batch_size": 256}, {"momentum": 0.99}, {"yok": 1}, {"lr": -1.0}, {"label_smoothing": 1.2},
                     {"norm": "x"}, {"lr": True}):
            with self.subTest(kotu=kotu), self.assertRaises(B.UzayHatasi):
                B.uzay_kur(hedef_genislet=kotu)

    def test_kapsama(self):
        self.assertEqual(B.uzay_kapsama(B.UZAY, {"head_lr_mult": 10.0, "batch_size": 512}), [])
        k = B.uzay_kapsama(B.UZAY, {"head_lr_mult": 20.0, "cutout": 6})
        self.assertEqual([x[0] for x in k], ["cutout", "head_lr_mult"])
        self.assertEqual(B.uzay_kapsama(B.uzay_kur(10), {"head_lr_mult": 20.0}), [])

    def test_surucu_ayarlar_ve_surdurme(self):
        kok = gecici()
        try:
            s = surucu(kok, calisma="SAHTE_u", n_b2=70, head_lr_m_yildiz=10.0, head_lr_m_max_test=80.0)
            try:
                rc = s.calis()
                ay = s.study.user_attrs["ayarlar"]
                ust = max(t.params["head_lr_mult"] for t in s.tamamlanan())
            finally:
                s.kapat()
            self.assertEqual(rc, 0)
            self.assertEqual(ay["uzay_parametreleri"]["head_lr_ust"], 80.0)
            self.assertEqual(ay["uzay_ozeti"], B.uzay_ozeti(B.uzay_kur(10.0, 80.0)))
            self.assertLessEqual(ust, 80.0)
            d = json.loads((kok / "b2" / "SAHTE_u" / "dondurulmus.json").read_text(encoding="utf-8"))
            self.assertEqual(d["ayarlar"]["uzay_parametreleri"]["head_lr_m_max_test"], 80.0)
            with self.assertRaises(B.Durdur) as c:                          # farklı uzayla sürdürme → rc=2
                surucu(kok, calisma="SAHTE_u", n_b2=70, head_lr_m_yildiz=10.0)
            self.assertEqual(c.exception.rc, 2)
            with self.assertRaises(B.Durdur) as c:
                surucu(kok, calisma="SAHTE_v", head_lr_m_yildiz=-3)
            self.assertEqual(c.exception.rc, 2)
            s = surucu(kok, calisma="SAHTE_w", n_b2=70)                       # varsayılan: ayarlarda uzay anahtarı YOK
            try:
                self.assertNotIn("uzay_parametreleri", s.study.user_attrs["ayarlar"])
                self.assertEqual(s.study.user_attrs["ayarlar"]["uzay_ozeti"], B.uzay_ozeti())
            finally:
                s.kapat()
        finally:
            shutil.rmtree(kok, ignore_errors=True)

    def test_ek_baslangic_donmus_uzayla_dogrulanir(self):
        kok = gecici()
        try:
            p = dict(B.B0, head_lr_mult=30.0)
            y1 = kok / "d1.json"
            y1.write_text(json.dumps({"params": p, "veri": "cifar100", "kip": "sahte",
                                      "ayarlar": {"uzay_parametreleri": {"head_lr_m_yildiz": 20.0, "head_lr_m_max_test": None,
                                                                         "hedef_genislet": None}}}), encoding="utf-8")
            params, _ = B.ek_baslangic_yukle(y1)                                  # b2_aktarim yolu: u = 40 ⊇ 30
            self.assertEqual(params["head_lr_mult"], 30.0)
            y2 = kok / "d2.json"
            y2.write_text(json.dumps({"params": p, "veri": "cifar100"}), encoding="utf-8")
            with self.assertRaises(B.Durdur) as c:                                # eski uzay [0.25, 10] → aralık dışı
                B.ek_baslangic_yukle(y2)
            self.assertEqual(c.exception.rc, 2)
            self.assertEqual(B.ek_baslangic_yukle(y2, uzay=B.uzay_kur(20.0))[0]["head_lr_mult"], 30.0)
        finally:
            shutil.rmtree(kok, ignore_errors=True)

    def test_cli_uzay(self):
        kok = gecici()
        try:
            r = kok / "r_tiny.json"
            r.write_text(json.dumps({"params": {"head_lr_mult": 20.0, "label_smoothing": 0.833}}), encoding="utf-8")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            komut = [sys.executable, str(WS / "scripts" / "b2_tpe.py"), "uzay"]
            q = subprocess.run(komut + ["--head-lr-m-yildiz", "10", "--hedef-genislet", str(r), "--kapsama", str(r)],
                               capture_output=True, text=True, encoding="utf-8", timeout=120, env=env)
            self.assertEqual(q.returncode, 0, q.stderr)
            j = json.loads(q.stdout)
            self.assertEqual(j["kapsanmayan"], [])
            self.assertEqual(j["uzay_parametreleri"]["head_lr_ust"], 20.0)
            q = subprocess.run(komut + ["--kapsama", str(r)], capture_output=True, text=True, encoding="utf-8", timeout=120,
                               env=env)
            self.assertEqual(q.returncode, 1)                                    # varsayılan uzay R'nin Tiny değerlerini kapsamaz
            self.assertTrue(json.loads(q.stdout)["varsayilan_mi"])
            q = subprocess.run(komut + ["--head-lr-m-yildiz", "-1"], capture_output=True, text=True, encoding="utf-8",
                               timeout=120, env=env)
            self.assertEqual(q.returncode, 2)
        finally:
            shutil.rmtree(kok, ignore_errors=True)


# ═════════════════════ istatistik ═════════════════════
class E_Istatistik(unittest.TestCase):
    def test_t_dagilimi_kapali_bicimler(self):
        for t in (0.3, 1.0, 2.5, 7.0):
            self.assertAlmostEqual(S.t_iki_yonlu_p(t, 1), 1 - 2 / math.pi * math.atan(t), places=12)   # Cauchy
            self.assertAlmostEqual(S.t_cdf(t, 2), 0.5 + t / (2 * math.sqrt(2 + t * t)), places=12)
            self.assertAlmostEqual(S.t_cdf(-t, 2), 1 - S.t_cdf(t, 2), places=12)
        self.assertAlmostEqual(S.t_ppf(0.975, 9), 2.262157, places=5)       # t tablosu
        self.assertAlmostEqual(S.t_ppf(0.975, 24), 2.063899, places=5)
        self.assertAlmostEqual(S.t_iki_yonlu_p(2.262157163, 9), 0.05, places=7)

    def test_eslestirilmis_t_elle(self):
        a = {1000: 0.71, 1001: 0.72, 1002: 0.76, 1003: 0.5}
        b = {1000: 0.70, 1001: 0.70, 1002: 0.70, 1004: 0.9}
        seedler, d, esm = S.eslestir(a, b)
        self.assertEqual(seedler, [1000, 1001, 1002])
        self.assertEqual(esm, {"yalniz_a": [1003], "yalniz_b": [1004]})
        r = S.eslestirilmis_t(np.array([1.0, 2.0, 6.0]))
        self.assertAlmostEqual(r["ortalama"], 3.0)
        self.assertAlmostEqual(r["std"], math.sqrt(7))
        self.assertAlmostEqual(r["t"], math.sqrt(27 / 7), places=12)
        self.assertEqual(r["df"], 2)
        self.assertAlmostEqual(r["p"], 1 - math.sqrt(27 / 41), places=12)   # ν=2 kapalı biçim: 0.188497

    def test_wilcoxon_kesin_elle(self):
        r = S.wilcoxon([0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertEqual((r["W_arti"], r["yontem"]), (15.0, "kesin"))
        self.assertAlmostEqual(r["p"], 2 / 32)
        r = S.wilcoxon([-1, 2, 3, 4, 5, 6])
        self.assertEqual((r["W_arti"], r["W_eksi"]), (20.0, 1.0))
        self.assertAlmostEqual(r["p"], 4 / 64)
        r = S.wilcoxon([0, 1, 2, 3, 4, 5])                    # sıfır atılır → n=5
        self.assertEqual(r["n_etkin"], 5)
        self.assertAlmostEqual(r["p"], 2 / 32)
        r = S.wilcoxon([0.5, -1, 2, 3, -4])                   # W+ = 8 → p = 1
        self.assertAlmostEqual(r["p"], 1.0)
        r = S.wilcoxon([1, 1, 2, -3, 4])                      # bağ → normal yaklaşım
        self.assertEqual(r["yontem"], "normal_bag_duzeltmeli")
        c = S._wilcoxon_kesin_dagilim(5)
        self.assertEqual([int(x) for x in c], [1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 2, 2, 1, 1, 1])

    def test_holm_bilinen_ornek(self):
        r = S.holm([0.01, 0.04, 0.03, 0.005])
        self.assertEqual([round(x["p_holm"], 12) for x in r], [0.03, 0.06, 0.06, 0.02])
        self.assertEqual([x["red"] for x in r], [True, False, False, True])
        r = S.holm({"H_P1": 0.001, "H_P2": 0.02, "H_P3": 0.5})
        self.assertAlmostEqual(r["H_P1"]["p_holm"], 0.003)
        self.assertAlmostEqual(r["H_P2"]["p_holm"], 0.04)
        self.assertAlmostEqual(r["H_P3"]["p_holm"], 0.5)
        r = S.holm([0.9, 0.9])
        self.assertEqual([x["p_holm"] for x in r], [1.0, 1.0])   # 2×0.9 → 1 (kırpma), sonra monoton
        r = S.holm([0.04] * 9)                              # 9 test ailesi: en küçük eşik 0.05/9
        self.assertTrue(all(abs(x["p_holm"] - 0.36) < 1e-12 for x in r))

    def test_bootstrap_ga_sabit_seed_tekrar(self):
        rng = np.random.default_rng(1)
        d = rng.normal(0.004, 0.003, 25)
        g1, g2 = S.bootstrap_ga(d), S.bootstrap_ga(d)
        self.assertEqual((g1["alt"], g1["ust"]), (g2["alt"], g2["ust"]))
        self.assertEqual((g1["B"], g1["seed"]), (10000, S.BOOTSTRAP_SEED))
        g3 = S.bootstrap_ga(d, seed=S.BOOTSTRAP_SEED + 1)
        self.assertNotEqual((g1["alt"], g1["ust"]), (g3["alt"], g3["ust"]))
        self.assertLess(g1["alt"], d.mean())
        self.assertGreater(g1["ust"], d.mean())

    def test_etki_karar_aile(self):
        e = S.etki_buyuklugu([1.0, 2.0, 6.0])
        self.assertAlmostEqual(e["d_z"], 3 / math.sqrt(7))
        self.assertAlmostEqual(e["g_z"], 3 / math.sqrt(7) * (1 - 3 / 7))
        self.assertEqual(S.karar(0.004, 0.01, 0.001), "DOGRULANDI")
        self.assertEqual(S.karar(0.002, 0.01, 0.001), "ANLAMLI_MARJ_ALTI")
        self.assertEqual(S.karar(0.004, 0.06, 0.001), "DESTEKLENMEDI")
        self.assertEqual(S.karar(-0.004, 0.001, -0.006), "DESTEKLENMEDI")
        rng = np.random.default_rng(7)
        b = {s: 0.70 + rng.normal(0, 0.003) for s in range(1000, 1025)}
        h = [{"id": "H1", "a": {s: v + 0.006 + rng.normal(0, 0.002) for s, v in b.items()}, "b": b},
             {"id": "H2", "a": {s: v + rng.normal(0, 0.002) for s, v in b.items()}, "b": b}]
        sat = S.aile_analizi(h, B=2000)
        self.assertEqual(sat[0]["karar"], "DOGRULANDI")
        self.assertEqual(sat[1]["karar"], "DESTEKLENMEDI")
        pk, pb = sorted((sat[0]["p_t"], sat[1]["p_t"]))
        self.assertAlmostEqual(min(x["p_holm"] for x in sat), min(1.0, 2 * pk), places=15)
        self.assertAlmostEqual(max(x["p_holm"] for x in sat), max(min(1.0, 2 * pk), pb), places=15)

    def test_hipotez_basina_delta_hp5_goreli(self):
        # ON-KAYIT §5 H_P5 (KULLANICI KARARI 2026-10-19): göreli hata ölçeği, δ_rel = 0.003/0.3052 hipotez başına verilir
        rng = np.random.default_rng(11)
        b = {s: 0.0 for s in range(1000, 1040)}
        a = {s: 0.0060 + rng.normal(0, 0.004) for s in b}              # ortalama ≈ 0.006 < δ_rel ≈ 0.0098
        h = [{"id": "H_P5", "a": a, "b": b, "delta": 0.003 / 0.3052, "olcek": "goreli"}]
        s1 = S.aile_analizi(h, B=2000)[0]
        self.assertAlmostEqual(s1["delta"], 0.003 / 0.3052)
        self.assertEqual(s1["olcek"], "goreli")
        self.assertLess(s1["p_holm"], 0.05)
        self.assertEqual(s1["karar"], "ANLAMLI_MARJ_ALTI")                 # δ_rel ile marj altı
        h[0].pop("delta")
        self.assertEqual(S.aile_analizi(h, B=2000)[0]["karar"], "DOGRULANDI")   # varsayılan 0.003 ile geçerdi
        s2 = S.aile_analizi([{"id": "X", "a": a, "b": b}], B=2000)[0]
        self.assertEqual((s2["delta"], s2["olcek"]), (S.DELTA, "pp"))       # geriye uyum

    def test_seed_sayisi_guc_kurali(self):
        self.assertEqual(S.seed_sayisi(0.001)["n"], 25)
        r = S.seed_sayisi(0.006)
        n = r["n"]
        a_h = 0.05 / 9
        gerek = ((S.t_ppf(1 - a_h / 2, n - 1) + S.t_ppf(0.8, n - 1)) * 0.006 / 0.003) ** 2
        self.assertEqual(n, max(25, math.ceil(gerek)))     # sabit nokta: serbestlik n−1 ile
        self.assertGreater(n, 25)

    def test_test_metrigi_reddedilir(self):
        with self.assertRaises(PermissionError):
            S._kosum_degerleri(WS, ".*", "test_acc")


# ═════════════════════ Pareto ═════════════════════
class F_Pareto(unittest.TestCase):
    NOK = [(1, 0.5), (2, 0.6), (2, 0.55), (3, 0.6), (4, 0.7), (0.5, 0.4), (5, 0.65)]

    def test_cephe_bilinen_kume(self):
        self.assertEqual(P.pareto_cephesi(self.NOK), [5, 0, 1, 4])
        self.assertEqual(P.pareto_cephesi([(1, 0.5), (1, 0.5)]), [0, 1])     # özdeş noktalar birbirini baskılamaz
        self.assertEqual(P.pareto_cephesi([]), [])

    def test_sabit_butce_kesiti(self):
        k = P.sabit_butce_kesiti(self.NOK, [0.4, 1.5, 3.5, 10])
        self.assertEqual([(b, y) for b, y, _ in k], [(0.4, None), (1.5, 0.5), (3.5, 0.6), (10, 0.7)])
        self.assertEqual(k[2][2], 1)                                          # eşit y'de daha kısa süre

    def test_log_yamuk_alan(self):
        self.assertAlmostEqual(P.log_yamuk_alan([30, 60, 120], [0.01, 0.02, 0.04]), 0.0225, places=15)
        self.assertAlmostEqual(P.log_yamuk_alan([30, 120], [0.01, 0.01]), 0.01)
        with self.assertRaises(ValueError):
            P.log_yamuk_alan([60, 30], [0, 0])

    def test_eksenler_ve_csv(self):
        kay = []
        for kol, var, sure, ep, acc in (("B0", "B0_a", 60, 10, 0.60), ("B0", "B0_b", 120, 20, 0.64), ("R", "R_a", 60, 9, 0.63),
                                        ("R", "R_b", 30, 5, 0.55)):
            for s in range(3):
                kay.append({"kol": kol, "varyant": var, "seed": s, "egitim_sure_sn": sure + s, "epoch": ep,
                            "ornek_gecis": ep * 45000, "flop_tahmini": ep * 1e15, "val_acc": acc + 0.001 * s,
                            "sure_gecerli": 1})
        kay.append({"kol": "R", "varyant": "R_c", "seed": 0, "egitim_sure_sn": 10, "epoch": 1, "ornek_gecis": 45000,
                    "flop_tahmini": 1e15, "val_acc": 0.99, "sure_gecerli": 0})   # geçersiz süre → süre ekseninde YOK
        s = P.analiz(kay, list(P.EKSENLER), "val_acc", {"egitim_sure_sn": [30, 61, 200], "epoch": [10]})
        sure_nok = {p["varyant"]: p for p in s["egitim_sure_sn"]["noktalar"]}
        self.assertNotIn("R_c", sure_nok)
        self.assertIn("R_c", {p["varyant"] for p in s["epoch"]["noktalar"]})
        self.assertEqual(sure_nok["B0_a"]["x"], 61)
        self.assertAlmostEqual(sure_nok["B0_a"]["y"], 0.601)
        self.assertEqual(sure_nok["B0_a"]["cephe_genel"], 0)    # R_a aynı sürede daha iyi
        self.assertEqual(sure_nok["R_a"]["cephe_genel"], 1)
        kes = {(k["kol"], k["butce"]): k["y"] for k in s["egitim_sure_sn"]["kesit"]}
        self.assertIsNone(kes[("B0", 30)])
        self.assertAlmostEqual(kes[("R", 61)], 0.631)
        od = gecici()
        try:
            P.yaz(s, od, "val_acc")
            for e in P.EKSENLER:
                self.assertTrue((od / f"pareto_{e}.csv").exists())
            self.assertTrue((od / "kesit_epoch.csv").exists())
            self.assertFalse(any(p.suffix in (".png", ".pdf", ".jpg") for p in od.iterdir()))
            self.assertEqual(P.main(["--girdi", str(od / "yok.csv"), "--metrik", "test_acc", "--cikti-dir", str(od)]), 3)
        finally:
            shutil.rmtree(od, ignore_errors=True)


# ═════════════════════ koşucu ═════════════════════
def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    desen = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else None
    yk = unittest.TestLoader()
    if desen:
        yk.testNamePatterns = [f"*{desen}*"]
    suite = yk.loadTestsFromModule(sys.modules[__name__])
    kayit = []

    class Sonuc(unittest.TextTestResult):
        def startTest(self, t):
            self._t0 = time.time()
            super().startTest(t)

        def _e(self, t, d, m=""):
            kayit.append((t.id().split(".", 1)[1], d, time.time() - self._t0, m))

        def addSuccess(self, t):
            super().addSuccess(t); self._e(t, "GEÇTİ")

        def addFailure(self, t, e):
            super().addFailure(t, e); self._e(t, "KALDI", self._exc_info_to_string(e, t))

        def addError(self, t, e):
            super().addError(t, e); self._e(t, "HATA", self._exc_info_to_string(e, t))

        def addSkip(self, t, r):
            super().addSkip(t, r); self._e(t, "ATLANDI", r)

    t0 = time.time()
    sonuc = unittest.TextTestRunner(verbosity=2, resultclass=Sonuc, stream=sys.stdout).run(suite)
    top = time.time() - t0
    torch_yuklu = "torch" in sys.modules
    L = [f"# B2 / bütçe / istatistik / Pareto CPU testleri — SONUÇ ({datetime.now().isoformat(timespec='seconds')})", "",
         "Koşturma: `CUDA_VISIBLE_DEVICES=\"\" $PY scripts/testler/test_b2_istat.py` (BelowNormal, OMP/MKL 2 iş parçacığı, "
         "tek süreç; amaç fonksiyonu SAHTE; GPU yok).", "",
         f"| Ortam | Değer |", "|---|---|", f"| python | {sys.version.split()[0]} |", f"| optuna | {optuna.__version__} |",
         f"| numpy | {np.__version__} |", f"| CUDA_VISIBLE_DEVICES | `{os.environ.get('CUDA_VISIBLE_DEVICES')!r}` |",
         f"| torch içe aktarıldı mı | **{torch_yuklu}** (False olmalı) |", f"| makine | {platform.node()} |",
         f"| desen | {desen or '(hepsi)'} |", f"| toplam süre | {top:.1f} sn |", "",
         f"**Özet:** testsRun={sonuc.testsRun}, failures={len(sonuc.failures)}, errors={len(sonuc.errors)}, "
         f"skipped={len(sonuc.skipped)}", "", "| Test | Durum | Süre (sn) |", "|---|---|---|"]
    for tid, d, s, _ in kayit:
        L.append(f"| `{tid}` | {d} | {s:.2f} |")
    hatalar = [(tid, m) for tid, d, _, m in kayit if d in ("KALDI", "HATA")]
    if hatalar:
        L += ["", "## Hatalar"] + [f"### {tid}\n```\n{m}\n```" for tid, m in hatalar]
    L += ["", "Not: C_B2TPE.setUpClass dört sahte çalışmayı (A, B, C-kesintili+sürdürme, D) kurar; G_EkBaslangic.setUpClass "
          "dört sahte çalışmayı (E1, E2 --ek-baslangic, E3 kesintili+sürdürme, E4 donmuş=B0) kurar; süreleri sınıfın ilk testine yansır. "
          "H_Aktarim: b2_aktarim.py komut üreticisi (SAHTE kalibrasyon; WS/kuyruk ve WS/runs'a yazılmadığı her testte denetlenir). "
          "n_dev_say testleri ayrı koşucudadır (test_n_dev.py) ve bu dosyanın sonuna bölüm olarak eklenir."]
    (TESTLER / ("SONUC_B2.md" if not desen else "SONUC_B2_kismi.md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    ok = sonuc.wasSuccessful() and not torch_yuklu
    print(f"B2_TEST_OZET ok={ok} run={sonuc.testsRun} fail={len(sonuc.failures)} err={len(sonuc.errors)} "
          f"torch_yuklu={torch_yuklu} sure={top:.1f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

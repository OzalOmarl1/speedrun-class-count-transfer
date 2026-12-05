# -*- coding: utf-8 -*-
"""n_dev_say.py — CPU testleri (GPU YOK, torch İÇE AKTARILMAZ). Geçici sahte runs ağacı (kosum.py + rakip_kos.py biçimi).

Koşturma (env.sh yüklü; BelowNormal, 2 iş parçacığı):
  CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_n_dev.py      # → scripts/testler/SONUC_B2.md sonuna "n_dev_say" bölümü
Geçici dosyalar E:\\yzmakaleuretimskill\\.tmp altında; test sonunda silinir.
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

import json  # noqa: E402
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

import n_dev_say as N  # noqa: E402

TMP_KOK = Path(r"E:\yzmakaleuretimskill\.tmp")
BAS, BIT = "2026-10-20T09:00:00", "2026-10-25T00:00:00"


def gecici():
    TMP_KOK.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="ndevtest_", dir=str(TMP_KOK)))


def jyaz(yol, v):
    Path(yol).write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")


def kosum(runs, varyant, seed, zaman, kuyruk=None, rc=0, veri="cifar100", bolum="val", metrics=None, sure_sn=80.0,
          egitim=60.0, meta="ic_ice", done=True, config=True, cfg_zaman=True, ad=None):
    """kosum.py + rakip_kos.py biçiminde sahte koşum dizini. zaman: 'YYYY-MM-DDTHH:MM:SS'."""
    t = datetime.fromisoformat(zaman)
    ad = ad or f"{t.strftime('%Y%m%d-%H%M%S')}_{varyant}_s{seed}"
    d = Path(runs) / ad
    d.mkdir(parents=True)
    if config:
        c = {"run_id": ad, "varyant": varyant, "seed": str(seed), "kuyruk": kuyruk, "asama": 3}
        if cfg_zaman:
            c["baslangic"] = zaman
        jyaz(d / "config.json", c)
    m = metrics if metrics is not None else {"val_acc": 0.61, "egitim_sure_sn": egitim, "sure_gecerli": 1, "seed": seed}
    jyaz(d / "metrics.json", m)
    if meta == "ic_ice":
        jyaz(d / "meta.json", {"betik": "airbench94", "veri": {"veri": veri, "bolum": bolum, "egitim_kumesi": "split"}})
    elif meta == "duz":
        jyaz(d / "meta.json", {"veri": veri, "bolum": bolum})
    if done:
        jyaz(d / ".done", {"rc": rc, "sure_sn": sure_sn, "bitis": zaman, "metrics_var": True, "metrics": m})
    return d.name


class A_NDevSayim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok = gecici()
        r = cls.kok / "runs"
        (r / "kuyruklar").mkdir(parents=True)
        k = lambda *a, **kw: kosum(r, *a, **kw)  # noqa: E731
        cls.beklenen_sayilan = {
            k("B0_ab94", 100, "2026-10-20T10:00:00", "k4-ebeveyn", sure_sn=80.0, egitim=60.0),        # K4 ebeveyn
            k("H01_norm", 100, "2026-10-20T10:05:00", "k4-h01", sure_sn=90.0, egitim=62.0),          # kart
            k("B0_ab94", 100, "2026-10-21T08:00:00", "k4-ebeveyn-tekrar", sure_sn=85.0, egitim=61.0),  # -tekrar DAHİL
            k("B0_ab94", 200, "2026-10-21T09:00:00", "k4-ebeveyn", sure_sn=81.0, egitim=59.5,
              ad="20261021-090000_B0_ab94_s200-1"),                                                 # aynı saniye son eki
            k("H02_bn", 2, "2026-10-21T10:00:00", "k4-h02", sure_sn=120.0, egitim=110.0),            # seed 2 ama B0/k3 değil → SAYILIR + uyarı
            k("H03_ep", 300, "2026-10-22T10:00:00", "k4-h03", sure_sn=200.0, egitim=150.0, meta="duz"),  # düz meta biçimi
            k("R_aday1", 301, "2026-10-22T11:00:00", "k4-kural", sure_sn=70.0, egitim=31.0, cfg_zaman=False),  # zaman dizin adından
            # şef 2026-10-14 (3): süre-geçersiz koşum N_dev'e + gpu_sa'ya SAYILIR, G atamasına GİRMEZ
            k("H07_x", 100, "2026-10-22T12:00:00", "k4-h07", sure_sn=220.0,
              metrics={"val_acc": 0.6, "egitim_sure_sn": 200.0, "sure_gecerli": 0}),               # termal askı: şişmiş süre
            k("H08_y", 100, "2026-10-22T13:00:00", "k4-h08", sure_sn=95.0,
              metrics={"val_acc": 0.6, "egitim_sure_sn": 63.0}),                                    # sure_gecerli alanı yok
            k("H09_k3ek", 102, "2026-10-22T14:00:00", "k3-ek", sure_sn=80.0, egitim=60.0),         # K3.5 sonrası k3-* → SAYILIR + uyarı
        }
        cls.beklenen_neden = {
            "zaman_once": [k("B0_ab94", 100, "2026-10-19T23:59:59", "k4-ebeveyn")],
            "zaman_sonra": [k("B0_ab94", 101, BIT, "k4-ebeveyn")],                                # [bas, bit) yarı açık
            "ad_deseni": [k("KAL_w1_e3", 0, "2026-10-20T11:00:00", "k3-kal"),
                          k("B2_c100_T94_a0001_abc", 3000, "2026-10-20T12:00:00", "b2-c100_T94"),
                          k("R_FINAL_c100", 1000, "2026-10-20T13:00:00", "k5"),
                          k("B1_sabit_T60", 0, "2026-10-20T13:30:00", "k3-b1"),                # şef (2): ^B1_ rakip koşumu
                          k("KAL2_w2_b1024_t2_e9.9", 0, "2026-10-20T13:40:00", "k3-kal2"),     # şef 2026-10-19 #3
                          k("TES_T03_c_w2_b1024_t2_e3_birak", 0, "2026-10-20T13:45:00", "k3-kal-teshis"),
                          k("B0_ab95v2", 7, "2026-10-20T13:50:00", "k3-b0-ab95-v2")],
            "onucus_seed": [k("H01_norm", 900, "2026-10-20T14:00:00", "k4-h01"),
                            k("H01_norm", 901, "2026-10-20T14:01:00", "k4-h01")],
            "k3_b0": [k("B0_ab96", 3, "2026-10-20T15:00:00", "k3-b0"),
                      k("B0_ab94", 0, "2026-10-20T15:05:00", "k3-b0-tekrar"),
                      k("X_bilinmeyen", 4, "2026-10-20T15:10:00", "k3-b0")],
            "rc_sifir_degil": [k("H04_w", 100, "2026-10-20T16:00:00", "k4-h04", rc=95),
                               k("H04_w", 101, "2026-10-20T16:01:00", "k4-h04", rc=98)],
            "damgasiz": [k("H04_w", 102, "2026-10-20T16:02:00", "k4-h04", done=False)],
            "meta_yok": [k("H05_head", 100, "2026-10-20T17:00:00", "k4-h05", meta=None)],
            "veri_degil": [k("B0_ab94", 102, "2026-10-20T17:10:00", "k4-x", veri="tinyimagenet32"),
                           k("rep94_c10", 5, "2026-10-20T17:20:00", "k3-rep94", veri="cifar10", bolum="test",
                             metrics={"test_acc": 0.94, "egitim_sure_sn": 3.1})],     # CIFAR-10 test replikasyonu: kilitten muaf
            "bolum_val_degil": [k("B0_ab94", 103, "2026-10-20T17:30:00", "k4-x", bolum="egitim")],
            "val_acc_yok": [k("H06_cut", 100, "2026-10-20T18:00:00", "k4-h06", metrics={"egitim_sure_sn": 60.0})],
        }
        (r / "20261020-190000_yarim_s1").mkdir()                                              # config.json yok
        cls.beklenen_neden["config_yok"] = ["20261020-190000_yarim_s1"]
        # A sınıfı 2026-10-19 öncesi kuralı (ek_dahil KAPALI) sabitler; ek dahil kuralı D sınıfında
        cls.r = N.say(cls.kok, BAS, BIT, ek_dahil=())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def test_n_dev_ve_sayilan_kume(self):
        self.assertEqual(self.r["n_dev"], 10)
        self.assertEqual({s["run_id"] for s in self.r["sayilan"]}, self.beklenen_sayilan)

    def test_her_dislama_nedeni(self):
        d = self.r["dislanan"]
        self.assertEqual(set(d), set(self.beklenen_neden))
        for neden, adlar in self.beklenen_neden.items():
            with self.subTest(neden=neden):
                self.assertEqual(sorted(x.split(" (")[0] for x in d[neden]), sorted(adlar))
                self.assertEqual(self.r["dislanan_sayi"][neden], len(adlar))

    def test_tekrar_dahil_ve_bayrak(self):
        s = {x["run_id"]: x for x in self.r["sayilan"]}
        tek = [x for x in s.values() if x["tekrar"]]
        self.assertEqual(len(tek), 1)
        self.assertEqual(tek[0]["kuyruk"], "k4-ebeveyn-tekrar")
        self.assertEqual(self.r["tekrar_sayisi"], 1)
        self.assertEqual(self.r["varyant"]["B0_ab94"]["n"], 3)          # s100 + s100 tekrar + s200(-1)
        self.assertEqual(self.r["varyant"]["B0_ab94"]["seedler"], [100, 100, 200])

    def test_gpu_sa_ve_dev_sureler(self):
        self.assertAlmostEqual(self.r["gpu_sa"], (80 + 90 + 85 + 81 + 120 + 200 + 70 + 220 + 95 + 80) / 3600, places=12)
        # dev_sureler: yalnız sure_gecerli=1 (H07 sg=0 ve H08 alan yok → yok)
        self.assertEqual(sorted(self.r["dev_sureler"]), sorted([60.0, 62.0, 61.0, 59.5, 110.0, 150.0, 31.0, 60.0]))
        self.assertAlmostEqual(self.r["varyant"]["H03_ep"]["gpu_sa"], 200 / 3600)

    def test_uyarilar(self):
        u = "\n".join(self.r["uyarilar"])
        self.assertIn("H02_bn_s2", u)            # 0–4 bloğunda B0/k3 olmayan koşum
        self.assertIn(".done yok", u)            # damgasız
        self.assertNotIn("rep94", u)
        self.assertIn("H09_k3ek", u)             # K3.5 sonrası k3-* kuyruğu → uyarı (sayıldı)
        self.assertNotIn("B1_sabit", u)          # B1 artık uyarı değil dışlama
        self.assertIn("G-ATAMA DIŞLAMA ORANI > %10", u)   # 2/10 = %20

    def test_g_atama_sure_gecersiz(self):
        g = self.r["g_atama"]
        self.assertEqual((g["uygun"], g["dislanan"], g["sure_gecersiz"], g["sure_gecerli_yok"], g["egitim_sure_yok"]),
                         (8, 2, 1, 1, 0))
        self.assertAlmostEqual(g["dislanan_oran"], 0.2)
        s = {x["varyant"]: x for x in self.r["sayilan"]}
        self.assertEqual((s["H07_x"]["g_uygun"], s["H08_y"]["g_uygun"]), ("sure_gecersiz", "sure_gecerli_yok"))
        self.assertEqual(self.r["sure_gecersiz_sayisi"], 1)

    def test_bitissiz_acik_uclu(self):
        r = N.say(self.kok, BAS, ek_dahil=())
        self.assertEqual(r["n_dev"], 11)         # BIT anındaki koşum artık pencere içinde
        self.assertIsNone(r["kural"]["bitis"])

    def test_kural_parametreleri_ve_ozellestirme(self):
        k = self.r["kural"]
        self.assertEqual((k["onucus_seed"], k["k3b0_seed"]), ([900, 901], [0, 1, 2, 3, 4]))
        self.assertEqual(k["haric_varyant"], ["^KAL_", "^B2_", "^R_FINAL", "^B1_", "^KAL2_", "^TES_", "^B0_ab95v2"])
        self.assertEqual(k["ek_dahil"], [])
        r = N.say(self.kok, BAS, BIT, haric_varyant=N.VARSAYILAN_HARIC_VARYANT + ("^H01_",), ek_dahil=())
        self.assertEqual(r["n_dev"], 9)
        r = N.say(self.kok, BAS, BIT, haric_varyant=tuple(x for x in N.VARSAYILAN_HARIC_VARYANT if x != "^B1_"), ek_dahil=())
        self.assertEqual(r["n_dev"], 11)                                           # ^B1_ çıkarılırsa B1 sayılır
        r = N.say(self.kok, BAS, BIT, haric_varyant=("^KAL_", "^B2_", "^R_FINAL", "^B1_"), ek_dahil=())   # eski liste
        self.assertEqual(r["n_dev"], 13)
        r = N.say(self.kok, BAS, BIT)                                # varsayılan ek_dahil ^KAL2_: pencere içi KAL2 SAYILIR
        self.assertEqual((r["n_dev"], r["ek_dahil_n"]), (11, 1))
        self.assertEqual(r["kural"]["ek_dahil"], ["^KAL2_"])

    def test_cli_ciktilar_ve_pareto_pay_uyumu(self):
        od = self.kok / "cikti"
        rc = N.main(["--kok", str(self.kok), "--baslangic", BAS, "--bitis", BIT, "--cikti", str(od / "n_dev.json"),
                     "--G", "30", "60", "120", "--ek-dahil-yok"])
        self.assertEqual(rc, 0)
        j = json.loads((od / "n_dev.json").read_text(encoding="utf-8"))
        ds = json.loads((od / "dev_sureler.json").read_text(encoding="utf-8"))
        self.assertEqual(j["n_dev"], 10)
        self.assertIsInstance(ds, list)
        self.assertEqual(sorted(ds), sorted(self.r["dev_sureler"]))
        self.assertEqual(len(j["betik_sha256"]), 64)
        # b2_tpe.py pareto-pay doğrudan okur (ayrı süreç; bu süreç optuna/torch içe aktarmaz)
        p = subprocess.run([sys.executable, str(WS / "scripts" / "b2_tpe.py"), "pareto-pay", "--n-b2", str(j["n_dev"]),
                            "--dev-sureler", str(od / "dev_sureler.json"), "--G", "30", "60", "120"],
                           capture_output=True, text=True, encoding="utf-8", timeout=120,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        self.assertEqual(p.returncode, 0, p.stderr)
        pp = json.loads(p.stdout)
        self.assertEqual(pp["dev_sayim"], [1, 5, 2])   # log-en yakın: 31→30; 59.5/60/60/61/62→60; 110, 150→120 (H07 200 sn YOK)
        self.assertEqual(pp["dev_toplam"], 8)
        g = j["g_dokum"]["noktalar"]                     # G dökümü pareto-pay atamasıyla AYNI
        self.assertEqual([o["n"] for o in g], pp["dev_sayim"])
        self.assertAlmostEqual(g[2]["gpu_sa"], (120 + 200) / 3600, places=12)   # H02 (110 sn) + H03 (150 sn) → 120
        self.assertEqual(j["g_dokum"]["atanamayan"], 2)                          # H07 (sg=0) + H08 (alan yok)
        self.assertAlmostEqual(sum(o["gpu_sa_olcekli"] for o in g), j["gpu_sa"], places=12)   # ölçekli toplam = N_dev GPU-sa
        atanan = sum(o["duvar_sn"] for o in g)
        self.assertAlmostEqual(g[1]["gpu_sa_olcekli"], j["duvar_sn_toplam"] * g[1]["duvar_sn"] / atanan / 3600, places=12)
        self.assertEqual(N.main(["--kok", str(self.kok), "--baslangic", BAS, "--cikti", str(od / "x.json"), "--G", "60", "30"]), 2)

    def test_arguman_hatalari_rc2(self):
        self.assertEqual(N.main(["--kok", str(self.kok), "--baslangic", "dün"]), 2)
        self.assertEqual(N.main(["--kok", str(self.kok), "--baslangic", BIT, "--bitis", BAS]), 2)
        self.assertEqual(N.main(["--kok", str(self.kok / "yok"), "--baslangic", BAS]), 2)

    def test_torch_ice_aktarilmadi(self):
        self.assertNotIn("torch", sys.modules)


class D_EkDahilKAL2(unittest.TestCase):
    """Şef 2026-10-19: KAL2 CIFAR-100 val koşumları B2 lehine N_dev'e eklenir (pencere başı + ad deseninden muaf)."""

    @classmethod
    def setUpClass(cls):
        cls.kok = gecici()
        r = cls.kok / "runs"
        k = lambda *a, **kw: kosum(r, *a, **kw)  # noqa: E731
        cls.kal2 = {
            k("KAL2_w1_b1024_t2_e3", 0, "2026-10-19T04:54:23", "k3-kal2", sure_sn=50.0, egitim=16.6),      # → ½T (30)
            k("KAL2_w1_b1024_t2_e9.9", 0, "2026-10-19T05:00:12", "k3-kal2", sure_sn=87.3, egitim=52.6),    # → T (60)
            k("KAL2_w2_b1024_t2_e9.9", 0, "2026-10-19T05:05:42", "k3-kal2", sure_sn=190.0, egitim=140.0),  # → 2T (120)
            k("KAL2_w1_b1024_t2_e3", 0, "2026-10-19T05:52:53", "k3-kal2", sure_sn=50.0, egitim=16.7,
              ad="20261019-055253_KAL2_w1_b1024_t2_e3_s0"),                                                 # aynı-seed tekrar: AYRI
        }
        cls.ebeveyn = k("B0_ab94", 100, "2026-10-20T10:00:00", "k4-ebeveyn", sure_sn=80.0, egitim=60.0)
        cls.disla = {
            "veri_degil": [k("KAL2_tiny_w1_b1024_t2_e3", 0, "2026-10-19T05:54:51", "k3-kal2-hedef", veri="tinyimagenet32",
                             metrics={"dogruluk_gizli": 1, "saglik_ok": True, "egitim_sure_sn": 30.0, "sure_gecerli": 1})],
            "rc_sifir_degil": [k("KAL2_in32_w1.5_b2048", 0, "2026-10-19T07:18:00", "k3-kal2-hedef", rc=98,
                                 veri="imagenet32_100", metrics={"dogruluk_gizli": 1})],
            "zaman_once": [k("KAL_w1_e3", 0, "2026-10-18T20:00:00", "k3-kal"),                       # eski KAL_: ek dahil DEĞİL
                           k("B0_ab94", 101, "2026-10-19T06:00:00", "k4-erken")],                    # sıradan koşum pencere öncesi
            "zaman_sonra": [k("KAL2_w1_b512_t2_e3", 0, BIT, "k3-kal2")],                               # bitiş sınırı ek dahile de
            "onucus_seed": [k("KAL2_w1_b1024_t2_e3", 900, "2026-10-19T04:50:00", "k3-kal2")],
        }
        cls.r = N.say(cls.kok, BAS, BIT, G=[30, 60, 120])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def test_sayim_ve_bayrak(self):
        self.assertEqual(self.r["n_dev"], 5)
        self.assertEqual({s["run_id"] for s in self.r["sayilan"]}, self.kal2 | {self.ebeveyn})
        self.assertEqual(self.r["ek_dahil_n"], 4)
        self.assertAlmostEqual(self.r["ek_dahil_gpu_sa"], (50 + 87.3 + 190 + 50) / 3600, places=12)
        self.assertAlmostEqual(self.r["gpu_sa"], (50 + 87.3 + 190 + 50 + 80) / 3600, places=12)
        self.assertEqual(sum(1 for s in self.r["sayilan"] if s["ek_dahil"]), 4)
        self.assertEqual(self.r["varyant"]["KAL2_w1_b1024_t2_e3"]["n"], 2)

    def test_dislamalar(self):
        d = self.r["dislanan"]
        for neden, adlar in self.disla.items():
            with self.subTest(neden=neden):
                self.assertEqual(sorted(x.split(" (")[0] for x in d[neden]), sorted(adlar))
        self.assertNotIn("ad_deseni", d)

    def test_uyari_yok(self):
        u = "\n".join(self.r["uyarilar"])
        self.assertNotIn("KAL2_", u)            # seed 0 / k3-* uyarıları ek dahil koşumlarda basılmaz

    def test_g_atamasi_ve_pareto_uyumu(self):
        g = self.r["g_dokum"]["noktalar"]
        self.assertEqual([o["n"] for o in g], [2, 2, 1])   # 16.6/16.7→30; 52.6, 60→60; 140→120
        self.assertAlmostEqual(sum(o["gpu_sa_olcekli"] for o in g), self.r["gpu_sa"], places=12)
        self.assertEqual(sorted(self.r["dev_sureler"]), sorted([16.6, 16.7, 52.6, 140.0, 60.0]))
        od = self.kok / "p"
        self.assertEqual(N.main(["--kok", str(self.kok), "--baslangic", BAS, "--bitis", BIT, "--cikti", str(od / "n.json"),
                                 "--G", "30", "60", "120"]), 0)
        p = subprocess.run([sys.executable, str(WS / "scripts" / "b2_tpe.py"), "pareto-pay", "--n-b2", "5",
                            "--dev-sureler", str(od / "dev_sureler.json"), "--G", "30", "60", "120"],
                           capture_output=True, text=True, encoding="utf-8", timeout=120,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["dev_sayim"], [2, 2, 1])            # pareto-pay KAL2'yi aynı atar

    def test_kapali_eski_kural(self):
        r = N.say(self.kok, BAS, BIT, ek_dahil=())
        self.assertEqual((r["n_dev"], r["ek_dahil_n"]), (1, 0))
        od = self.kok / "c"
        self.assertEqual(N.main(["--kok", str(self.kok), "--baslangic", BAS, "--bitis", BIT, "--cikti", str(od / "a.json"),
                                 "--ek-dahil-yok"]), 0)
        self.assertEqual(json.loads((od / "a.json").read_text(encoding="utf-8"))["n_dev"], 1)
        self.assertEqual(N.main(["--kok", str(self.kok), "--baslangic", BAS, "--bitis", BIT, "--cikti", str(od / "b.json")]), 0)
        self.assertEqual(json.loads((od / "b.json").read_text(encoding="utf-8"))["n_dev"], 5)
        self.assertEqual(N.main(["--kok", str(self.kok), "--baslangic", BAS, "--cikti", str(od / "x.json"),
                                 "--ek-dahil-yok", "--ek-dahil", "^KAL2_"]), 2)

    def test_ek_dahil_test_kilidi_rc3(self):
        kok = gecici()
        try:
            kosum(kok / "runs", "KAL2_w1_b1024_t2_e3", 0, "2026-10-19T04:54:23", "k3-kal2",
                  metrics={"val_acc": 0.5, "test_acc": 0.5, "egitim_sure_sn": 16.6, "sure_gecerli": 1})
            with self.assertRaises(N.SayimHatasi) as c:
                N.say(kok, BAS)
            self.assertEqual(c.exception.rc, 3)
            self.assertEqual(N.say(kok, BAS, ek_dahil=())["n_dev"], 0)    # kapalıyken pencere dışı → denetlenmez (eski davranış)
        finally:
            shutil.rmtree(kok, ignore_errors=True)


class C_GAtamaEsik(unittest.TestCase):
    def test_esik_alti_uyari_oneksiz_ustu_onekli(self):
        kok = gecici()
        try:
            r = kok / "runs"
            for i in range(10):
                kosum(r, "H01_norm", 100 + i, f"2026-10-20T10:{i:02d}:00", "k4-h01")
            kosum(r, "H01_norm", 120, "2026-10-20T11:00:00", "k4-h01",
                  metrics={"val_acc": 0.6, "egitim_sure_sn": 90.0, "sure_gecerli": 0})
            x = N.say(kok, BAS, G=[30, 60, 120])
            self.assertEqual((x["n_dev"], x["g_atama"]["dislanan"], len(x["dev_sureler"])), (11, 1, 10))
            u = "\n".join(x["uyarilar"])
            self.assertIn("G atamasından dışlandı", u)
            self.assertNotIn("G-ATAMA DIŞLAMA ORANI", u)                   # 1/11 = %9.1 ≤ %10
            self.assertEqual([o["n"] for o in x["g_dokum"]["noktalar"]], [0, 10, 0])   # 90 sn'lik sg=0 koşum 120'ye ATANMADI
            kosum(r, "H01_norm", 121, "2026-10-20T11:01:00", "k4-h01",
                  metrics={"val_acc": 0.6, "egitim_sure_sn": 90.0, "sure_gecerli": 0})
            u = "\n".join(N.say(kok, BAS)["uyarilar"])
            self.assertIn("G-ATAMA DIŞLAMA ORANI > %10", u)                # 2/12 = %16.7
        finally:
            shutil.rmtree(kok, ignore_errors=True)


class B_NDevTestKilidi(unittest.TestCase):
    def setUp(self):
        self.kok = gecici()
        self.runs = self.kok / "runs"
        self.runs.mkdir()
        kosum(self.runs, "B0_ab94", 100, "2026-10-20T10:00:00", "k4-ebeveyn")

    def tearDown(self):
        shutil.rmtree(self.kok, ignore_errors=True)

    def test_pencere_icinde_test_metrigi_rc3(self):
        kosum(self.runs, "H01_norm", 100, "2026-10-20T11:00:00", "k4-h01",
              metrics={"val_acc": 0.6, "test_acc": 0.59, "egitim_sure_sn": 60.0})
        cikti = self.kok / "c" / "n_dev.json"
        self.assertEqual(N.main(["--kok", str(self.kok), "--baslangic", BAS, "--cikti", str(cikti)]), 3)
        self.assertFalse(cikti.exists())                                   # sayım yazılmadı
        with self.assertRaises(N.SayimHatasi) as c:
            N.say(self.kok, BAS)
        self.assertEqual(c.exception.rc, 3)
        self.assertIn("H01_norm", str(c.exception))

    def test_dislanan_adli_ve_cokmus_kosumda_da_rc3(self):
        kosum(self.runs, "B2_c100_T94_a0002_x", 3000, "2026-10-20T11:00:00", "b2-c100_T94", rc=1,
              metrics={"test_acc": 0.5})                                   # ad deseniyle dışlanacak olsa da: kilit ihlali
        with self.assertRaises(N.SayimHatasi) as c:
            N.say(self.kok, BAS)
        self.assertEqual(c.exception.rc, 3)

    def test_pencere_disi_test_ve_cifar10_replikasyon_rc0(self):
        kosum(self.runs, "rep94_c10", 0, "2026-10-12T10:00:00", "k3-rep94", veri="cifar10", bolum="test",
              metrics={"test_acc": 0.94})                                  # pencere öncesi
        kosum(self.runs, "rep94_c10", 1, "2026-10-21T10:00:00", "k3-rep94", veri="cifar10", bolum="test",
              metrics={"test_acc": 0.94})                                  # pencere içi ama CIFAR-10 resmî test (muaf)
        r = N.say(self.kok, BAS)
        self.assertEqual(r["n_dev"], 1)


# ═════════════════════ koşucu → SONUC_B2.md sonuna bölüm ═════════════════════
BOLUM_BASLIK = "## n_dev_say testleri (test_n_dev.py)"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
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

        def addSubTest(self, t, st, e):
            super().addSubTest(t, st, e)
            if e is not None:
                self._e(st, "KALDI", self._exc_info_to_string(e, t))

    t0 = time.time()
    sonuc = unittest.TextTestRunner(verbosity=2, resultclass=Sonuc, stream=sys.stdout).run(suite)
    top = time.time() - t0
    torch_yuklu = "torch" in sys.modules
    L = [BOLUM_BASLIK, "", f"Koşu: {datetime.now().isoformat(timespec='seconds')} · `CUDA_VISIBLE_DEVICES=\"\" $PY "
         f"scripts/testler/test_n_dev.py` (BelowNormal, 2 iş parçacığı; geçici sahte runs ağacı) · python {sys.version.split()[0]} · "
         f"torch içe aktarıldı mı: **{torch_yuklu}** · toplam süre {top:.1f} sn", "",
         f"**Özet:** testsRun={sonuc.testsRun}, failures={len(sonuc.failures)}, errors={len(sonuc.errors)}, "
         f"skipped={len(sonuc.skipped)}", "", "| Test | Durum | Süre (sn) |", "|---|---|---|"]
    for tid, d, s, _ in kayit:
        L.append(f"| `{tid}` | {d} | {s:.2f} |")
    hatalar = [(tid, m) for tid, d, _, m in kayit if d in ("KALDI", "HATA")]
    if hatalar:
        L += ["", "### Hatalar"] + [f"#### {tid}\n```\n{m}\n```" for tid, m in hatalar]
    hedef = TESTLER / "SONUC_B2.md"
    eski = hedef.read_text(encoding="utf-8") if hedef.exists() else ""
    if BOLUM_BASLIK in eski:                       # önceki n_dev bölümünü değiştir (bölüm dosyanın sonundadır)
        eski = eski[:eski.index(BOLUM_BASLIK)].rstrip("\n") + "\n"
    hedef.write_text(eski + ("\n" if eski else "") + "\n".join(L) + "\n", encoding="utf-8")
    ok = sonuc.wasSuccessful() and not torch_yuklu
    print(f"NDEV_TEST_OZET ok={ok} run={sonuc.testsRun} fail={len(sonuc.failures)} err={len(sonuc.errors)} "
          f"torch_yuklu={torch_yuklu} sure={top:.1f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

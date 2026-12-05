# -*- coding: utf-8 -*-
"""muhur.py — CPU testleri (GPU YOK, torch İÇE AKTARILMAZ). Gerçek ON-KAYIT'a, runs/'a, sonuclar/'a YAZILMAZ: her sınıf geçici bir
sahte kök kurar (E:\\yzmakaleuretimskill\\.tmp\\muhurtest_*; gerçek kalibrasyon + uygunluk dosyalarının KOPYASI, sahte CIFAR-100 val
koşumları, sahte ON-KAYIT). Son test gerçek ON-KAYIT'ın sha256'sının test boyunca değişmediğini denetler.

Koşturma (Git Bash, env.sh):  CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_muhur.py
  A  hazirla: R JSON'ları, N_dev, pareto-pay, uzay özeti/kapsama, σ̂_d kuralı (havuz + F testi), n_uç, tur 4 dökümü; DUR durumları
  B  kontrol: işaret listesi, değer izleri, rc
  C  muhurle: önkoşullar, MUHUR.json/.txt/kopya, sha doğruluğu, üzerine yazmama, hazirla sonrası değişiklik/yeni koşum → rc=2
  D  b2-dondur, t94-hedef, kilit-kontrol
  E  b2_tpe runbook komut zinciri (sahte kip): T_94 → ½T (--ek-baslangic) → sürdürme → ayar çelişkisi rc=2
  F  gerçek veride salt-okunur: σ̂_d kuralı B0 hücreleri = tahlil-tur2-3 kural_resmi; gerçek ON-KAYIT değişmedi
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

import contextlib  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

TESTLER = Path(__file__).resolve().parent
WS = TESTLER.parents[1]
sys.path.insert(0, str(WS / "scripts"))

import muhur as M  # noqa: E402
import b2_tpe as B2  # noqa: E402
import istatistik as I  # noqa: E402
import guc_hesabi as GH  # noqa: E402

TMP_KOK = Path(r"E:\yzmakaleuretimskill\.tmp")
GERCEK_ONKAYIT = WS / "hipotezler" / "ON-KAYIT-TASLAK.md"
GERCEK_ONKAYIT_SHA0 = hashlib.sha256(GERCEK_ONKAYIT.read_bytes()).hexdigest()
GERCEK_KAL = WS / "sonuclar" / "kalibrasyon" / "butce_kalibrasyon.json"
GERCEK_UYG = WS / "sonuclar" / "kalibrasyon" / "hucre_uygunluk.json"
GERCEK_CIKTI = (WS / "sonuclar" / "muhur", WS / "sonuclar" / "r_hyp")


def _durum(p):
    return sorted((str(x.relative_to(p)), x.stat().st_mtime_ns) for x in p.rglob("*")) if p.exists() else None


GERCEK_CIKTI_DURUM0 = {str(p): _durum(p) for p in GERCEK_CIKTI}
T0 = datetime(2026, 10, 20, 1, 0, 0)

SAHTE_ONKAYIT = """# TASLAK — MÜHÜRLENMEDİ
# Ön Kayıt (sahte, test)
## 2.3
- N_dev `[MÜHÜR-ÖNCESİ: H11 sonrası — N_dev]`
## 3.2
- R `[MÜHÜR-ÖNCESİ — K4 SONUCUNA BAĞLI: R]`
"""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jyaz(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")


class Buf(io.StringIO):
    """main()'lerin sys.stdout.reconfigure çağrısına dayanıklı yakalayıcı."""

    def reconfigure(self, **kw):
        pass


def sessiz(f, *a, **kw):
    with contextlib.redirect_stdout(Buf()), contextlib.redirect_stderr(Buf()):
        return f(*a, **kw)


def cli(kok, *argv):
    buf, err = Buf(), Buf()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = M.main(["--kok", str(kok), *argv])
    return rc, buf.getvalue() + err.getvalue()


class Sayac:
    n = 0


def kosum(kok, varyant, seed, kuyruk, val_acc, egitim, veri="cifar100", bolum="val", rc=0, done=True, sure_gecerli=1,
          metrics_ek=None, komut=None, zaman=None):
    Sayac.n += 1
    t = zaman or (T0 + timedelta(seconds=7 * Sayac.n))
    ad = f"{t.strftime('%Y%m%d-%H%M%S')}_{varyant}_s{seed}"
    d = Path(kok) / "runs" / ad
    while d.exists():
        d = Path(str(d) + "-1")
    d.mkdir(parents=True)
    jyaz(d / "config.json", {"run_id": d.name, "varyant": varyant, "seed": str(seed), "kuyruk": kuyruk, "asama": 3,
                             "baslangic": t.isoformat(timespec="seconds"),
                             "komut": komut or ["py", "rakip_kos.py", "--betik", "airbench94", "--veri", veri, "--bolum", bolum,
                                                "--norm", "kaynak"]})
    m = {"val_acc": val_acc, "egitim_sure_sn": egitim, "sure_gecerli": sure_gecerli, "seed": seed, **(metrics_ek or {})}
    jyaz(d / "metrics.json", m)
    jyaz(d / "meta.json", {"betik": "airbench94", "veri": {"veri": veri, "bolum": bolum, "egitim_kumesi": "split"}})
    if done:
        jyaz(d / ".done", {"rc": rc, "sure_sn": egitim + 37.0, "bitis": t.isoformat(timespec="seconds"), "metrics": m})
    return d


def degerler_uret(rng, n, ort, sd):
    x = rng.normal(0, 1, n)
    x = (x - x.mean()) / x.std(ddof=1)
    return list(ort + sd * x)          # örnek std TAM olarak sd


SD = {"B0": 0.0030, "H03_05": 0.0042, "H03_2": 0.0030, "C": 0.0035, "B": 0.0033, "A": 0.0050}


def sahte_kok(sd_ek=None, eksik=None, cift=None, iraksa=None):
    """Sahte WS: ON-KAYIT, kalibrasyon kopyaları, tur 1 B0/H03 hücreleri + H11 C/B/A × G × 300–314."""
    TMP_KOK.mkdir(parents=True, exist_ok=True)
    kok = Path(tempfile.mkdtemp(prefix="muhurtest_", dir=str(TMP_KOK)))
    (kok / "hipotezler").mkdir()
    (kok / "hipotezler" / "ON-KAYIT-TASLAK.md").write_text(SAHTE_ONKAYIT, encoding="utf-8")
    (kok / "sonuclar" / "kalibrasyon").mkdir(parents=True)
    shutil.copy2(GERCEK_KAL, kok / "sonuclar" / "kalibrasyon" / GERCEK_KAL.name)
    shutil.copy2(GERCEK_UYG, kok / "sonuclar" / "kalibrasyon" / GERCEK_UYG.name)
    sd = dict(SD, **(sd_ek or {}))
    rng = np.random.default_rng(7)
    vals = {}
    b0 = degerler_uret(rng, 20, 0.695, sd["B0"])
    for i, s in enumerate(list(range(100, 105)) + list(range(200, 215))):
        kosum(kok, "B0_ab94", s, "k4-tur1-v2" if s < 200 else "k4-tur1-dogrulama", b0[i], 52.4)
    vals["B0"] = b0
    for ad, var, eg, k in (("H03_05", "H03_ep0p5x", 26.8, 0.615), ("H03_2", "H03_ep2x", 104.8, 0.725)):
        v = degerler_uret(rng, 15, k, sd[ad])
        for i, s in enumerate(range(200, 215)):
            kosum(kok, var, s, "k4-tur1-v2", v[i], eg)
        vals[ad] = v
    for a in "CBA":
        for g, G in zip(M.G_ETIKET, M.GRID):
            v = degerler_uret(rng, 15, 0.70, sd.get(f"{a}_{g}", sd[a]))
            vals[f"{a}_{g}"] = v
            for i, s in enumerate(range(300, 315)):
                if eksik == (a, g, s):
                    continue
                acc = 0.01 if iraksa == (a, g, s) else v[i]
                kosum(kok, f"H11_{a}_{g}", s, "k4-tur4", acc, G * 1.002)
                if cift == (a, g, s):
                    kosum(kok, f"H11_{a}_{g}", s, "k4-tur4-v2", v[i], G)
    # analize girmeyenler: duman s900 (N_dev'e girmez), K3 B0 seed 0 (pencere öncesi)
    kosum(kok, "H11_A_g05_duman", 900, "k4-tur4-duman", 0.5, 26.2)
    kosum(kok, "B0_ab94", 0, "k3-b0", 0.69, 52.4, zaman=datetime(2026, 10, 18, 12, 0, 0))
    return kok, vals


def bagimsiz_sigma(hucreler):
    sds = [100 * float(np.std(x, ddof=1)) for x in hucreler]
    dfs = [len(x) - 1 for x in hucreler]
    havuz = math.sqrt(sum(d * s * s for d, s in zip(dfs, sds)) / sum(dfs))
    return sds, havuz


def doldur_onkayit(kok, d):
    """Şefin doldurduğu ON-KAYIT taklidi: işaretler yerine metin önerileri."""
    mo = d["metin_onerileri"]
    metin = "# MÜHÜRLÜ ön kayıt (sahte)\n## 2.3\n- " + mo["§2.3_N_dev"] + "\n- " + mo["§2.3_uzay"] + "\n## 3.2\n- " + mo["§3.2_R"] + \
            "\n- " + mo["§3.2_H04"] + "\n## 5\n- " + mo["§5_sigma"] + "\n- " + mo["§5_n_uc"] + "\n## 13\n- " + mo["§13"] + "\n"
    (Path(kok) / "hipotezler" / "ON-KAYIT-TASLAK.md").write_text(metin, encoding="utf-8")


class A_Hazirla(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok, cls.vals = sahte_kok()
        cls.ok_sha0 = sha(cls.kok / "hipotezler" / "ON-KAYIT-TASLAK.md")
        cls.rc, cls.cikti = cli(cls.kok, "hazirla", "--aday", "B")
        cls.d = json.loads((cls.kok / "sonuclar" / "muhur" / "muhur_degerleri.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def test_rc_ve_onkayit_degismedi(self):
        self.assertEqual(self.rc, 0, self.cikti)
        self.assertEqual(sha(self.kok / "hipotezler" / "ON-KAYIT-TASLAK.md"), self.ok_sha0)

    def test_r_json(self):
        for kisa, veri in M.R_KISA:
            p = self.kok / "sonuclar" / "r_hyp" / f"R_{kisa}_params.json"
            j = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual((j["aday"], j["girdi"]["veri"]), ("B", veri))
            self.assertEqual(self.d["r_json"][kisa]["sha256"], sha(p))
        cg = self.d["r_ozet"]["cifar100_G"]
        self.assertEqual([x["adim"] for x in cg], [454, 924, 1864])          # H11 §1a B satırı
        self.assertAlmostEqual(cg[1]["epoch"], 10.6128, places=3)
        self.assertEqual(self.d["r_ozet"]["a_c"], {"m": 1.0, "lr": math.log10(2.0)})

    def test_n_dev_ve_pay(self):
        nd = self.d["n_dev"]
        self.assertEqual(nd["n_dev"], 20 + 30 + 135)                        # duman s900 + K3 B0 dışarıda
        self.assertEqual([o["n"] for o in nd["g_dokum"]["noktalar"]], [60, 65, 60])
        pp = self.d["pareto_pay"]
        self.assertEqual(pp["pay"], [70, 70, 70])                           # 60/65/60 → taban 70
        self.assertEqual(pp["deneme"], [10, 10, 10])
        self.assertTrue((self.kok / "sonuclar" / "muhur" / "n_dev.json").exists())
        self.assertEqual(json.loads((self.kok / "sonuclar" / "muhur" / "dev_sureler.json").read_text(encoding="utf-8")).__len__(), 185)

    def test_b2_komutlari(self):
        k = self.d["b2_plan"]["komutlar"]
        self.assertEqual([x["calisma"] for x in k], ["c100_T94", "c100_T94x05", "c100_T94x2"])   # T_94 ÖNCE
        self.assertNotIn("--ek-baslangic", k[0]["komut"])
        for x in k[1:]:
            self.assertIn("--ek-baslangic $WS/sonuclar/b2/c100_T94/dondurulmus.json", x["komut"])
        for x in k:
            self.assertIn("--head-lr-m-yildiz 10 --head-lr-m-max-test 40", x["komut"])
            self.assertIn(f"--n-b2 {x['n_b2']} ", x["komut"])
            self.assertIn("--kip gercek", x["komut"])
        self.assertGreater(self.d["b2_plan"]["toplam_tahmin_gpu_sa"], 0)

    def test_uzay(self):
        self.assertEqual(self.d["uzay"]["c100"]["uzay_ozeti"], M.BEKLENEN_UZAY_OZETI)
        self.assertEqual(self.d["uzay"]["c100"]["kapsanmayan"], [])
        self.assertEqual(self.d["uzay"]["tiny"]["kapsanmayan"], [])
        self.assertEqual(self.d["uzay"]["c100"]["head_lr_ust"], 40.0)
        j = json.loads((self.kok / "sonuclar" / "muhur" / "b2_uzay_tiny.json").read_text(encoding="utf-8"))
        self.assertIsNotNone(j["uzay_parametreleri"]["hedef_genislet"])

    def test_kalibrasyon_sha(self):
        for v in self.d["kalibrasyon"].values():
            self.assertTrue(v["ayni"])

    def test_sigma_bagimsiz_hesapla_ayni(self):
        h = [self.vals["B0"], self.vals["H03_05"], self.vals["H03_2"]] + [self.vals[f"B_{g}"] for g in M.G_ETIKET]
        sds, havuz = bagimsiz_sigma(h)
        sg = self.d["sigma"]
        self.assertEqual(len(sg["hucreler"]), 6)
        for a, b in zip(sds, [x["sd_pp"] for x in sg["hucreler"]]):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(sg["havuz_sd_pp"], havuz, places=9)
        self.assertEqual(sg["buyuk"], [])
        self.assertAlmostEqual(sg["s_star_pp"], havuz, places=9)
        self.assertAlmostEqual(sg["sigma_d_hat_pp"], math.sqrt(2) * havuz, places=9)
        self.assertEqual(sg["n_hat"], I.seed_sayisi(math.sqrt(2) * havuz / 100)["n"])
        self.assertEqual(sg["n"], 40)
        self.assertFalse(sg["kullaniciya_bildir"])
        self.assertTrue(all(abs(x["esik"] - 0.05 / 6) < 1e-12 for x in sg["hucreler"]))

    def test_n_uc(self):
        nu = self.d["n_uc"]
        rng = np.random.default_rng(20261019)
        sd5 = GH.hp5_sd(rng, err_a=1 - np.mean(self.vals["H03_05"]), err_b=1 - np.mean(self.vals["H03_2"]),
                        sd_a=float(np.std(self.vals["H03_05"], ddof=1)), sd_b=float(np.std(self.vals["H03_2"], ddof=1)))[0]
        self.assertAlmostEqual(nu["sd_d_rel"], sd5, places=12)
        n5 = I.seed_sayisi(sd5, delta=GH.DELTA_REL, m=9)["n"]
        self.assertEqual(nu["formul_n"], n5)
        self.assertEqual(nu["n_uc"], 69 if n5 <= 69 else None)

    def test_tur4_dokumu(self):
        t4 = self.d["tur4"]
        self.assertEqual(len(t4["hucreler"]), 9)
        for h in t4["hucreler"].values():
            self.assertEqual((h["rc0"], h["eksik_seed"], h["iraksama"], h["bant_disi"]), (15, [], [], []))
        self.assertEqual(t4["dusen_aday_iraksama"], [])

    def test_metin_onerileri(self):
        mo = self.d["metin_onerileri"]
        self.assertIn("**N_dev = 185**", mo["§2.3_N_dev"])
        self.assertIn("**R = B**", mo["§3.2_R"])
        self.assertIn("yanlışlandı", mo["§3.2_H04"])
        self.assertIn(M.BEKLENEN_UZAY_OZETI, mo["§2.3_uzay"])
        self.assertIn("n = 40", mo["§5_sigma"])

    def test_hazirla_yeniden_kosulabilir(self):
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 0, out)


class A2_HazirlaDurumlari(unittest.TestCase):
    def tearDown(self):
        shutil.rmtree(self.kok, ignore_errors=True)

    def test_f_testi_en_kotu_hucre_ve_bildirim(self):
        self.kok, vals = sahte_kok(sd_ek={"B_g1": 0.0110})            # tek hücre ≈3× → F anlamlı (üçü birden olsa birbirini maskeler)
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 0, out)
        d = json.loads((self.kok / "sonuclar" / "muhur" / "muhur_degerleri.json").read_text(encoding="utf-8"))
        sg = d["sigma"]
        self.assertEqual(sg["buyuk"], ["H11_B_g1 @52.42 (300–314)"])
        self.assertAlmostEqual(sg["s_star_pp"], 1.10, places=9)
        self.assertEqual(sg["s_star_kaynak"], "en_kotu_hucre")
        self.assertGreater(sg["n_hat"], 40)
        self.assertIsNone(sg["n"])
        self.assertTrue(sg["kullaniciya_bildir"])
        self.assertTrue(any("BİLDİR" in u for u in d["uyarilar"]))
        # muhurle: bildirimde kullanıcı kararı (--n) zorunlu; n < 40 reddedilir
        doldur_onkayit(self.kok, d)
        rc, out = cli(self.kok, "muhurle")
        self.assertEqual(rc, 2)
        self.assertIn("--n", out)
        rc, out = cli(self.kok, "muhurle", "--n", "30")
        self.assertEqual(rc, 2)
        self.assertFalse((self.kok / "sonuclar" / "muhur" / "MUHUR.json").exists())
        rc, out = cli(self.kok, "muhurle", "--n", "45")
        self.assertEqual(rc, 0, out)
        m = json.loads((self.kok / "sonuclar" / "muhur" / "MUHUR.json").read_text(encoding="utf-8"))
        self.assertEqual((m["n"], m["ozet"]["n"], m["n_uc"]), (45, 45, 69))

    def test_eksik_seed_dur(self):
        self.kok, _ = sahte_kok(eksik=("B", "g1", 307))
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 2)
        self.assertIn("eksik seed [307]", out)
        self.assertFalse((self.kok / "sonuclar" / "muhur" / "muhur_degerleri.json").exists())

    def test_eksik_seed_baska_adayda_engel_degil(self):
        self.kok, _ = sahte_kok(eksik=("A", "g1", 307))
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 0, out)
        d = json.loads((self.kok / "sonuclar" / "muhur" / "muhur_degerleri.json").read_text(encoding="utf-8"))
        self.assertEqual(d["tur4"]["hucreler"]["A_g1"]["eksik_seed"], [307])
        self.assertIn("A_g1", d["metin_onerileri"]["§10_24_tur4"])

    def test_cift_seed_dur(self):
        self.kok, _ = sahte_kok(cift=("C", "g2", 301))
        rc, out = cli(self.kok, "hazirla", "--aday", "C")
        self.assertEqual(rc, 2)
        self.assertIn("çift seed", out)

    def test_secilen_aday_iraksama_dur(self):
        self.kok, _ = sahte_kok(iraksa=("A", "g05", 303))
        rc, out = cli(self.kok, "hazirla", "--aday", "A")
        self.assertEqual(rc, 2)
        self.assertIn("ıraksamalı", out)

    def test_baska_aday_iraksama_raporlanir(self):
        self.kok, _ = sahte_kok(iraksa=("A", "g05", 303))
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 0, out)
        d = json.loads((self.kok / "sonuclar" / "muhur" / "muhur_degerleri.json").read_text(encoding="utf-8"))
        self.assertEqual(d["tur4"]["dusen_aday_iraksama"], ["A"])

    def test_damgasiz_kosum_dur(self):
        self.kok, _ = sahte_kok()
        kosum(self.kok, "H11_B_g1", 399, "k4-tur4", 0.7, 52.4, done=False)
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 2)
        self.assertIn("damgasız", out)

    def test_test_metrigi_rc3(self):
        self.kok, _ = sahte_kok()
        kosum(self.kok, "H11_B_g1", 398, "k4-tur4", 0.7, 52.4, metrics_ek={"test_acc": 0.7})
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 3, out)

    def test_kilit_aciksa_rc3(self):
        self.kok, _ = sahte_kok()
        (self.kok / "sonuclar" / "TEST_KILIDI_ACIK").write_text("x", encoding="utf-8")
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 3)

    def test_a_secilirse_h04_metni_ve_ac(self):
        self.kok, _ = sahte_kok()
        rc, out = cli(self.kok, "hazirla", "--aday", "A")
        self.assertEqual(rc, 0, out)
        d = json.loads((self.kok / "sonuclar" / "muhur" / "muhur_degerleri.json").read_text(encoding="utf-8"))
        self.assertIn("A seçildi", d["metin_onerileri"]["§3.2_H04"])
        self.assertIn("w", d["r_ozet"]["a_c"])
        self.assertTrue(d["r_ozet"]["cifar100_G"][0]["min_adim_muaf"])     # Ş6: A@½T 169 adım


class B_Kontrol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok, _ = sahte_kok()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def test_1_isaretler_listelenir(self):
        rc, out = cli(self.kok, "kontrol")
        self.assertEqual(rc, 1)
        r = M.kontrol(self.kok)
        self.assertEqual([x["satir"] for x in r["isaretler"]], [4, 6])
        self.assertEqual(r["isaret_sayisi"], 2)

    def test_2_isaretsiz_ama_degerler_yok_rc2(self):
        p = self.kok / "hipotezler" / "ON-KAYIT-TASLAK.md"
        eski = p.read_text(encoding="utf-8")
        p.write_text("# MÜHÜRLÜ\nboş\n", encoding="utf-8")
        try:
            rc, _ = cli(self.kok, "kontrol")
            self.assertEqual(rc, 2)
        finally:
            p.write_text(eski, encoding="utf-8")

    def test_3_doldurulmus_temiz_ve_eksik_iz(self):
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 0, out)
        d = json.loads((self.kok / "sonuclar" / "muhur" / "muhur_degerleri.json").read_text(encoding="utf-8"))
        doldur_onkayit(self.kok, d)
        rc, out = cli(self.kok, "kontrol")
        self.assertEqual(rc, 0, out)
        p = self.kok / "hipotezler" / "ON-KAYIT-TASLAK.md"
        p.write_text(p.read_text(encoding="utf-8").replace(d["r_json"]["tiny"]["sha256"][:8], "XXXXXXXX"), encoding="utf-8")
        r = M.kontrol(self.kok)
        self.assertFalse(r["temiz"])
        self.assertEqual(r["eksik_izler"], [f"R_tiny_params sha256 öneki = {d['r_json']['tiny']['sha256'][:8]}"])
        rc, _ = cli(self.kok, "kontrol")
        self.assertEqual(rc, 1)


class C_Muhurle(unittest.TestCase):
    def setUp(self):
        self.kok, _ = sahte_kok()
        self.md = self.kok / "sonuclar" / "muhur"

    def tearDown(self):
        shutil.rmtree(self.kok, ignore_errors=True)

    def _hazir(self, aday="B"):
        rc, out = cli(self.kok, "hazirla", "--aday", aday, "--bitis",
                      (datetime.now() - timedelta(seconds=60)).isoformat(timespec="seconds"))
        self.assertEqual(rc, 0, out)
        d = json.loads((self.md / "muhur_degerleri.json").read_text(encoding="utf-8"))
        doldur_onkayit(self.kok, d)
        return d

    def test_isaretliyken_reddeder(self):
        rc, out = cli(self.kok, "hazirla", "--aday", "B")
        self.assertEqual(rc, 0, out)
        rc, out = cli(self.kok, "muhurle")
        self.assertEqual(rc, 1)
        self.assertFalse((self.md / "MUHUR.json").exists())
        self.assertFalse((self.md / "MUHUR.txt").exists())

    def test_degerler_yoksa_rc2(self):
        rc, _ = cli(self.kok, "muhurle")
        self.assertEqual(rc, 2)

    def test_muhurle_basarili_ve_ikinci_kez_rc2(self):
        d = self._hazir()
        rc, out = cli(self.kok, "muhurle")
        self.assertEqual(rc, 0, out)
        m = json.loads((self.md / "MUHUR.json").read_text(encoding="utf-8"))
        ok = self.kok / "hipotezler" / "ON-KAYIT-TASLAK.md"
        self.assertEqual(m["on_kayit_sha256"], sha(ok))
        self.assertEqual(sha(self.md / "ON-KAYIT-MUHURLU.md"), sha(ok))
        adlar = {x["ad"] for x in m["dosyalar"]}
        self.assertTrue({"on_kayit", "R_cifar100", "R_tiny", "R_in32", "butce_kalibrasyon", "hucre_uygunluk", "b2_uzay_c100",
                         "b2_uzay_tiny"} <= adlar)
        for x in m["dosyalar"]:
            self.assertEqual(x["sha256"], sha(self.kok / x["yol"]), x["yol"])
        txt = (self.md / "MUHUR.txt").read_text(encoding="utf-8").splitlines()
        satirlar = [s for s in txt if not s.startswith("#")]
        for s in satirlar:
            h, yol = s.split("  ", 1)
            self.assertEqual(h, sha(self.kok / yol), yol)
        self.assertEqual(m["ozet"]["N_dev"], d["n_dev"]["n_dev"])
        self.assertEqual(m["ozet"]["n"], 40)
        self.assertEqual(m["ozet"]["uzay_ozeti_c100"], M.BEKLENEN_UZAY_OZETI)
        b_json, b_txt = (self.md / "MUHUR.json").read_bytes(), (self.md / "MUHUR.txt").read_bytes()
        rc, out = cli(self.kok, "muhurle")
        self.assertEqual(rc, 2)
        self.assertIn("ÜZERİNE YAZILMAZ", out)
        self.assertEqual((self.md / "MUHUR.json").read_bytes(), b_json)
        self.assertEqual((self.md / "MUHUR.txt").read_bytes(), b_txt)
        rc, out = cli(self.kok, "hazirla", "--aday", "B")                  # mühürden sonra hazırlık yok
        self.assertEqual(rc, 2)

    def test_n_kurala_esit_olmali(self):
        self._hazir()
        rc, out = cli(self.kok, "muhurle", "--n", "41")                     # kural n = 40 iken keyfi --n reddi
        self.assertEqual(rc, 2)
        self.assertFalse((self.md / "MUHUR.json").exists())

    def test_k5_kuyruk_uret_muhur_oku_uyumu(self):
        """MUHUR.json şeması k5_kuyruk_uret.muhur_oku ile (gerçek kip, kuru_test=False) uyarısız okunur. k5 dosyası DEĞİŞTİRİLMEZ."""
        import k5_kuyruk_uret as K5
        self._hazir()
        rc, out = cli(self.kok, "muhurle")
        self.assertEqual(rc, 0, out)
        mp = self.md / "MUHUR.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        for a in ("durum", "aday", "kalibrasyon_sha256", "hucre_uygunluk_sha256", "n", "n_uc", "T_94", "T_95", "T_96",
                  "b2_aktarim_G", "r_json"):
            self.assertIn(a, m)
        self.assertEqual(m["durum"], "MUHURLENDI")
        kal = self.kok / "sonuclar" / "kalibrasyon" / GERCEK_KAL.name
        uyg = self.kok / "sonuclar" / "kalibrasyon" / GERCEK_UYG.name
        eski_ws = K5.WS
        K5.WS = self.kok                                                     # r_json göreli yolları sahte köke göre
        try:
            ctx = K5.muhur_oku(mp, "B", False, kalibrasyon=kal, uygunluk=uyg)
            with self.assertRaises(K5.Ret):                                   # aday uyuşmazlığı reddi
                K5.muhur_oku(mp, "A", False, kalibrasyon=kal, uygunluk=uyg)
        finally:
            K5.WS = eski_ws
        self.assertTrue(ctx["gercek"])
        self.assertEqual(ctx["uyarilar"], [])
        self.assertEqual((ctx["aday"], ctx["n"], ctx["n_uc"], ctx["T94"], ctx["T95"], ctx["T96"], ctx["b2_aktarim_G"]),
                         ("B", 40, 69, 52.42, 174.94, 638.57, []))
        self.assertNotIn("torch", sys.modules)

    def test_r_json_degisirse_rc2(self):
        self._hazir()
        p = self.kok / "sonuclar" / "r_hyp" / "R_tiny_params.json"
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        rc, out = cli(self.kok, "muhurle")
        self.assertEqual(rc, 2)
        self.assertIn("değişti", out)
        self.assertFalse((self.md / "MUHUR.json").exists())

    def test_hazirla_sonrasi_yeni_kosum_rc2(self):
        self._hazir()
        kosum(self.kok, "H11_B_g1", 399, "k4-tur4-tekrar", 0.7, 52.4, zaman=datetime.now() - timedelta(seconds=30))
        rc, out = cli(self.kok, "muhurle")
        self.assertEqual(rc, 2)
        self.assertIn("N_dev mühür anında farklı", out)
        self.assertFalse((self.md / "MUHUR.json").exists())

    def test_muhur_txt_varsa_json_da_yazilmaz(self):
        self._hazir()
        (self.md / "MUHUR.txt").write_text("eski\n", encoding="utf-8")
        rc, _ = cli(self.kok, "muhurle")
        self.assertEqual(rc, 2)
        self.assertFalse((self.md / "MUHUR.json").exists())
        self.assertEqual((self.md / "MUHUR.txt").read_text(encoding="utf-8"), "eski\n")


def donmus_yaz(kok, cal, T, n_b2, uzay_ozeti, kal_sha, veri="cifar100", ek=None, kip="gercek", konfig="aaaa", maske=False,
               deneme=(10, 10)):
    j = {"calisma": cal, "kip": kip, "veri": veri, "T": T, "konfig_ozet": konfig, "params": {},
         "ayarlar": {"n_b2": n_b2, "uzay_ozeti": uzay_ozeti, "kalibrasyon_sha256": kal_sha, "ek_baslangic": ek,
                     "ek_baslangic_bilgi": {"kaynak_konfig_ozet": "t94konfig"} if ek else None},
         "butce": {"deneme_hedef": deneme[0], "deneme_tamam": deneme[1], "degerlendirme_dogrulama": 50,
                   "n_b2_gerceklesen": 2 * deneme[1] + 50, "duvar_sn_arama_toplam": 2000.0, "duvar_sn_degerlendirme_ort": 90.0}}
    if maske:
        j["dogruluk_maskeli"] = True
    jyaz(Path(kok) / "sonuclar" / "b2" / cal / "dondurulmus.json", j)


class D_DondurT94Kilit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok, _ = sahte_kok()
        cls.md = cls.kok / "sonuclar" / "muhur"
        rc, out = cli(cls.kok, "hazirla", "--aday", "B")
        assert rc == 0, out
        cls.d = json.loads((cls.md / "muhur_degerleri.json").read_text(encoding="utf-8"))
        doldur_onkayit(cls.kok, cls.d)
        rc, out = cli(cls.kok, "kilit-kontrol", "--secenek", "b")
        cls.rc_once = rc
        rc, out = cli(cls.kok, "muhurle")
        assert rc == 0, out
        cls.m = json.loads((cls.md / "MUHUR.json").read_text(encoding="utf-8"))
        cls.kal = next(x["sha256"] for x in cls.m["dosyalar"] if x["ad"] == "butce_kalibrasyon")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def _c100(self, ek_x05=True, kip="gercek"):
        oz = self.m["ozet"]["uzay_ozeti_c100"]
        donmus_yaz(self.kok, "c100_T94", 52.42, 70, oz, self.kal, konfig="t94konfig", kip=kip)
        donmus_yaz(self.kok, "c100_T94x05", 26.21, 70, oz, self.kal, ek={"lr": 1} if ek_x05 else None)
        donmus_yaz(self.kok, "c100_T94x2", 104.84, 70, oz, self.kal, ek={"lr": 1})

    def test_0_kilit_muhurden_once_eksik(self):
        self.assertEqual(self.rc_once, 1)

    def test_1_b2_dondur_tutarsizliklar(self):
        self._c100(ek_x05=False)
        rc, out = cli(self.kok, "b2-dondur", "--kume", "c100")
        self.assertEqual(rc, 2)
        self.assertIn("ikinci başlangıç", out)
        self._c100(kip="sahte")
        rc, out = cli(self.kok, "b2-dondur", "--kume", "c100")
        self.assertEqual(rc, 2)
        self.assertIn("kip sahte", out)
        donmus_yaz(self.kok, "c100_T94", 52.42, 71, self.m["ozet"]["uzay_ozeti_c100"], self.kal, konfig="t94konfig")
        rc, out = cli(self.kok, "b2-dondur", "--kume", "c100")
        self.assertEqual(rc, 2)
        self.assertIn("mühür payı", out)
        self.assertFalse((self.md / "B2_DONMUS_c100.json").exists())

    def test_2_b2_dondur_ve_kilit_b(self):
        self._c100()
        rc, out = cli(self.kok, "b2-dondur", "--kume", "c100")
        self.assertEqual(rc, 0, out)
        rc, out = cli(self.kok, "b2-dondur", "--kume", "c100")
        self.assertEqual(rc, 2)                                             # üzerine yazmaz
        rc, out = cli(self.kok, "kilit-kontrol", "--secenek", "b")
        self.assertEqual(rc, 0, out)
        self.assertIn("TEST_KILIDI_ACIK", out)
        self.assertFalse((self.kok / "sonuclar" / "TEST_KILIDI_ACIK").exists())   # kilidi AÇMAZ
        rc, out = cli(self.kok, "kilit-kontrol", "--secenek", "a")
        self.assertEqual(rc, 1)                                             # T94_hedef + tiny yok

    def test_3_kilit_onkayit_degisti_ve_test_metrigi(self):
        if not (self.md / "B2_DONMUS_c100.json").exists():
            self.test_2_b2_dondur_ve_kilit_b()
        p = self.kok / "hipotezler" / "ON-KAYIT-TASLAK.md"
        eski = p.read_text(encoding="utf-8")
        try:
            p.write_text(eski + "\n10-99. sapma satırı\n", encoding="utf-8")
            rc, _ = cli(self.kok, "kilit-kontrol", "--secenek", "b")
            self.assertEqual(rc, 1)
            rc, out = cli(self.kok, "kilit-kontrol", "--secenek", "b", "--sapma-beyanli")
            self.assertEqual(rc, 0, out)
        finally:
            p.write_text(eski, encoding="utf-8")
        d = kosum(self.kok, "R_FINAL_x", 1000, "k5", 0.7, 52.4, metrics_ek={"test_acc": 0.7})
        try:
            rc, out = cli(self.kok, "kilit-kontrol", "--secenek", "b")
            self.assertEqual(rc, 1)
            self.assertIn("test_*", out)
        finally:
            shutil.rmtree(d)
        kd = self.kok / "runs" / "kuyruklar"
        kd.mkdir(parents=True, exist_ok=True)
        (kd / "b2-c100_T94.baslat.json").write_text("{}", encoding="utf-8")
        try:
            rc, out = cli(self.kok, "kilit-kontrol", "--secenek", "b")
            self.assertEqual(rc, 1)
            (kd / "b2-c100_T94.KUYRUK.done").write_text("{}", encoding="utf-8")
            rc, out = cli(self.kok, "kilit-kontrol", "--secenek", "b")
            self.assertEqual(rc, 0, out)
        finally:
            shutil.rmtree(kd)

    def test_4_t94_hedef(self):
        def k(seed, es, sg=1, hyp=False, zaman=None, veri="tinyimagenet32"):
            komut = ["py", "rakip_kos.py", "--betik", "airbench94", "--veri", veri, "--bolum", "val", "--norm", "kaynak",
                     "--dogruluk-gizle"] + (["--hyp-json", "{}"] if hyp else [])
            return kosum(self.kok, "B0_ab94", seed, "k5-t94-hedef", None, es, veri=veri, bolum="val", sure_gecerli=sg,
                         komut=komut, zaman=zaman)
        for s, es in zip(range(2000, 2005), (106.0, 107.5, 106.8, 105.9, 108.2)):
            k(s, es)
        rc, out = cli(self.kok, "t94-hedef", "--veri", "imagenet32_100", "--kuyruk", "^k5-t94-hedef$")
        self.assertEqual(rc, 2)                                              # IN32 koşumu yok
        # 2003: termal geçersiz tekrar daha sonra; geçerli olan (daha eski) kalmalı + hyp-json'lu koşum reddedilir
        k(2003, 150.0, sg=0, zaman=datetime(2026, 10, 30, 1, 0, 0))
        k(2001, 50.0, hyp=True, zaman=datetime(2026, 10, 30, 1, 1, 0))
        rc, out = cli(self.kok, "t94-hedef", "--veri", "tinyimagenet32", "--kuyruk", "^k5-t94-hedef$")
        self.assertEqual(rc, 0, out)
        j = json.loads((self.md / "T94_hedef_tinyimagenet32.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(j["T94_hedef_sn"], 106.8)
        self.assertEqual(len(j["reddedilen"]), 2)
        rc, _ = cli(self.kok, "t94-hedef", "--veri", "tinyimagenet32", "--kuyruk", "^k5-t94-hedef$")
        self.assertEqual(rc, 2)                                              # üzerine yazmaz

    def test_5_b2_dondur_tiny(self):
        donmus_yaz(self.kok, "tiny_T94", 106.8, 185, self.m["ozet"]["uzay_ozeti_tiny"], self.kal, veri="tinyimagenet32",
                   maske=False)
        rc, out = cli(self.kok, "b2-dondur", "--kume", "tiny")
        self.assertEqual(rc, 2)
        self.assertIn("maskeli değil", out)
        donmus_yaz(self.kok, "tiny_T94", 106.8, 185, self.m["ozet"]["uzay_ozeti_tiny"], self.kal, veri="tinyimagenet32",
                   maske=True)
        rc, out = cli(self.kok, "b2-dondur", "--kume", "tiny")
        self.assertEqual(rc, 0, out)


class E_B2RunbookZinciri(unittest.TestCase):
    """Runbook'taki `b2_tpe.py ara` zinciri — sahte kip (GPU yok), gerçek kalibrasyon tablosu, u = 40 uzayı, geçici sonuç kökü."""

    @classmethod
    def setUpClass(cls):
        TMP_KOK.mkdir(parents=True, exist_ok=True)
        cls.sk = Path(tempfile.mkdtemp(prefix="b2runbook_", dir=str(TMP_KOK)))
        cls.ortak = ["--kalibrasyon", str(GERCEK_KAL), "--sonuc-kok", str(cls.sk), "--head-lr-m-yildiz", "10",
                     "--head-lr-m-max-test", "40"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.sk, ignore_errors=True)

    def b2(self, *a):
        return sessiz(B2.main, list(a))

    def test_zincir(self):
        rc = self.b2("ara", "--kip", "sahte", "--calisma", "SAHTE_T94", "--n-b2", "70", "--T", "52.42", *self.ortak)
        self.assertEqual(rc, 0)
        dt = self.sk / "SAHTE_T94" / "dondurulmus.json"
        j = json.loads(dt.read_text(encoding="utf-8"))
        self.assertEqual(j["ayarlar"]["uzay_ozeti"], M.BEKLENEN_UZAY_OZETI)
        self.assertEqual(j["butce"]["n_b2_gerceklesen"], 70)
        ek = ["--ek-baslangic", str(dt)]
        rc = self.b2("ara", "--kip", "sahte", "--calisma", "SAHTE_T94x05", "--n-b2", "70", "--T", "26.21", *self.ortak, *ek)
        self.assertEqual(rc, 0)
        j2 = json.loads((self.sk / "SAHTE_T94x05" / "dondurulmus.json").read_text(encoding="utf-8"))
        a2 = j2["ayarlar"]
        self.assertEqual(a2["ek_baslangic_bilgi"]["kaynak_konfig_ozet"], j["konfig_ozet"])
        if not a2["ek_baslangic_bilgi"]["b0_ile_ozdes"]:
            import optuna
            st = optuna.load_study(study_name="SAHTE_T94x05",
                                   storage="sqlite:///" + str((self.sk / "SAHTE_T94x05.db").resolve()).replace("\\", "/"))
            t1 = [t for t in st.get_trials(deepcopy=False) if t.user_attrs.get("k") == 1]
            self.assertTrue(any(t.user_attrs.get("ek_baslangic") for t in t1))
        # sürdürme: aynı komut → rc 0, donmuş konfig aynı
        rc = self.b2("ara", "--kip", "sahte", "--calisma", "SAHTE_T94x05", "--n-b2", "70", "--T", "26.21", *self.ortak, *ek)
        self.assertEqual(rc, 0)
        j3 = json.loads((self.sk / "SAHTE_T94x05" / "dondurulmus.json").read_text(encoding="utf-8"))
        self.assertEqual(j3["konfig_ozet"], j2["konfig_ozet"])
        # ek-başlangıçsız / farklı m* ile sürdürme → rc 2 (ayar çelişkisi)
        rc = self.b2("ara", "--kip", "sahte", "--calisma", "SAHTE_T94x05", "--n-b2", "70", "--T", "26.21", *self.ortak)
        self.assertEqual(rc, 2)
        ortak2 = [x if x != "40" else "80" for x in self.ortak]
        rc = self.b2("ara", "--kip", "sahte", "--calisma", "SAHTE_T94x05", "--n-b2", "70", "--T", "26.21", *ortak2, *ek)
        self.assertEqual(rc, 2)

    def test_durum(self):
        rc = self.b2("durum", "--calisma", "YOK_BOYLE", "--sonuc-kok", str(self.sk))
        self.assertEqual(rc, 2)


class G_B2AktarimK5(unittest.TestCase):
    """b2_aktarim.py düzeltmesi (2026-10-25, şef): --bolum test komutunda --egitim-kumesi split (rakip_kos aksi rc=2), hedefte
    --konsol-maske; K5 n_deger = test (CIFAR-100 10 000) → epoch yeniden hesap; val kipi değişmez."""

    @classmethod
    def setUpClass(cls):
        import b2_aktarim as A
        import butce_doldurucu as BD
        cls.A, cls.BD = A, BD
        TMP_KOK.mkdir(parents=True, exist_ok=True)
        cls.sk = Path(tempfile.mkdtemp(prefix="b2akt_", dir=str(TMP_KOK)))
        rc = sessiz(B2.main, ["ara", "--kip", "sahte", "--calisma", "SAHTE_T94", "--n-b2", "70", "--T", "52.42", "--kalibrasyon",
                              str(GERCEK_KAL), "--sonuc-kok", str(cls.sk), "--head-lr-m-yildiz", "10", "--head-lr-m-max-test", "40"])
        assert rc == 0
        cls.donmus = cls.sk / "SAHTE_T94" / "dondurulmus.json"
        cls.tb = BD.KalibrasyonTablosu.yukle(GERCEK_KAL)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.sk, ignore_errors=True)

    def uret(self, veri, bolum, ad, T="52.42"):
        argv = ["--donmus", str(self.donmus), "--T", T, "--kalibrasyon", str(GERCEK_KAL), "--veri", veri, "--seedler", "1000",
                "1001", "--cikti", str(self.sk / ad / "a.jsonl"), "--kip", "sahte", "--bolum", bolum]
        if bolum == "test":
            argv.append("--k5-test")
        rc = sessiz(self.A.main, argv)
        self.assertEqual(rc, 0)
        return [json.loads(x) for x in (self.sk / ad / "a.jsonl").read_text(encoding="utf-8").splitlines()]

    def epoch(self, veri, n_deger, T=52.42):
        p, _ = B2.etkin_params(self.tb, veri, json.loads(self.donmus.read_text(encoding="utf-8"))["params"])
        ne = self.BD.VERI_BOYUT[veri][0]
        return self.BD.epoch_doldur(T, self.tb, p["genislik_carpani"], p["batch_size"], p["tta_level"], ne, n_deger, p["cutout"],
                                    veri=veri)["epoch"]

    def test_cifar100_test_egitim_kumesi_ve_n_deger(self):
        k = self.uret("cifar100", "test", "c_test")[0]["komut"]
        self.assertEqual(k[k.index("--egitim-kumesi") + 1], "split")
        self.assertEqual(k[-2:], ["--cikti", "{RUN_DIR}"])
        self.assertNotIn("--konsol-maske", k)
        h = json.loads(Path(k[k.index("--hyp-json") + 1]).read_text(encoding="utf-8"))
        self.assertAlmostEqual(h["opt"]["train_epochs"], self.epoch("cifar100", 10000), places=12)   # n_deger = test

    def test_kural_nan_kes_kapali(self):
        s = self.uret("cifar100", "test", "c_test2")[0]
        self.assertEqual(json.loads(s["kural"])["nan_kes"], False)

    def test_cifar100_val_degismedi(self):
        k = self.uret("cifar100", "val", "c_val")[0]["komut"]
        self.assertNotIn("--egitim-kumesi", k)
        self.assertNotIn("--konsol-maske", k)
        h = json.loads(Path(k[k.index("--hyp-json") + 1]).read_text(encoding="utf-8"))
        self.assertAlmostEqual(h["opt"]["train_epochs"], self.epoch("cifar100", 5000), places=12)

    def test_hedef_test_konsol_maske(self):
        k = self.uret("tinyimagenet32", "test", "t_test", T="106.78")[0]["komut"]
        self.assertEqual(k[k.index("--egitim-kumesi") + 1], "split")
        self.assertIn("--konsol-maske", k)
        self.assertEqual(k[-2:], ["--cikti", "{RUN_DIR}"])


class F_GercekVeriSaltOkunur(unittest.TestCase):
    def test_sigma_b0_hucreleri_tahlille_ayni(self):
        oz = WS / "sonuclar" / "tahlil-tur2-3" / "ozet.json"
        if not oz.exists():
            self.skipTest("tahlil-tur2-3/ozet.json yok")
        y = M.Yollar(WS)
        hs = []
        for ad, var, ss, kre in M.SIGMA_B0:
            h, _ = M.hucre_topla(y.runs, var, ss, kre)
            hs.append((ad, [h[s]["val_acc"] for s in ss]))
        r = M.sigma_kurali(hs)
        t = json.loads(oz.read_text(encoding="utf-8"))["sigma"]["kural_resmi"]
        self.assertAlmostEqual(r["s_star_pp"], t["s_star_pp"], places=9)
        self.assertAlmostEqual(r["sigma_d_hat_pp"], t["sigma_d_hat_pp"], places=9)
        self.assertEqual(r["n_hat"], t["n_hat"])
        nu = M.n_uc_denetimi(dict(hs)[M.SIGMA_B0[1][0]], dict(hs)[M.SIGMA_B0[2][0]])
        self.assertEqual(nu["formul_n"], 69)                                  # ON-KAYIT §5 tur 1 değeri

    def test_zz_gercek_onkayit_degismedi(self):
        self.assertEqual(hashlib.sha256(GERCEK_ONKAYIT.read_bytes()).hexdigest(), GERCEK_ONKAYIT_SHA0)
        for p in GERCEK_CIKTI:
            self.assertEqual(_durum(p), GERCEK_CIKTI_DURUM0[str(p)], f"test gerçek WS'ye yazdı: {p}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

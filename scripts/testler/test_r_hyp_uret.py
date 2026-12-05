# -*- coding: utf-8 -*-
"""r_hyp_uret.py — CPU testleri (GPU YOK, torch İÇE AKTARILMAZ).

Koşturma (Git Bash, env.sh yüklü):  CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_r_hyp_uret.py
Beklenen değerler kart metinlerinden (elle hesap; H11 §1a/§1b tabloları) — üretici bunları YENİDEN üretmelidir:
  A  K=10 → airbench94 aynen (Ψ katmanı; Φ_T T_94'te ≈ 9.9 epoch, doldurucu hatası ≤ %1)
  B  CIFAR-100 → H11 §1a (C/B/A × G); C@T_94 hyp_etkin = tur 1 H05_hl10 koşumunun hyp_etkin'i (train_epochs hariç, −%0.7)
  C  Tiny / IN32 → H11 §1b (T = 106.78 / 143.23), Ş1 koruma, Ş4 kırpma, IN32 geri çekilme (A ≡ B)
  D  Ş3 K_b eşiği, Ş6 min_adim muafiyeti, doldurucu reddi → DUR, ızgara kırpma, atama-değiştirme öngörüleri (H11 §1)
  E  B2 uzay kapsaması (b2_tpe.uzay_kur/uzay_kapsama; u = max(10, 2·10, 40) = 40) — CIFAR-100 ve Tiny (hedef genişletmeli/genişletmesiz)
  F  CLI (rc), hyp_birlestir ≡ port_ortak.hyp_birlestir (kaynak eşdeğerliği), sha256'lar ön-kayıttaki değerler
"""
import os
import platform
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
if platform.system() == "Windows":
    import ctypes
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL

import ast  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402

TESTLER = Path(__file__).resolve().parent
WS = TESTLER.parents[1]
sys.path.insert(0, str(WS / "scripts"))

import r_hyp_uret as R  # noqa: E402
import butce_doldurucu as BD  # noqa: E402

TB = R.tablo_yukle()
T94 = 52.42
G = (26.21, 52.42, 104.84)
H05_HL10_RUN = WS / "runs" / "20261019-131838_H05_hl10_s100"
SHA_KAL = "8671756ecceed6895b87e6494a7d11ddc6a945f058c23647c1012d095384b56d"
SHA_UYG = "0b82e28a7f1915b802b1bf2992a81151184caaa90ee652e7218ebfae46d52e0c"
SHA_VARYANT_ONEK = "ceb3ce53"

# H11 §1a (elle hesap): aday → (w, B, [E @½T, T, 2T], [adım @½T, T, 2T])
H11_1A = {"C": (1.0, 1024, (4.8260, 9.8340, 19.8501), (208, 423, 854)),
          "B": (1.0, 512, (5.2082, 10.6128, 21.4221), (454, 924, 1864)),
          "A": (2.0, 512, (1.9343, 4.0605, 8.3129), (169, 354, 724))}
# H11 §1b: (veri, T) → aday → (m, lr, w_etkin, B_etkin, E, adım|None)
H11_1B = {("tinyimagenet32", 106.78): {"C": (20.0, 11.5, 1.0, 1024, 9.908, None),
                                      "B": (16.23, 28.34, 1.0, 512, 10.755, 1883),
                                      "A": (16.23, 28.34, 2.0, 512, 4.121, None)},
          ("imagenet32_100", 143.23): {"C": (10.0, 11.5, 1.0, 1024, 9.907, None),
                                      "B": (10.0, 23.0, 0.75, 512, 14.395, 3412),
                                      "A": (10.0, 23.0, 0.75, 512, 14.395, 3412)}}


def r(veri, aday, T=None, **kw):
    return R.r_hyp(veri, aday, T, tablo=TB, **kw)


def ortak_airbench94_hyp():
    return R.varyant_hyp(WS / "varyantlar" / "ortak" / "airbench94.py")


class A_SinirKosulu(unittest.TestCase):
    """K=10 → Ψ katmanı airbench94'ü AYNEN verir (H11 §1 sınır koşulu)."""

    def test_psi_k10_her_aday(self):
        for a in R.ADAYLAR:
            p = R.psi(10, a)
            self.assertAlmostEqual(p["m"], 1.0, places=12)
            self.assertAlmostEqual(p["lr"], 11.5, places=12)
            self.assertEqual(p["batch_size"], 1024)
            self.assertEqual(p["genislik_izgara"], 1.0)
            self.assertFalse(p["koruma_bagladi"])
            self.assertEqual((p["label_smoothing"], p["tta_level"], p["cutout"], p["norm"]), (0.2, 2, 0, "kaynak"))

    def test_k10_hyp_etkin_airbench94_aynen(self):
        ab = ortak_airbench94_hyp()
        for a in R.ADAYLAR:
            x = r("cifar10", a)          # T yok → train_epochs yazılmaz
            he = json.loads(json.dumps(x["hyp_etkin"]))
            self.assertAlmostEqual(he["opt"].pop("head_lr_mult"), 1.0, places=12)
            self.assertEqual(he, ab, a)
            self.assertEqual(x["uygunluk"]["etkin"], {"genislik_carpani": 1.0, "batch_size": 1024})
            self.assertIsNone(x["uygunluk"]["geri_cekilme"])

    def test_k10_phi_t94_yazar_epochu(self):
        for a in R.ADAYLAR:
            x = r("cifar10", a, T94)
            self.assertLess(abs(x["phi"]["epoch"] - 9.9) / 9.9, 0.01, a)   # doldurucu hatası ≤ %1 (−%0.7)
            self.assertAlmostEqual(x["phi"]["epoch"], 9.8340, places=3)

    def test_varyant_tabani_ortak_port_arti_head_lr(self):
        v = R.varyant_hyp()
        self.assertEqual(v["opt"].pop("head_lr_mult"), 1.0)
        self.assertEqual(v, ortak_airbench94_hyp())
        self.assertNotIn("cutout", R.varyant_hyp()["aug"])     # H05 varyantında cutout yok = 0


class B_Cifar100(unittest.TestCase):
    """H11 §1a tablosu: C/B/A × G."""

    def test_h11_1a_tablosu(self):
        for a, (w, B, Es, adimlar) in H11_1A.items():
            for T, E, n in zip(G, Es, adimlar):
                x = r("cifar100", a, T)
                self.assertEqual(x["uygunluk"]["etkin"], {"genislik_carpani": w, "batch_size": B}, (a, T))
                self.assertIsNone(x["uygunluk"]["geri_cekilme"])
                self.assertAlmostEqual(x["phi"]["epoch"], E, delta=2e-4, msg=(a, T))
                self.assertEqual(x["phi"]["adim_toplam"], n, (a, T))
                self.assertLessEqual(abs(x["phi"]["beklenen_sure_sn"] - T), x["phi"]["t_adim_sn"] + 1e-9)

    def test_psi_cifar100(self):
        for a in R.ADAYLAR:
            p = R.psi(100, a)
            self.assertAlmostEqual(p["m"], 10.0, places=9)
            self.assertFalse(p["koruma_bagladi"])
            self.assertAlmostEqual(p["lr"], 23.0 if a != "C" else 11.5, places=9)
            self.assertEqual(p["batch_size"], 512 if a != "C" else 1024)
            self.assertAlmostEqual(p["genislik_izgara"], 2.0 if a == "A" else 1.0)

    def test_hyp_bicimi_h11_1a(self):
        E = r("cifar100", "C", T94)["phi"]["epoch"]
        c = r("cifar100", "C", T94)["hyp"]
        self.assertEqual(set(c), {"opt"})
        self.assertEqual(set(c["opt"]), {"head_lr_mult", "train_epochs"})
        b = r("cifar100", "B", T94)["hyp"]
        self.assertEqual(set(b), {"opt"})
        self.assertEqual(set(b["opt"]), {"head_lr_mult", "lr", "batch_size", "train_epochs"})
        self.assertEqual(b["opt"]["batch_size"], 512)
        self.assertAlmostEqual(b["opt"]["lr"], 23.0, places=9)
        aa = r("cifar100", "A", T94)["hyp"]
        self.assertEqual(aa["net"], {"widths": {"block1": 128, "block2": 512, "block3": 512}})
        self.assertAlmostEqual(c["opt"]["train_epochs"], E)

    def test_c_at_t94_tur1_h05_hl10_ile_ayni(self):
        if not (H05_HL10_RUN / "meta.json").exists():
            self.skipTest("tur 1 H05_hl10 koşumu yok")
        meta = json.loads((H05_HL10_RUN / "meta.json").read_text(encoding="utf-8"))
        x = r("cifar100", "C", T94)
        he, mh = json.loads(json.dumps(x["hyp_etkin"])), json.loads(json.dumps(meta["hyp_etkin"]))
        e_r, e_m = he["opt"].pop("train_epochs"), mh["opt"].pop("train_epochs")
        self.assertEqual(he, mh)                                  # train_epochs dışında BİREBİR
        self.assertEqual(e_m, 9.9)
        self.assertLess(abs(e_r - e_m) / e_m, 0.01)               # −%0.7 (H11 §1a notu)
        self.assertEqual((x["phi"]["adim_toplam"], math.ceil(43 * 9.9)), (423, 426))
        self.assertEqual(meta["norm"], x["norm"])
        self.assertEqual(Path(meta["port"]).name, Path(x["varyant"]).name)
        self.assertEqual(meta["port_sha256"], x["kaynak_sha256"]["varyant"])
        cfg = json.loads((H05_HL10_RUN / "config.json").read_text(encoding="utf-8"))
        self.assertIn(R.VARYANT, cfg["komut"])

    def test_ls_tta_cutout_hepsi(self):
        for a in R.ADAYLAR:
            for veri in ("cifar100", "tinyimagenet32", "imagenet32_100"):
                p = r(veri, a, None)["params"]
                self.assertEqual((p["label_smoothing"], p["tta_level"], p["cutout"], p["norm"]), (0.2, 2, 0, "kaynak"))


class C_Hedefler(unittest.TestCase):
    """H11 §1b tablosu (T_94^hedef örnekleri: Tiny 106.78 s, IN32 143.23 s)."""

    def test_h11_1b_tablosu(self):
        for (veri, T), satir in H11_1B.items():
            for a, (m, lr, w, B, E, n) in satir.items():
                x = r(veri, a, T)
                self.assertAlmostEqual(x["psi"]["m"], m, delta=0.005, msg=(veri, a))
                self.assertAlmostEqual(x["psi"]["lr"], lr, delta=0.005, msg=(veri, a))
                self.assertEqual(x["uygunluk"]["etkin"], {"genislik_carpani": w, "batch_size": B}, (veri, a))
                self.assertAlmostEqual(x["phi"]["epoch"], E, delta=1e-3, msg=(veri, a))
                if n is not None:
                    self.assertEqual(x["phi"]["adim_toplam"], n, (veri, a))

    def test_t94_hedef_ornekleri_b0_modelinden(self):
        # H11 §1b: Tiny 862 adım × 0.121711 + 1.86177; IN32 1169 × 0.121711 + 0.95297 (B0 9.9 ep, w1×b1024)
        self.assertAlmostEqual(math.ceil(87 * 9.9) * TB.t_adim(1.0, 1024) + TB.t_sabit(1.0, 2, 10000), 106.78, delta=0.01)
        self.assertAlmostEqual(math.ceil(118 * 9.9) * TB.t_adim(1.0, 1024) + TB.t_sabit(1.0, 2, 5000), 143.23, delta=0.01)

    def test_s1_etkin_koruma(self):
        x = r("tinyimagenet32", "B", 106.78)["psi"]
        self.assertTrue(x["koruma_bagladi"])
        self.assertAlmostEqual(x["m_literal"], 20.0, places=9)
        self.assertAlmostEqual(x["m_etkin_carpan"], 40.0, places=9)
        self.assertAlmostEqual(x["head_lr_mutlak"], 460.0, places=6)          # kararlı ölçülen mutlak head lr (m40 @ lr 11.5)
        self.assertAlmostEqual(x["m_etkin_literal"] * 11.5, 566.7, delta=0.1)  # literal okuma 567 (sınanmamış bölge)
        c = r("tinyimagenet32", "C", 106.78)["psi"]
        self.assertFalse(c["koruma_bagladi"])
        self.assertAlmostEqual(c["m"], 20.0, places=9)
        for a in R.ADAYLAR:     # IN32 ve CIFAR-100'de iki okuma aynı
            for veri in ("imagenet32_100", "cifar100"):
                self.assertFalse(r(veri, a)["psi"]["koruma_bagladi"])

    def test_s4_tiny_genislik_kirpma(self):
        x = r("tinyimagenet32", "A", 106.78)
        self.assertAlmostEqual(x["psi"]["genislik_ham"], 2.46, delta=5e-3)          # H11 §1b: 20^0.301 = 2.46
        self.assertEqual(x["psi"]["genislik_izgara"], 2.0)
        self.assertTrue(x["psi"]["genislik_kirpildi"])
        self.assertEqual(x["hyp"]["net"]["widths"], {"block1": 128, "block2": 512, "block3": 512})

    def test_in32_geri_cekilme_a_esit_b(self):
        b, a = r("imagenet32_100", "B", 143.23), r("imagenet32_100", "A", 143.23)
        self.assertIn("geri çekilme (1)", b["uygunluk"]["geri_cekilme"])
        self.assertIn("geri çekilme (1)", a["uygunluk"]["geri_cekilme"])
        self.assertEqual(a["hyp_etkin"], b["hyp_etkin"])
        self.assertEqual(a["params"], b["params"])
        self.assertEqual(b["hyp"]["net"]["widths"], {"block1": 48, "block2": 192, "block3": 192})
        self.assertIsNone(r("imagenet32_100", "C", 143.23)["uygunluk"]["geri_cekilme"])

    def test_n_c_terimi_yok(self):
        for a in R.ADAYLAR:
            x1, x2 = r("cifar100", a, T94), r("cifar100", a, T94, n_c=5000.0)
            self.assertEqual(x1["hyp"], x2["hyp"])
            self.assertTrue(any("n_c" in u for u in x2["uyarilar"]))


class D_Kurallar(unittest.TestCase):
    def test_s3_kb_esigi(self):
        self.assertAlmostEqual(R.K_B, 31.6228, places=3)
        self.assertEqual(R.psi(31, "B")["batch_size"], 1024)
        self.assertEqual(R.psi(32, "B")["batch_size"], 512)
        self.assertEqual(R.psi(1000, "C")["batch_size"], 1024)

    def test_s1_c_kolunda_m40_tavani(self):
        p = R.psi(1000, "C")
        self.assertTrue(p["koruma_bagladi"])
        self.assertAlmostEqual(p["m"], 40.0, places=9)

    def test_s6_min_adim_muafiyeti(self):
        a = r("cifar100", "A", G[0])
        self.assertTrue(a["min_adim"]["muaf"])
        self.assertIsNone(a["min_adim"]["kural"])
        self.assertFalse(a["min_adim"]["whiten_bias_tamam"])     # E 1.93 < whiten_bias_epochs 3
        for aday, T, k in (("B", G[0], 261), ("C", G[0], 129), ("A", T94, 261)):
            x = r("cifar100", aday, T)
            self.assertFalse(x["min_adim"]["muaf"], (aday, T))
            self.assertEqual(x["min_adim"]["kural"], k)

    def test_doldurucu_reddi_dur(self):
        with self.assertRaises(R.RHatasi):
            r("cifar100", "A", 2.0)                                # T ≤ t_sabit(w2) = 2.366
        with self.assertRaises(R.RHatasi):
            R.psi(100, "D")

    def test_izgara_kirp(self):
        self.assertEqual(R.izgara_kirp(2.46), 2.0)
        self.assertEqual(R.izgara_kirp(0.5), 0.75)
        self.assertEqual(R.izgara_kirp(1.0), 1.0)
        self.assertEqual(R.izgara_kirp(1.2), 1.0)
        self.assertEqual(R.izgara_kirp(1.3), 1.5)
        self.assertEqual(R.izgara_kirp(10 ** R.A_W), 2.0)

    def test_atama_degistirme_h11(self):
        # H11 §1: lr IN32 17.28, m IN32 3.86, B IN32 512, w IN32 1.50 → 1.5; Tiny lr 23, m 10, w 2
        x = r("imagenet32_100", "A")["atama_degistirme"]
        self.assertAlmostEqual(x["lr"], 17.28, delta=0.01)
        self.assertAlmostEqual(x["m_literal"], 3.86, delta=0.01)
        self.assertEqual(x["batch_size"], 512)
        self.assertAlmostEqual(x["genislik_ham"], 1.50, delta=0.01)
        self.assertEqual(x["genislik_izgara"], 1.5)
        t = r("tinyimagenet32", "A")["atama_degistirme"]
        self.assertAlmostEqual(t["lr"], 23.0, places=6)
        self.assertAlmostEqual(t["m"], 10.0, places=6)
        self.assertEqual(t["genislik_izgara"], 2.0)


class E_B2Kapsama(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import b2_tpe as B2
        cls.B2 = B2

    def test_u_40(self):
        self.assertEqual(self.B2.head_lr_ust(10, 40), 40.0)

    def test_params_uzay_anahtarlari(self):
        adlar = {x[0] for x in self.B2.UZAY}
        for a in R.ADAYLAR:
            self.assertEqual(set(r("tinyimagenet32", a)["params"]), adlar)

    def test_cifar100_kapsama(self):
        uz = self.B2.uzay_kur(10, 40)
        for a in R.ADAYLAR:
            self.assertEqual(self.B2.uzay_kapsama(uz, r("cifar100", a)["params"]), [], a)

    def test_tiny_kapsama_genisletmeli_ve_genisletmesiz(self):
        for a in ("B", "A", "C"):
            p = r("tinyimagenet32", a)["params"]
            self.assertEqual(self.B2.uzay_kapsama(self.B2.uzay_kur(10, 40), p), [], a)
            uz = self.B2.uzay_kur(10, 40, hedef_genislet=p)
            self.assertEqual(self.B2.uzay_kapsama(uz, p), [], a)
            hl = [x for x in uz if x[0] == "head_lr_mult"][0]
            self.assertEqual(hl[3], 40.0)                         # max(40, 2·16.23 | 2·20) = 40


class F_CLI_Kaynak(unittest.TestCase):
    def test_hyp_birlestir_port_ortak_ile_ayni_kaynak(self):
        src = (WS / "varyantlar" / "ortak" / "port_ortak.py").read_text(encoding="utf-8")
        fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "hyp_birlestir"][0]
        ns = {"copy": __import__("copy")}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "port_ortak", "exec"), ns)
        taban = R.varyant_hyp()
        for a in R.ADAYLAR:
            h = r("cifar100", a, T94)["hyp"]
            self.assertEqual(ns["hyp_birlestir"](taban, h), R.hyp_birlestir(taban, h))
        with self.assertRaises(KeyError):
            ns["hyp_birlestir"](taban, {"aug": {"cutout": 0}})      # H05 varyantında cutout anahtarı yok → yazılmamalı

    def test_sha256_on_kayit(self):
        s = r("cifar100", "B")["kaynak_sha256"]
        self.assertEqual(s["kalibrasyon"], SHA_KAL)
        self.assertEqual(s["hucre_uygunluk"], SHA_UYG)
        self.assertTrue(s["varyant"].startswith(SHA_VARYANT_ONEK))

    def test_gomulu_uygunluk_dosyayla_ayni(self):
        u = json.loads((WS / "sonuclar" / "kalibrasyon" / "hucre_uygunluk.json").read_text(encoding="utf-8"))
        f = lambda x: [(h["veri"], h["genislik_carpani"], h["batch_size"], h["uygun"]) for h in x["hucreler"]]  # noqa: E731
        self.assertEqual(f(TB.veri["uygunluk"]), f(u))

    def _kos(self, *arg):
        return subprocess.run([sys.executable, str(WS / "scripts" / "r_hyp_uret.py"), *arg], capture_output=True, text=True,
                              encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1"))

    def test_cli_uret_ve_dur(self):
        p = self._kos("uret", "--veri", "cifar100", "--aday", "B", "--T", "52.42", "--yalniz-hyp")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), r("cifar100", "B", T94)["hyp"])
        p = self._kos("uret", "--veri", "cifar100", "--aday", "A", "--T", "2")
        self.assertEqual(p.returncode, 2)
        self.assertIn("DUR", p.stderr)

    def test_cli_hepsi(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("TEMP")) as d:
            p = self._kos("hepsi", "--aday", "B", "--cikti-dir", d)
            self.assertEqual(p.returncode, 0, p.stderr)
            for k in ("cifar100", "tiny", "in32"):
                j = json.loads((Path(d) / f"R_{k}_params.json").read_text(encoding="utf-8"))
                self.assertIsNone(j["phi"]["T"])
                self.assertNotIn("train_epochs", j["hyp"]["opt"])
                self.assertIn("params", j)


class Z_TorchYok(unittest.TestCase):
    def test_torch_import_edilmedi(self):
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)

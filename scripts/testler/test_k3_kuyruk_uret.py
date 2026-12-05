# -*- coding: utf-8 -*-
"""k3_kuyruk_uret.py — CPU testleri (GPU YOK, torch İÇE AKTARILMAZ).

Koşturma (BelowNormal, 2 iş parçacığı; PowerShell):
  & $WS\scripts\bn_kos.ps1 -Log $WS\scripts\testler\loglar\test_k3_kuyruk_uret_<tarih>.log -Exe $env:PY `
     -ArgStr "$WS\scripts\testler\test_k3_kuyruk_uret.py"
Satırlar SK/kuyruk.py'nin KENDİ okuyucusuyla (oku_kuyruk) okunur; komut argümanları rakip_kos.py'nin KENDİ ayrıştırıcısıyla
(arguman) ayrıştırılır. Geçici dosyalar E:\\yzmakaleuretimskill\\.tmp altında; WS/kuyruk'a YAZILMAZ (yalnız okunur/karşılaştırılır).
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

import ast  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

TESTLER = Path(__file__).resolve().parent
WS = TESTLER.parents[1]
sys.path.insert(0, str(WS / "scripts"))
SK = Path(r"E:\yzmakaleuretimskill\.claude\skills\konudan-makale\scripts")

import k3_kuyruk_uret as U  # noqa: E402
import butce_doldurucu as BD  # noqa: E402
import rakip_kos as RK  # noqa: E402  (modül düzeyi yalnız stdlib; torch main() içinde)

_spec = importlib.util.spec_from_file_location("sk_kuyruk", SK / "kuyruk.py")
KQ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(KQ)

TMP_KOK = Path(r"E:\yzmakaleuretimskill\.tmp")
BEKLENEN = {  # ad → {aşama: satır}
    "k3-derle": {1: 5},
    "k3-rep94": {2: 2, 3: 25},
    "k3-rep94muon": {2: 2, 3: 10},
    "k3-b0": {1: 1, 2: 10, 3: 25},
    "k3-kal": {1: 1, 2: 23, 3: 23, 4: 2},
    "k3-kal-hedef": {1: 1, 2: 11, 3: 12},
    "k3-kal2": {1: 1, 2: 23, 3: 23},
    "k3-kal2-hedef": {1: 1, 2: 18, 3: 12, 4: 11},
}
KOLLAR = {"B0_ab94", "B0_ab94muon", "B0_ab95", "B0_ab96", "B0_ab96faster"}
KAL_DESEN = r"^KAL_(?!.*_c12)"   # K3-RUNBOOK uydur deseni (cutout-açık satır ortak adım kaydına girmez)


def gecici():
    TMP_KOK.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="test_k3kuyruk_", dir=TMP_KOK))


def argv_of(j):
    """komut = [python, .../scripts/rakip_kos.py, <argümanlar...>] → argümanlar (yol denetimiyle)."""
    k = j["komut"]
    assert Path(k[0]).name == "python.exe" and Path(k[1]).resolve() == Path(RK.__file__).resolve(), k[:2]
    return k[2:]


def al(a, bayrak):
    return a[a.index(bayrak) + 1] if bayrak in a else None


class Ortak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok = gecici()
        cls.dir = {}
        cls.Q = {}
        for d in ("hayir", "evet"):
            cd = cls.kok / d / "kuyruk"
            U.uret(d, cd)
            cls.dir[d] = cd
            cls.Q[d] = {ad: KQ.oku_kuyruk(cd / f"{ad}.jsonl") for ad in U.KUYRUKLAR}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)


class A_SatirSayilari(Ortak):
    def test_satir_ve_asama_sayilari(self):
        for d in ("hayir", "evet"):
            for ad, bek in BEKLENEN.items():
                say = Counter(int(j["asama"]) for j in self.Q[d][ad])
                self.assertEqual(dict(say), bek, f"{d}/{ad}")

    def test_kuyruk_py_kosum_komutu_kurulur(self):
        # kuyruk.py'nin kos yolundaki komut kurucusu her satırı kabul eder (kural str, aşama int, '--' sonrası komut)
        for ad, ss in self.Q["hayir"].items():
            for j in ss:
                cmd = KQ.kosum_komutu(WS, ad, j)
                self.assertIn("--gpu-zorunlu", cmd)
                self.assertEqual(cmd[cmd.index("--asama") + 1], str(j["asama"]))
                self.assertEqual(cmd[cmd.index("--") + 1:], j["komut"])
                json.loads(j["kural"])

    def test_ekle_ile_ayni_sema(self):
        anahtar = ["varyant", "seed", "etiket", "hipotez", "ebeveyn", "gpu_zorunlu", "asama", "zaman_siniri_dk", "kural", "komut"]
        for ad, ss in self.Q["hayir"].items():
            for j in ss:
                self.assertEqual(list(j)[:10], anahtar)
                self.assertIsInstance(j["seed"], str)
                self.assertTrue(j["gpu_zorunlu"])
                self.assertGreater(j["zaman_siniri_dk"], 0)


class B_SeedVaryant(Ortak):
    def test_rep94(self):
        ss = self.Q["hayir"]["k3-rep94"]
        self.assertEqual({j["varyant"] for j in ss}, {"rep94_c10"})
        self.assertEqual([j["seed"] for j in ss if j["asama"] == 2], ["900", "901"])
        self.assertEqual([j["seed"] for j in ss if j["asama"] == 3], [str(s) for s in range(25)])

    def test_rep94muon(self):
        ss = self.Q["hayir"]["k3-rep94muon"]
        self.assertEqual({j["varyant"] for j in ss}, {"rep94muon_c10"})
        self.assertEqual([j["seed"] for j in ss if j["asama"] == 3], [str(s) for s in range(10)])
        self.assertTrue(all(al(argv_of(j), "--betik") == "airbench94_muon" for j in ss))

    def test_b0_kume_ve_serpistirme(self):
        ss = self.Q["hayir"]["k3-b0"]
        a1 = [j for j in ss if j["asama"] == 1]
        self.assertEqual([(j["varyant"], j["seed"], al(argv_of(j), "--betik")) for j in a1], [("B0_ab94_duman", "900", "airbench94")])
        for asama, seedler in ((2, ["900", "901"]), (3, [str(s) for s in range(5)])):
            grup = [j for j in ss if j["asama"] == asama]
            self.assertEqual({(j["varyant"], j["seed"]) for j in grup}, {(v, s) for v in KOLLAR for s in seedler})
            ilkler = []
            for i, s in enumerate(seedler):                       # seed-ana: ardışık 5 satır = aynı seed, beş kol
                blok = grup[5 * i:5 * i + 5]
                self.assertEqual({j["seed"] for j in blok}, {s})
                self.assertEqual({j["varyant"] for j in blok}, KOLLAR)
                ilkler.append(blok[0]["varyant"])
            self.assertEqual(len(set(ilkler)), len(seedler))      # döndürme: her seed farklı kolla başlar

    def test_b0_betik_eslesmesi_ve_min_adim(self):
        es = {"B0_ab94": ("airbench94", 129), "B0_ab94_duman": ("airbench94", 129), "B0_ab94muon": ("airbench94_muon", 66),
              "B0_ab95": ("airbench95", 129), "B0_ab96": ("airbench96", 129), "B0_ab96faster": ("airbench96_faster", 129)}
        for j in self.Q["hayir"]["k3-b0"]:
            b, m = es[j["varyant"]]
            a = argv_of(j)
            self.assertEqual(al(a, "--betik"), b)
            self.assertEqual(json.loads(j["kural"]), {"nan_kes": True, "min_adim": m, "alt_sinir": {"val_acc": 0.05}, "sabit_sn": 600})
            self.assertEqual(al(a, "--norm"), "kaynak")
            self.assertEqual(al(a, "--veri"), "cifar100")

    def test_kal_varyant_ve_seed(self):
        kal = self.Q["hayir"]["k3-kal"]
        self.assertTrue(all(j["varyant"].startswith("KAL_") and j["seed"] == "0" for j in kal))
        ızgara = Counter(j["varyant"] for j in kal)
        self.assertEqual(len(ızgara), 25)                             # 23 ızgara + c12 + bellek
        self.assertEqual(ızgara["KAL_w1_b1024_t2_e9.9_c12"], 1)
        self.assertEqual(ızgara["KAL_w2_b2048_t2_e3"], 2)
        self.assertTrue(all(n == 2 for v, n in ızgara.items() if not v.endswith("_c12")))
        bellek = [j for j in kal if j.get("oom_beklenen")]
        self.assertEqual({(j["varyant"], j["asama"]) for j in bellek}, {("KAL_w2_b2048_t2_e3", 4)})
        self.assertEqual(max(j["asama"] for j in kal), 4)              # bellek SON aşamada → kuyruk kapısı koşmaz
        i = [j["varyant"] for j in kal].index("KAL_w1_b1024_t2_e9.9_c12")
        self.assertEqual(kal[i - 1]["varyant"], "KAL_w1_b1024_t2_e9.9")   # c0 ↔ c12 ardışık
        hed = self.Q["hayir"]["k3-kal-hedef"]
        self.assertTrue(all(j["varyant"].startswith("KAL_tiny_") and al(argv_of(j), "--veri") == "tinyimagenet32" for j in hed))
        self.assertEqual(len({j["varyant"] for j in hed}), 12)


class C_TestKilidiVeArguman(Ortak):
    def test_test_kilidi(self):
        for d in ("hayir", "evet"):
            for ad, ss in self.Q[d].items():
                for j in ss:
                    a = argv_of(j)
                    if al(a, "--bolum") == "test":
                        self.assertEqual(al(a, "--veri"), "cifar10", f"{ad}/{j['varyant']}")
                        self.assertIn(ad, ("k3-rep94", "k3-rep94muon"))
                    if al(a, "--veri") in ("cifar100", "tinyimagenet32", "imagenet32_100"):
                        self.assertEqual(al(a, "--bolum"), "val", f"{ad}/{j['varyant']}: CIFAR-100/hedef test YASAK")
                    self.assertNotIn("--egitim-kumesi", a)
        with self.assertRaises(ValueError):
            U.rk_komut("py", "airbench94", "cifar100", "test", 0, False)

    def test_rakip_kos_ayristirir(self):
        for d in ("hayir", "evet"):
            for ad, ss in self.Q[d].items():
                for j in ss:
                    a = RK.arguman(argv_of(j))
                    self.assertEqual(a.cihaz, "cuda")
                    self.assertEqual(a.cikti, "{RUN_DIR}")
                    self.assertTrue(a.isinma)
                    self.assertEqual(str(a.seed), j["seed"])
                    if a.hyp_json:
                        self.assertIsInstance(RK.hyp_oku(a.hyp_json), dict)
                    if a.varyant:
                        self.assertEqual(RK.varyant_yolu(a.varyant), (WS / U.KAL_VARYANT).resolve())

    def test_kal_hyp_anahtarlari_varyantta_var(self):
        kaynak = (WS / U.KAL_VARYANT).read_text(encoding="utf-8")
        agac = ast.parse(kaynak)
        dugum = next(n.value for n in agac.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "hyp")
        hyp = eval(compile(ast.Expression(dugum), "hyp", "eval"), {"__builtins__": {}})

        def alt_kume(o, t, yol="hyp"):
            for k, v in o.items():
                self.assertIn(k, t, f"{yol}.{k} varyant hyp'inde yok (rakip_kos KeyError verirdi)")
                if isinstance(v, dict):
                    alt_kume(v, t[k], f"{yol}.{k}")
        for ad in ("k3-kal", "k3-kal-hedef"):
            for j in self.Q["hayir"][ad]:
                alt_kume(json.loads(al(argv_of(j), "--hyp-json")), hyp)

    def test_isinma_epoch_ve_derle(self):
        for d in ("hayir", "evet"):
            for ad, ss in self.Q[d].items():
                for j in ss:
                    a = argv_of(j)
                    b = al(a, "--betik")
                    derlenir = ("--derle" in a)
                    if ad == "k3-derle":
                        self.assertEqual(derlenir, j["varyant"].endswith("_evet"))
                    else:
                        self.assertEqual(derlenir, d == "evet" and b in U.DERLENEBILIR, f"{d}/{ad}/{j['varyant']}")
                    if derlenir and b == "airbench94_muon":
                        self.assertNotIn("--isinma-epoch", a, "derlemeli muon'da --isinma-epoch VERİLMEZ (K3-PLAN §1)")
                    else:
                        self.assertEqual(al(a, "--isinma-epoch"), "1")

    def test_derle_yalniz_derlenebilir_satirlari_degistirir(self):
        for ad in U.KUYRUKLAR:
            h, e = self.Q["hayir"][ad], self.Q["evet"][ad]
            self.assertEqual(len(h), len(e))
            for x, y in zip(h, e):
                b = al(argv_of(x), "--betik")
                if ad == "k3-derle" or b not in U.DERLENEBILIR:
                    self.assertEqual(x, y, f"{ad}/{x['varyant']}: derle kararı bu satırı değiştirmemeli")
                else:
                    self.assertNotEqual(x["komut"], y["komut"])
                    self.assertEqual((x["varyant"], x["seed"], x["asama"]), (y["varyant"], y["seed"], y["asama"]))


class D_Beklenti(Ortak):
    def test_derleden_bagimsiz(self):
        for ad in U.BEKLENTILI:
            a = (self.dir["hayir"] / f"{ad}.beklenti.json").read_bytes()
            b = (self.dir["evet"] / f"{ad}.beklenti.json").read_bytes()
            self.assertEqual(a, b, ad)
        self.assertFalse((self.dir["hayir"] / "k3-derle.beklenti.json").exists())

    def test_her_kuralda_kaynak(self):
        for ad in U.BEKLENTILI:
            B = json.loads((self.dir["hayir"] / f"{ad}.beklenti.json").read_text(encoding="utf-8"))
            for k, asm in B["asama"].items():
                for r in asm["kurallar"]:
                    self.assertTrue(str(r.get("kaynak", "")).strip(), f"{ad} aşama {k} {r}")

    def test_esikler(self):
        B = {ad: json.loads((self.dir["hayir"] / f"{ad}.beklenti.json").read_text(encoding="utf-8")) for ad in U.BEKLENTILI}
        r = [x for x in B["k3-rep94"]["asama"]["2"]["kurallar"] if x["tur"] == "aralik"][0]
        self.assertEqual((r["varyant"], r["alt"], r["ust"]), ("rep94_c10", 0.9349, 0.9453))
        self.assertEqual(B["k3-rep94"]["metrik"], "test_acc")
        self.assertIn({"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": 600},
                      [{k: v for k, v in x.items() if k != "kaynak"} for x in B["k3-rep94"]["asama"]["2"]["kurallar"]])
        self.assertEqual([x["n"] for x in B["k3-rep94"]["asama"]["3"]["kurallar"] if x["tur"] == "min_kosum"], [25])
        self.assertEqual([x["n"] for x in B["k3-rep94muon"]["asama"]["3"]["kurallar"] if x["tur"] == "min_kosum"], [10])
        for k in ("1", "2", "3"):
            ar = [(x["alt"], x["ust"]) for x in B["k3-b0"]["asama"][k]["kurallar"] if x["tur"] == "aralik"]
            self.assertEqual(ar, [(0.05, 1.0), (0.0, 0.816)])
        for k in ("2", "3"):
            self.assertIn("kollar_farkli", [x["tur"] for x in B["k3-b0"]["asama"][k]["kurallar"]])
        self.assertEqual(B["k3-b0"]["_incele"]["esik"], 0.793)
        mek = {"sonlu", "aralik", "min_kosum"}
        for ad in ("k3-kal", "k3-kal-hedef"):
            for k, asm in B[ad]["asama"].items():
                self.assertTrue({x["tur"] for x in asm["kurallar"]} <= mek, f"{ad} {k}: yalnız mekanik kural")

    def test_varyantli_kural_kuyrukta_var(self):
        # varyant filtreli aralık kuralı o aşamada satırı olmayan bir ada bakarsa kapı BOŞUNA geçer → yasak
        for ad in U.BEKLENTILI:
            B = json.loads((self.dir["hayir"] / f"{ad}.beklenti.json").read_text(encoding="utf-8"))
            for k, asm in B["asama"].items():
                adlar = {j["varyant"] for j in self.Q["hayir"][ad] if str(j["asama"]) == k}
                for r in asm["kurallar"]:
                    if r.get("varyant"):
                        self.assertIn(r["varyant"], adlar, f"{ad} aşama {k}")
            asamalar = {str(j["asama"]) for j in self.Q["hayir"][ad]}
            self.assertTrue(asamalar <= set(B["asama"]), f"{ad}: kuyruk aşaması beklentide yok")


class E_Kalibrasyon(Ortak):
    def _olcumler(self, satirlar, gercek, dus=()):
        rx = re.compile(KAL_DESEN)
        out = []
        for j in satirlar:
            if not rx.search(j["varyant"]) or j["varyant"] in dus:
                continue
            a = argv_of(j)
            h = json.loads(al(a, "--hyp-json"))
            veri = al(a, "--veri")
            n, nd = BD.VERI_BOYUT[veri]
            w = h["net"]["widths"]["block3"] / BD.TABAN_GENISLIK["block3"]
            B, E, t = h["opt"]["batch_size"], h["opt"]["train_epochs"], h["net"]["tta_level"]
            adim = math.ceil(BD.adim_per_epoch(n, B) * E)
            sure = gercek["s"](w, t, nd) + gercek["a"](w, B) * adim
            out.append({"genislik_carpani": w, "batch_size": B, "tta_level": t, "n_deger": nd, "adim": adim, "sure": sure,
                        "cutout": h["aug"]["cutout"], "kaynak": j["varyant"]})
        return out

    GERCEK = {"s": lambda w, t, nd: (1.0 + 0.5 * t) * w * w * nd / 5000 + 0.7,
              "a": lambda w, B: 0.12 * w * w * (B / 1024) ** 0.9}

    def test_desen_yalniz_c12_disarida(self):
        rx = re.compile(KAL_DESEN)
        tum = self.Q["hayir"]["k3-kal"] + self.Q["hayir"]["k3-kal-hedef"]
        disari = {j["varyant"] for j in tum if not rx.search(j["varyant"])}
        self.assertEqual(disari, {"KAL_w1_b1024_t2_e9.9_c12"})

    def test_uydur_tanimlanabilir_ve_geri_kazanir(self):
        tum = self.Q["hayir"]["k3-kal"] + self.Q["hayir"]["k3-kal-hedef"]
        for dus in ((), ("KAL_w2_b2048_t2_e3",)):            # bellek OOM olsa da tasarım tanımlanabilir kalır
            olc = self._olcumler(tum, self.GERCEK, dus)
            tb = BD.kalibrasyon_uydur(olc)
            self.assertLess(tb["artik"]["bagil_maks"], 1e-9)
            for g in tb["adim"]:
                self.assertAlmostEqual(g["t_adim_sn"], self.GERCEK["a"](g["genislik_carpani"], g["batch_size"]), places=9)
            for g in tb["sabit"]:
                self.assertAlmostEqual(g["t_sabit_sn"], self.GERCEK["s"](g["genislik_carpani"], g["tta_level"], g["n_deger"]), places=9)
            anah = {(g["genislik_carpani"], g["batch_size"]) for g in tb["adim"]}
            self.assertEqual((2.0, 2048) in anah, not dus)
            self.assertEqual(len(anah), 12 if not dus else 11)
            sab = {(g["genislik_carpani"], g["tta_level"], g["n_deger"]) for g in tb["sabit"]}
            self.assertEqual(sab, {(w, t, nd) for w in U.KAL_W for t in (0, 1, 2) for nd in (5000, 10000)})

    def test_yalniz_tiny_tanimlanamaz_ortak_uydurma_gerekir(self):
        olc = self._olcumler(self.Q["hayir"]["k3-kal-hedef"], self.GERCEK)
        with self.assertRaises(BD.KalibrasyonHatasi):
            BD.kalibrasyon_uydur(olc)

    def test_b0_recetesi_epoch_saglik(self):
        # §5-6 sağlık denetiminin mekaniği: T = B0 süresi ise doldurucu 9.9'a döner
        tb = BD.KalibrasyonTablosu(BD.kalibrasyon_uydur(self._olcumler(self.Q["hayir"]["k3-kal"], self.GERCEK)))
        ape = BD.adim_per_epoch(45000, 1024)
        T = self.GERCEK["s"](1.0, 2, 5000) + self.GERCEK["a"](1.0, 1024) * math.ceil(ape * 9.9)
        r = BD.epoch_doldur(T, tb, 1.0, 1024, 2, 45000, 5000)
        self.assertAlmostEqual(r["epoch"], 9.9, delta=1.0 / ape)


class H_Kal2(Ortak):
    """K3 kapanış (şef kararı 2026-10-19; rakip/K3-KAL-TESHIS.md §D): KAL2 kuyrukları --isinma-birak taşır, w2×b2048 yok,
    eski kuyruklar bayraksız (tarihsel), --maks-sure 157.3 ile tanımlanabilir."""

    def test_birak_yalniz_yeni_kuyruklarda(self):
        for d in ("hayir", "evet"):
            for ad, ss in self.Q[d].items():
                for j in ss:
                    a = argv_of(j)
                    self.assertEqual("--isinma-birak" in a, ad in ("k3-kal2", "k3-kal2-hedef"), f"{d}/{ad}/{j['varyant']}")
                    # 2026-10-19 #2: rakip_kos varsayılanı bırakma → ayrıştırılmış değer her satırda True; eski (tarihsel)
                    # kuyruklar dosyada bayraksız kalır (yeniden koşulmaz; birebir yeniden üretim gerekirse --isinma-tut).
                    self.assertTrue(RK.arguman(a).isinma_birak)

    def test_kal2_hucreleri(self):
        k2, h2 = self.Q["hayir"]["k3-kal2"], self.Q["hayir"]["k3-kal2-hedef"]
        self.assertTrue(all(j["varyant"].startswith("KAL2_") for j in k2 + h2))
        self.assertFalse([j for j in k2 + h2 if "_w2_b2048_" in j["varyant"]])           # teşhis T10: uygun değil
        eski = {j["varyant"][len("KAL_"):] for j in self.Q["hayir"]["k3-kal"] if not j.get("oom_beklenen")}
        self.assertEqual({j["varyant"][len("KAL2_"):] for j in k2}, eski)               # tasarım aynı (bellek hariç)
        veri = Counter(al(argv_of(j), "--veri") for j in h2)
        self.assertEqual(veri, {"tinyimagenet32": 31, "imagenet32_100": 11})
        self.assertEqual({j["asama"] for j in h2 if al(argv_of(j), "--veri") == "imagenet32_100"}, {4})
        tiny_hucre = {(json.loads(al(argv_of(j), "--hyp-json"))["net"]["widths"]["block3"] / 256,
                       json.loads(al(argv_of(j), "--hyp-json"))["opt"]["batch_size"]) for j in h2
                      if al(argv_of(j), "--veri") == "tinyimagenet32"}
        self.assertEqual(tiny_hucre, {(w, B) for w in U.KAL_W for B in (512, 1024, 2048)} - {(2.0, 2048)})
        self.assertTrue(all(j["varyant"].startswith(("KAL2_tiny_", "KAL2_in32_")) for j in h2))
        rx = re.compile(KAL_DESEN)
        self.assertFalse([j for j in k2 + h2 if rx.search(j["varyant"])])               # eski desen KAL2'yi ALMAZ

    def test_hedef_val_gizliligi(self):
        """ON-KAYIT §1 (şef kararı 2026-10-19): k3-kal2-hedef'in BÜTÜN satırları --dogruluk-gizle, kural'da val_acc sınırı yok,
        beklenti metriği saglik_ok ve hiçbir kural doğruluk aralığı içermez; k3-kal2 (CIFAR-100) ve eski kuyruklar gizlemesiz."""
        for d in ("hayir", "evet"):
            for ad, ss in self.Q[d].items():
                for j in ss:
                    a = argv_of(j)
                    gizli = ad == "k3-kal2-hedef"
                    self.assertEqual("--dogruluk-gizle" in a, gizli, f"{ad}/{j['varyant']}")
                    self.assertEqual(RK.arguman(a).dogruluk_gizle, gizli)
                    if gizli:
                        self.assertNotIn("alt_sinir", json.loads(j["kural"]))
                        self.assertTrue(json.loads(j["kural"])["nan_kes"])
        B = json.loads((self.dir["hayir"] / "k3-kal2-hedef.beklenti.json").read_text(encoding="utf-8"))
        self.assertEqual(B["metrik"], "saglik_ok")
        for k, asm in B["asama"].items():
            for r in asm["kurallar"]:
                self.assertNotEqual(r.get("metrik"), "val_acc")
                if r["tur"] == "aralik":
                    self.assertEqual((r["alt"], r["ust"]), (1.0, 1.0))
            self.assertIn("ikincil_aralik", [r["tur"] for r in asm["kurallar"]])
        self.assertEqual(json.loads((self.dir["hayir"] / "k3-kal2.beklenti.json").read_text(encoding="utf-8"))["metrik"], "val_acc")

    def test_kal2_maks_sure_ile_tanimlanabilir(self):
        """Ölçülen normal ms/adım ile (U.OLCULEN_MS) her KAL2 satırının ölçülen süresi ≤ 157.3 s ve '^KAL2_(?!.*_c12)' +
        maks-sure filtresiyle uydurma tanımlanabilir; bütün (w, tta, n_deger) sabit ve 11 (w, B) adım kaydı geri kazanılır."""
        rx = re.compile(r"^KAL2_(?!.*_c12)")
        olc = []
        for j in self.Q["hayir"]["k3-kal2"] + self.Q["hayir"]["k3-kal2-hedef"]:
            if not rx.search(j["varyant"]):
                continue
            a = argv_of(j)
            h = json.loads(al(a, "--hyp-json"))
            n, nd = BD.VERI_BOYUT[al(a, "--veri")]
            w = h["net"]["widths"]["block3"] / 256
            B, E, t = h["opt"]["batch_size"], h["opt"]["train_epochs"], h["net"]["tta_level"]
            adim = math.ceil(BD.adim_per_epoch(n, B) * E)
            sure = (0.5 + 0.4 * t) * nd / 5000 + U.OLCULEN_MS[(w, B)] / 1000 * adim
            self.assertLessEqual(sure, 157.3, j["varyant"])
            olc.append({"genislik_carpani": w, "batch_size": B, "tta_level": t, "n_deger": nd, "adim": adim, "sure": sure,
                        "cutout": 0, "kaynak": j["varyant"]})
        tb = BD.kalibrasyon_uydur(olc)
        self.assertLess(tb["artik"]["bagil_maks"], 1e-9)
        self.assertEqual(len(tb["adim"]), 11)
        self.assertEqual({(g["genislik_carpani"], g["tta_level"], g["n_deger"]) for g in tb["sabit"]},
                         {(w, t, nd) for w in U.KAL_W for t in (0, 1, 2) for nd in (5000, 10000)})
        for ad in ("k3-kal2", "k3-kal2-hedef"):                                          # hyp anahtarları varyantta var
            for j in self.Q["hayir"][ad]:
                RK.hyp_oku(al(argv_of(j), "--hyp-json"))


class F_Yazim(unittest.TestCase):
    def setUp(self):
        self.kok = gecici()
        self.cd = self.kok / "kuyruk"

    def tearDown(self):
        shutil.rmtree(self.kok, ignore_errors=True)

    def _durum(self):
        return {p.name: p.read_bytes() for p in self.cd.glob("*") if p.name != "k3_uretim_ozeti.json"}

    def test_idempotent_ve_uzerine_yazma_korumasi(self):
        U.uret("hayir", self.cd)
        once = self._durum()
        oz = U.uret("hayir", self.cd)                                  # aynı içerik → bayraksız da geçer
        self.assertTrue(all(v["durum"] == "degismedi" for v in oz["kuyruklar"].values()))
        with self.assertRaises(U.Ret):
            U.uret("evet", self.cd)                                    # farklı içerik, bayrak yok → red, HİÇBİR şey yazılmaz
        self.assertEqual(self._durum(), once)
        oz = U.uret("evet", self.cd, uzerine_yaz=True)
        self.assertEqual(oz["kuyruklar"]["k3-rep94"]["durum"], "degismedi")      # legacy: derle etkisiz
        self.assertEqual(oz["kuyruklar"]["k3-b0"]["durum"], "uzerine_yazildi")
        for ad in U.BEKLENTILI:                                         # beklentiler değişmedi
            self.assertEqual((self.cd / f"{ad}.beklenti.json").read_bytes(), once[f"{ad}.beklenti.json"])

    def test_baslatilmis_kuyruk_ezilmez(self):
        U.uret("hayir", self.cd)
        (self.kok / "runs" / "kuyruklar").mkdir(parents=True)
        (self.kok / "runs" / "kuyruklar" / "k3-b0.baslat.json").write_text('{"pid": 1}', encoding="utf-8")
        once = self._durum()
        with self.assertRaises(U.Ret):
            U.uret("evet", self.cd, uzerine_yaz=True)
        self.assertEqual(self._durum(), once)

    def test_beklenti_degismez(self):
        U.uret("hayir", self.cd)
        y = self.cd / "k3-b0.beklenti.json"
        B = json.loads(y.read_text(encoding="utf-8"))
        B["asama"]["2"]["kurallar"][3]["alt"] = 0.10                    # sonradan "gevşetme/sıkılaştırma" girişimi
        y.write_text(json.dumps(B, ensure_ascii=False), encoding="utf-8")
        kurcalanmis = y.read_bytes()
        for uz in (False, True):
            with self.assertRaises(U.Ret):
                U.uret("hayir", self.cd, uzerine_yaz=uz)
        self.assertEqual(y.read_bytes(), kurcalanmis)                   # ezilmedi (elle incelenir)

    def test_kuru_hicbir_sey_yazmaz(self):
        U.uret("hayir", self.cd, kuru=True)
        self.assertFalse(self.cd.exists() and any(self.cd.iterdir()))

    def test_cli_rc(self):
        self.assertEqual(U.main(["--derle", "hayir", "--cikti-dir", str(self.cd)]), 0)
        self.assertEqual(U.main(["--derle", "evet", "--cikti-dir", str(self.cd)]), 2)
        self.assertEqual(U.main(["--derle", "evet", "--uzerine-yaz", "--cikti-dir", str(self.cd)]), 0)


class G_GercekKuyrukDosyalari(unittest.TestCase):
    """WS/kuyruk altındaki ÜRETİLMİŞ dosyalar betiğin --derle hayir çıktısıyla AYNI mı (salt-okunur karşılaştırma)."""

    def test_ws_kuyruk_eslesir(self):
        kd = WS / "kuyruk"
        if not (kd / "k3-b0.jsonl").exists():
            self.skipTest("WS/kuyruk henüz üretilmemiş")
        oz = json.loads((kd / "k3_uretim_ozeti.json").read_text(encoding="utf-8"))
        derle = oz["derle"]
        for ad in U.KUYRUKLAR:
            self.assertEqual((kd / f"{ad}.jsonl").read_text(encoding="utf-8"), U.jsonl_metni(U.URETICI[ad](U.PY_VARSAYILAN, derle == "evet")), ad)
            self.assertEqual(len(KQ.oku_kuyruk(kd / f"{ad}.jsonl")), sum(BEKLENEN[ad].values()))
        for ad in U.BEKLENTILI:
            self.assertEqual(json.loads((kd / f"{ad}.beklenti.json").read_text(encoding="utf-8")), U.beklentiler()[ad], ad)
        # 2026-10-18: K3 GPU kapısı açıldı; kuyruklar meşru olarak başlatıldı → "hiçbiri başlatılmamış" şartı kaldırıldı
        # (hafif mod bitti; orkestrasyon_durumu.md 18:42). İçerik eşleşmeleri yukarıda denetlenmeye devam eder.


class Z_TorchYok(unittest.TestCase):
    def test_torch_import_edilmedi(self):
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)

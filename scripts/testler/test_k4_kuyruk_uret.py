# -*- coding: utf-8 -*-
"""k4_kuyruk_uret.py — CPU testleri (GPU YOK, torch İÇE AKTARILMAZ).

Koşturma (Git Bash, env.sh yüklü):  CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_k4_kuyruk_uret.py
Satırlar SK/kuyruk.py'nin KENDİ okuyucusuyla (oku_kuyruk/kosum_komutu), komutlar rakip_kos.py'nin KENDİ ayrıştırıcısıyla (arguman),
aşama kapıları SK/beklenti_kontrol.py'nin KENDİSİYLE (sahte damgalı koşumlar üzerinde), N_dev katkısı scripts/n_dev_say.py::say ile
sınanır. Geçici dosyalar E:\\yzmakaleuretimskill\\.tmp altında; WS/kuyruk'a YAZILMAZ (yalnız okunur/karşılaştırılır).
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
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

TESTLER = Path(__file__).resolve().parent
WS = TESTLER.parents[1]
sys.path.insert(0, str(WS / "scripts"))
SK = Path(r"E:\yzmakaleuretimskill\.claude\skills\konudan-makale\scripts")

import k4_kuyruk_uret as U  # noqa: E402
import k3_kuyruk_uret as K3  # noqa: E402
import butce_doldurucu as BD  # noqa: E402
import n_dev_say as ND  # noqa: E402
import rakip_kos as RK  # noqa: E402  (modül düzeyi yalnız stdlib)

_spec = importlib.util.spec_from_file_location("sk_kuyruk", SK / "kuyruk.py")
KQ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(KQ)

TMP_KOK = Path(r"E:\yzmakaleuretimskill\.tmp")
BEKLENEN_ASAMA = {1: 2, 2: 1, 3: 6, 4: 4, 5: 140}
H03_SURE = {"H03_ep0p5x": 26.88, "H03_ep0p75x": 39.90, "H03_ep1p5x": 78.73, "H03_ep2x": 104.65, "H03_ep3x": 156.50}  # H03 kartı


def gecici(onek="test_k4kuyruk_"):
    TMP_KOK.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=onek, dir=TMP_KOK))


def argv_of(j):
    k = j["komut"]
    assert Path(k[0]).name == "python.exe" and Path(k[1]).resolve() == Path(RK.__file__).resolve(), k[:2]
    return k[2:]


def al(a, bayrak):
    return a[a.index(bayrak) + 1] if bayrak in a else None


def hyp_of(j):
    a = argv_of(j)
    return json.loads(al(a, "--hyp-json")) if "--hyp-json" in a else {}


def ast_hyp(yol):
    agac = ast.parse(Path(yol).read_text(encoding="utf-8"))
    dugum = next(n.value for n in agac.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "hyp")
    return eval(compile(ast.Expression(dugum), "hyp", "eval"), {"__builtins__": {}})


def sahte_kosum(kok, j, kuyruk, val_acc, sure=None, rc=0, sure_gecerli=1, i=0, neden=None):
    """kosum.py damga biçiminde sahte koşum dizini (config.json, .done, meta.json, metrics.json)."""
    rid = f"20261020-{100000 + i:06d}_{j['varyant']}_s{j['seed']}"
    d = Path(kok) / "runs" / rid
    d.mkdir(parents=True)
    sure = j.get("beklenen_egitim_sn", 52.4) if sure is None else sure
    m = {"val_acc": val_acc, "val_acc_notta": val_acc - 0.017, "egitim_sure_sn": sure, "sure_gecerli": sure_gecerli}
    (d / "config.json").write_text(json.dumps({"run_id": rid, "varyant": j["varyant"], "seed": j["seed"], "kuyruk": kuyruk,
                                               "asama": j["asama"], "baslangic": "2026-10-20T10:00:00"}), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": rc, "sure_sn": sure + 37.4, "metrics": m}), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"veri": {"veri": "cifar100", "bolum": "val"}}), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    if neden:
        (d / ".erken_durdurma.json").write_text(json.dumps({"neden": neden}), encoding="utf-8")
    return d


def kapi(kok, kuyruk, asama, beklenti):
    r = subprocess.run([sys.executable, str(SK / "beklenti_kontrol.py"), "--kok", str(kok), "--kuyruk", kuyruk, "--asama", str(asama),
                        "--beklenti", str(beklenti)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout


class Ortak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok = gecici()
        cls.kd = cls.kok / "kuyruk"
        cls.oz = U.uret(cls.kd)
        cls.Q = KQ.oku_kuyruk(cls.kd / "k4-tur1.jsonl")
        cls.B = json.loads((cls.kd / "k4-tur1.beklenti.json").read_text(encoding="utf-8"))
        cls.tablo = U.tablo_yukle()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def asama(self, k):
        return [j for j in self.Q if int(j["asama"]) == k]


class A_SemaVeSayilar(Ortak):
    def test_satir_ve_asama_sayilari(self):
        self.assertEqual(dict(Counter(int(j["asama"]) for j in self.Q)), BEKLENEN_ASAMA)
        self.assertEqual(len(self.Q), 153)

    def test_ekle_ile_ayni_sema_ve_kosum_komutu(self):
        anahtar = ["varyant", "seed", "etiket", "hipotez", "ebeveyn", "gpu_zorunlu", "asama", "zaman_siniri_dk", "kural", "komut"]
        for j in self.Q:
            self.assertEqual(list(j)[:10], anahtar)
            self.assertIsInstance(j["seed"], str)
            self.assertTrue(j["gpu_zorunlu"])
            cmd = KQ.kosum_komutu(WS, "k4-tur1", j)
            self.assertIn("--gpu-zorunlu", cmd)
            self.assertEqual(cmd[cmd.index("--asama") + 1], str(j["asama"]))
            self.assertEqual(cmd[cmd.index("--") + 1:], j["komut"])
            self.assertEqual(json.loads(j["kural"])["nan_kes"], True)
            self.assertIn("{RUN_DIR}", j["komut"])

    def test_hipotez_ebeveyn_alanlari(self):
        for j in self.Q:
            v = j["varyant"]
            if v == U.EBEVEYN:
                self.assertIsNone(j["hipotez"]); self.assertIsNone(j["ebeveyn"])
            else:
                self.assertEqual(j["ebeveyn"], U.EBEVEYN)
                self.assertEqual(j["hipotez"], v.split("_")[0])


class B_Komut(Ortak):
    def test_rakip_kos_ayristirir_ve_protokol(self):
        port_hyp = ast_hyp(WS / "varyantlar" / "ortak" / "airbench94.py")
        h05_hyp = ast_hyp(WS / U.H05_VARYANT)

        def alt_kume(o, t, yol):
            for k, v in o.items():
                self.assertIn(k, t, f"{yol}.{k} hyp'te yok (rakip_kos reddederdi)")
                if isinstance(v, dict):
                    alt_kume(v, t[k], f"{yol}.{k}")
        for j in self.Q:
            a = RK.arguman(argv_of(j))
            self.assertEqual((a.betik, a.veri, a.bolum, a.cihaz, a.norm), ("airbench94", "cifar100", "val", "cuda", "kaynak"))
            self.assertTrue(a.isinma and a.isinma_birak and not a.isinma_tut)
            self.assertEqual(a.isinma_epoch, 1.0)
            self.assertFalse(a.derle or a.dogruluk_gizle or a.konsol_maske)
            self.assertEqual(str(a.seed), j["seed"])
            self.assertEqual(a.cikti, "{RUN_DIR}")
            if j["varyant"].startswith("H05"):
                self.assertEqual(RK.varyant_yolu(a.varyant), (WS / U.H05_VARYANT).resolve())
                alt_kume(RK.hyp_oku(a.hyp_json), h05_hyp, "hyp")
            else:
                self.assertIsNone(a.varyant)
                if a.hyp_json:
                    alt_kume(RK.hyp_oku(a.hyp_json), port_hyp, "hyp")
        with self.assertRaises(ValueError):            # test kilidi
            K3.rk_komut("py", "airbench94", "cifar100", "test", 0, False)

    def test_ebeveyn_komutu_k3_b0_ab94_ile_ayni_artı_birak(self):
        """Ebeveyn = K3 k3-b0 B0_ab94 satırı birebir; tek fark --isinma-birak (ON-KAYIT §8). Kural/zaman sınırı da aynı."""
        k3 = next(j for j in KQ.oku_kuyruk(WS / "kuyruk" / "k3-b0.jsonl") if j["varyant"] == "B0_ab94" and j["asama"] == 3)
        for j in (x for x in self.Q if x["varyant"] == U.EBEVEYN):
            bek = list(k3["komut"])
            bek[bek.index("--seed") + 1] = j["seed"]
            bek.insert(bek.index("--norm"), "--isinma-birak")
            self.assertEqual(j["komut"], bek)
            self.assertEqual((j["kural"], j["zaman_siniri_dk"]), (k3["kural"], k3["zaman_siniri_dk"]))

    def test_kart_kolu_ebeveynden_tek_degisken(self):
        """Her kart kolunun komutu, ebeveynin aynı seed komutundan yalnız --hyp-json (ve H05'te --varyant) ile ayrışır."""
        eb = {j["seed"]: j["komut"] for j in self.Q if j["varyant"] == U.EBEVEYN}
        for j in self.Q:
            if j["varyant"] == U.EBEVEYN or j["seed"] not in eb:
                continue
            a = list(j["komut"])
            for bayrak in ("--hyp-json", "--varyant"):
                if bayrak in a:
                    i = a.index(bayrak); del a[i:i + 2]
            self.assertEqual(a, eb[j["seed"]], j["varyant"])
            h = hyp_of(j)["opt"]
            if j["varyant"].startswith("H03"):
                self.assertEqual(set(h), {"train_epochs"})
            elif j["varyant"].startswith("H09"):
                self.assertEqual(set(h), {"batch_size", "train_epochs"})
            else:
                self.assertEqual(set(h), {"head_lr_mult"})


class C_SeedVeSira(Ortak):
    def test_seed_kumeleri_M5(self):
        s = {}
        for j in self.asama(5):
            s.setdefault(j["varyant"], set()).add(int(j["seed"]))
        T, D = set(U.TARAMA), set(U.DOGRULAMA)
        self.assertEqual(s[U.EBEVEYN], T | D)
        self.assertEqual(s[U.H09], T | D)                      # H09: tek seviye, 5 + 15 = 20 (kart)
        for ad, _ in U.H03_EPOCH:
            self.assertEqual(s[ad], D)                         # H03: 5 seviye × 15, seçim yok
        for ad, _ in U.H05_M:
            self.assertEqual(s[ad], T)                         # H05: tarama 5 × 5
        for v, ss in s.items():
            self.assertTrue(ss <= s[U.EBEVEYN], f"{v}: ebeveynle farklı seed kümesi (M5)")
        self.assertEqual(len(D), 15)
        for j in self.Q:
            if int(j["asama"]) in (1, 2):
                self.assertEqual(j["seed"], "900"); self.assertTrue(j["varyant"].endswith("_duman"))
            elif int(j["asama"]) in (3, 4):
                self.assertIn(j["seed"], ("900", "901"))

    def test_serpistirme_ve_dondurme(self):
        a5 = self.asama(5)
        for blok, kol in ((U.TARAMA, U.TARAMA_KOLLARI), (U.DOGRULAMA, U.DOGRULAMA_KOLLARI)):
            satir = [j for j in a5 if int(j["seed"]) in blok]
            self.assertEqual(len(satir), len(blok) * len(kol))
            for i, s in enumerate(blok):
                grup = satir[i * len(kol):(i + 1) * len(kol)]
                self.assertTrue(all(int(j["seed"]) == s for j in grup), "seed içinde bitişik değil")
                r = i % len(kol)
                self.assertEqual([j["varyant"] for j in grup], list(kol[r:] + kol[:r]))
        sira = [int(j["seed"]) for j in a5]
        self.assertEqual(sira, sorted(sira), "tarama blokları (100–104) doğrulamadan (200–214) önce")

    def test_kucuk_asamalar_icerik(self):
        self.assertEqual({j["varyant"] for j in self.asama(1)}, {"H09_b512_T94_duman", "H05_hl10_duman"})
        self.assertEqual({j["varyant"] for j in self.asama(2)}, {"H03_ep3x_duman"})
        self.assertEqual(Counter(j["varyant"] for j in self.asama(3)), Counter({U.EBEVEYN: 2, U.H09: 2, "H05_hl10": 2}))
        self.assertEqual(Counter(j["varyant"] for j in self.asama(4)), Counter({"H03_ep2x": 2, "H03_ep3x": 2}))


class D_EpochVeSure(Ortak):
    def test_h03_epochlari_kart(self):
        for ad, E in U.H03_EPOCH:
            kat = {"H03_ep0p5x": 0.5, "H03_ep0p75x": 0.75, "H03_ep1p5x": 1.5, "H03_ep2x": 2, "H03_ep3x": 3}[ad]
            self.assertTrue(math.isclose(E, 9.9 * kat, rel_tol=1e-12))
        for j in self.Q:
            if j["varyant"].startswith("H03"):
                taban = j["varyant"].replace("_duman", "")
                self.assertEqual(hyp_of(j), {"opt": {"train_epochs": dict(U.H03_EPOCH)[taban]}})
                self.assertAlmostEqual(j["beklenen_egitim_sn"], H03_SURE[taban], delta=0.01)
                self.assertEqual(j["adim_beklenen"], math.ceil(43 * dict(U.H03_EPOCH)[taban]))

    def test_h09_epoch_ortak_doldurucudan(self):
        r = subprocess.run([sys.executable, str(WS / "scripts" / "butce_doldurucu.py"), "hesapla", "--T", "52.42", "--kalibrasyon",
                            str(U.KALIBRASYON), "--genislik", "1", "--batch", "512", "--tta", "2", "--veri", "cifar100"],
                           capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stderr)
        h = json.loads(r.stdout)
        for j in self.Q:
            if j["varyant"].startswith(U.H09):
                self.assertEqual(hyp_of(j), {"opt": {"batch_size": 512, "train_epochs": h["epoch"]}})
                self.assertEqual(j["adim_beklenen"], h["adim_toplam"])
                self.assertEqual(json.loads(j["kural"])["min_adim"], 3 * 87)
        self.assertEqual(h["adim_toplam"], 924)
        self.assertEqual(math.ceil(87 * U.H09_KART_E), h["adim_toplam"], "kartın elle E'si aynı adım sayısını vermeli")
        self.assertLess(abs(h["epoch"] - U.H09_KART_E), 1e-4)
        self.assertTrue(math.isclose(h["beklenen_sure_sn"], 52.46, abs_tol=0.01))

    def test_h05_seviyeleri(self):
        for j in self.Q:
            if j["varyant"].startswith("H05"):
                taban = j["varyant"].replace("_duman", "")
                self.assertEqual(hyp_of(j), {"opt": {"head_lr_mult": dict(U.H05_M)[taban]}})
        self.assertEqual(sorted(m for _, m in U.H05_M), [0.25, 0.5, 2.0, 4.0, 10.0])

    def test_gpu_sa_tahmini_tur1_onay_ile_uyumlu(self):
        a5 = self.oz["kuyruklar"]["k4-tur1"]["asama"]["5"]
        # TUR1-ONAY: H03 2.56 + H09 0.50 + H05 tarama 25×89.8 s (0.62) + ebeveyn 0.50 = 4.18 GPU-sa
        self.assertAlmostEqual(a5["duvar_gpu_sa"], 4.18, delta=0.05)
        self.assertEqual(self.oz["kuyruklar"]["k4-tur1"]["n_dev"], 140)


class E_Beklenti(Ortak):
    def test_kaynak_ve_asamalar(self):
        self.assertEqual(set(self.B["asama"]), {"1", "2", "3", "4", "5"})
        for k, a in self.B["asama"].items():
            for r in a["kurallar"]:
                if r["tur"] in ("aralik", "tavan", "yon_vs", "ikincil_aralik"):
                    self.assertIn("kaynak", r, f"a{k} {r}")

    def test_kurallarin_varyantlari_asamada_var_ve_min_kosum(self):
        for k, a in self.B["asama"].items():
            vs = {j["varyant"] for j in self.asama(int(k))}
            for r in a["kurallar"]:
                for alan in ("varyant", "referans"):
                    if r.get(alan):
                        self.assertIn(r[alan], vs, f"a{k}: {r['tur']} {alan}={r[alan]} bu aşamada koşmuyor (kural boşa düşer)")
                if r["tur"] == "min_kosum":
                    self.assertEqual(r["n"], BEKLENEN_ASAMA[int(k)])

    def test_sure_bantlari_asama_ayrimi(self):
        """ikincil_aralik varyant süzmez → T_94 bandı yalnız bütün koşumları T_94 sınıfında olan aşamalarda."""
        alt, ust = (1 - BD.TOLERANS) * 52.42, (1 + BD.TOLERANS) * 52.42
        for k, a in self.B["asama"].items():
            sr = [r for r in a["kurallar"] if r["tur"] == "ikincil_aralik" and r["metrik"] == "egitim_sure_sn"]
            self.assertEqual(len(sr), 1)
            if k in ("1", "3"):
                self.assertAlmostEqual(sr[0]["alt"], alt, places=2); self.assertAlmostEqual(sr[0]["ust"], ust, places=2)
                for j in self.asama(int(k)):
                    self.assertTrue(alt <= j["beklenen_egitim_sn"] <= ust, j["varyant"])
            else:
                self.assertEqual((sr[0]["alt"], sr[0]["ust"]), (1, 600))

    def test_tavanlar_ve_cipa(self):
        a3 = {(r["tur"], r.get("varyant")): r for r in self.B["asama"]["3"]["kurallar"]}
        self.assertEqual(a3[("tavan", U.H09)]["en_cok"], 0.06)
        self.assertEqual(a3[("tavan", "H05_hl10")]["en_cok"], 0.02)
        self.assertAlmostEqual(a3[("yon_vs", U.H09)]["en_az"], 0.003 - 0.0071, places=4)
        self.assertEqual((a3[("aralik", U.EBEVEYN)]["alt"], a3[("aralik", U.EBEVEYN)]["ust"]), (0.6848, 0.7048))
        for k in self.B["asama"]:
            ust = sorted(r["ust"] for r in self.B["asama"][k]["kurallar"] if r["tur"] == "aralik" and not r.get("varyant"))
            self.assertIn(0.793, ust); self.assertIn(0.816, ust)

    def test_sure_denetimi_blogu(self):
        sd = self.B["_sure_denetimi"]["varyant"]
        self.assertEqual(sd[U.H09]["beklenen_sn"], 52.42)
        self.assertTrue(sd[U.H09]["seviye"].startswith("DUR"))
        for ad, s in H03_SURE.items():
            self.assertAlmostEqual(sd[ad]["beklenen_sn"], s, delta=0.01)
            self.assertTrue(sd[ad]["seviye"].startswith("UYARI"))


class F_KapiSimulasyonu(Ortak):
    """SK/beklenti_kontrol.py sahte damgalı koşumlarda: doğru durum GEÇER, plasebo/süre/ters yön/tavan DURDURUR."""

    def kur(self, asama, deger, sure=None):
        kok = gecici("test_k4kapi_")
        self.addCleanup(shutil.rmtree, kok, True)
        for i, j in enumerate(self.asama(asama)):
            sahte_kosum(kok, j, "k4-tur1", deger(j), (sure or {}).get((j["varyant"], j["seed"])), i=i)
        return kapi(kok, "k4-tur1", asama, self.kd / "k4-tur1.beklenti.json")

    @staticmethod
    def normal(j):
        v, s = j["varyant"].replace("_duman", ""), int(j["seed"])
        taban = 0.6948 + (0.002 if s == 901 else -0.001)
        return taban + {"B0_ab94": 0.0, U.H09: 0.008, "H05_hl10": 0.003, "H03_ep2x": 0.035, "H03_ep3x": 0.05}.get(v, 0.0)

    def test_normal_gecer(self):
        for k in (1, 2, 3, 4):
            rc, out = self.kur(k, self.normal)
            self.assertIn(rc, (0, 1), f"a{k}:\n{out}")

    def test_plasebo_h05_durdurur(self):
        rc, out = self.kur(3, lambda j: self.normal(dict(j, varyant=U.EBEVEYN)) if j["varyant"] == "H05_hl10" else self.normal(j))
        self.assertEqual(rc, 2); self.assertIn("plasebo", out)

    def test_h09_sure_disi_durdurur(self):
        rc, out = self.kur(3, self.normal, sure={(U.H09, "901"): 56.0})
        self.assertEqual(rc, 2)
        rc1, _ = self.kur(1, self.normal, sure={("H09_b512_T94_duman", "900"): 49.0})
        self.assertEqual(rc1, 2)

    def test_h09_ters_yon_durdurur_gurultu_durdurmaz(self):
        rc, _ = self.kur(3, lambda j: self.normal(j) - (0.016 if j["varyant"] == U.H09 else 0))   # Δ ≈ −0.8 pp
        self.assertEqual(rc, 2)
        rc, out = self.kur(3, lambda j: self.normal(j) - (0.010 if j["varyant"] == U.H09 else 0))  # Δ ≈ −0.2 pp: gürültü
        self.assertIn(rc, (0, 1), out)

    def test_tavanlar_durdurur(self):
        rc, _ = self.kur(3, lambda j: self.normal(j) + (0.03 if j["varyant"] == "H05_hl10" else 0))   # H05 +3.3 pp > 2
        self.assertEqual(rc, 2)
        rc, _ = self.kur(4, lambda j: 0.80 if j["varyant"] == "H03_ep3x" else self.normal(j))         # ≥ 0.793 İNCELE
        self.assertEqual(rc, 2)
        rc, _ = self.kur(4, lambda j: 0.690 if j["varyant"] == "H03_ep2x" else self.normal(j))        # 2× < çıpa alt ucu
        self.assertEqual(rc, 2)


class G_NDev(Ortak):
    def test_n_dev_katkisi_sayaclA(self):
        kok = gecici("test_k4ndev_")
        self.addCleanup(shutil.rmtree, kok, True)
        for i, j in enumerate(self.Q):
            sahte_kosum(kok, j, "k4-tur1", 0.70, i=i)
        r = ND.say(kok, "2026-10-19T00:00:00")
        self.assertEqual(r["n_dev"], 140)
        self.assertEqual(r["dislanan_sayi"], {"onucus_seed": 13})
        self.assertEqual(r["varyant"][U.EBEVEYN]["n"], 20)
        self.assertEqual(sum(v["n"] for k, v in r["varyant"].items() if k.startswith("H03")), 75)
        kd = gecici("test_k4ndevd_")
        self.addCleanup(shutil.rmtree, kd, True)
        for i, j in enumerate(U.q_dogrulama(self.tablo, 4.0, True)):
            sahte_kosum(kd, j, "k4-tur1-dogrulama", 0.70, i=i)
        self.assertEqual(ND.say(kd, "2026-10-19T00:00:00")["n_dev"], 30)


class H_Dogrulama(Ortak):
    def test_satirlar(self):
        Q = U.q_dogrulama(self.tablo, 4.0, True)
        self.assertEqual(Counter(int(j["asama"]) for j in Q), Counter({1: 1, 3: 30}))
        self.assertEqual({int(j["seed"]) for j in Q if j["asama"] == 3}, set(U.DOGRULAMA))
        self.assertEqual(Counter(j["varyant"] for j in Q if j["asama"] == 3), Counter({"H05_hl4": 15, U.H09_ABL: 15}))
        abl = next(j for j in Q if j["varyant"] == U.H09_ABL)
        self.assertEqual(hyp_of(abl), {"opt": {"batch_size": 512, "train_epochs": 9.9}})
        self.assertEqual(abl["adim_beklenen"], 862)
        self.assertAlmostEqual(abl["beklenen_egitim_sn"], 49.00, delta=0.01)
        Q2 = U.q_dogrulama(self.tablo, 0.25, False)
        self.assertEqual([j["varyant"] for j in Q2], ["H05_hl0p25"] * 15)
        self.assertEqual({int(j["asama"]) for j in Q2}, {3})
        Q3 = U.q_dogrulama(self.tablo, None, True)
        self.assertEqual(Counter(j["varyant"] for j in Q3), Counter({U.H09_ABL: 15, U.H09_ABL + "_duman": 1}))
        with self.assertRaises(K3.Ret):
            U.q_dogrulama(self.tablo, None, False)
        with self.assertRaises(K3.Ret):
            U.q_dogrulama(self.tablo, 3.0, False)
        for j in Q:
            RK.arguman(argv_of(j))

    def test_beklenti_ve_kuru(self):
        kd = gecici("test_k4dog_") / "kuyruk"
        self.addCleanup(shutil.rmtree, kd.parent, True)
        oz = U.dogrulama(4.0, False, kd, kuru=True)
        self.assertFalse(kd.exists())
        self.assertEqual(oz["kuyruklar"]["k4-tur1-dogrulama"]["n_dev"], 15)
        U.dogrulama(4.0, False, kd)
        b = json.loads((kd / "k4-tur1-dogrulama.beklenti.json").read_text(encoding="utf-8"))
        self.assertEqual(set(b["asama"]), {"3"})
        with self.assertRaises(K3.Ret):              # farklı seçimle yeniden üretim: beklenti ezilmez
            U.dogrulama(2.0, False, kd, uzerine_yaz=True)


class I_Yardimcilar(Ortak):
    def test_h05_sec_ve_sure_denetle(self):
        kok = gecici("test_k4sec_")
        self.addCleanup(shutil.rmtree, kok, True)
        (kok / "kuyruk").mkdir()
        shutil.copy(self.kd / "k4-tur1.beklenti.json", kok / "kuyruk" / "k4-tur1.beklenti.json")
        art = {"H05_hl0p25": -0.004, "H05_hl0p5": -0.001, "H05_hl2": 0.002, "H05_hl4": 0.005, "H05_hl10": 0.001}
        for i, j in enumerate(self.asama(5)):
            if int(j["seed"]) in U.TARAMA:
                sahte_kosum(kok, j, "k4-tur1", 0.69 + 0.001 * int(j["seed"]) % 7 + art.get(j["varyant"], 0.0),
                            sure=60.0 if j["varyant"] == U.H09 else None, i=i)
        r = U.h05_sec(kok)
        self.assertEqual(r["m"], 4.0)
        sd = U.sure_denetle(kok, "k4-tur1", 5)
        self.assertFalse(sd[U.H09]["gecerli"])
        self.assertTrue(sd[U.EBEVEYN]["gecerli"])
        kok2 = gecici("test_k4sec2_")
        self.addCleanup(shutil.rmtree, kok2, True)
        for i, j in enumerate(self.asama(5)):
            if int(j["seed"]) in U.TARAMA:
                sahte_kosum(kok2, j, "k4-tur1", 0.69 - (0.002 if j["varyant"].startswith("H05") else 0), i=i)
        r2 = U.h05_sec(kok2)
        self.assertIsNone(r2["m"]); self.assertTrue(r2["karar"].startswith("ÖLDÜR"))
        kok3 = gecici("test_k4sec3_")
        self.addCleanup(shutil.rmtree, kok3, True)
        for i, j in enumerate(self.asama(5)[:20]):
            sahte_kosum(kok3, j, "k4-tur1", 0.69, i=i)
        self.assertEqual(U.h05_sec(kok3)["karar"], "EKSİK")


class J_Yazim(unittest.TestCase):
    def setUp(self):
        self.kok = gecici("test_k4yaz_")
        self.kd = self.kok / "kuyruk"

    def tearDown(self):
        shutil.rmtree(self.kok, ignore_errors=True)

    def test_kuru_idempotent_koruma(self):
        U.uret(self.kd, kuru=True)
        self.assertFalse(self.kd.exists())
        U.uret(self.kd)
        oz = U.uret(self.kd)
        self.assertEqual(oz["kuyruklar"]["k4-tur1"]["durum"], "degismedi")
        self.assertEqual(oz["kuyruklar"]["k4-tur1"]["beklenti_durum"], "degismedi")
        y = self.kd / "k4-tur1.jsonl"
        y.write_text(y.read_text(encoding="utf-8").replace('"seed": "214"', '"seed": "299"', 1), encoding="utf-8")
        with self.assertRaises(K3.Ret):
            U.uret(self.kd)
        (self.kok / "runs" / "kuyruklar").mkdir(parents=True)
        (self.kok / "runs" / "kuyruklar" / "k4-tur1.baslat.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(K3.Ret):
            U.uret(self.kd, uzerine_yaz=True)

    def test_beklenti_degismez(self):
        U.uret(self.kd)
        b = self.kd / "k4-tur1.beklenti.json"
        b.write_text(b.read_text(encoding="utf-8").replace("0.6848", "0.6000"), encoding="utf-8")
        with self.assertRaises(K3.Ret):
            U.uret(self.kd, uzerine_yaz=True)

    def test_cli_rc(self):
        r = subprocess.run([sys.executable, str(WS / "scripts" / "k4_kuyruk_uret.py"), "uret", "--kuru"], capture_output=True)
        self.assertEqual(r.returncode, 0)
        r = subprocess.run([sys.executable, str(WS / "scripts" / "k4_kuyruk_uret.py"), "dogrulama", "--h05-m", "yok",
                            "--h09-ablasyon", "hayir", "--kuru"], capture_output=True)
        self.assertEqual(r.returncode, 2)


class K_GercekDosyalar(unittest.TestCase):
    def test_ws_kuyruk_eslesir_ve_test_yok(self):
        kd = WS / "kuyruk"
        if not (kd / "k4-tur1.jsonl").exists():
            self.skipTest("WS/kuyruk/k4-tur1 henüz üretilmemiş")
        t = U.tablo_yukle()
        self.assertEqual((kd / "k4-tur1.jsonl").read_text(encoding="utf-8"), K3.jsonl_metni(U.q_tur1(t)))
        self.assertEqual(json.loads((kd / "k4-tur1.beklenti.json").read_text(encoding="utf-8")), U.beklenti_tur1(t))
        self.assertNotIn("--bolum\", \"test", (kd / "k4-tur1.jsonl").read_text(encoding="utf-8"))
        dq = kd / "k4-tur1-dogrulama.jsonl"
        if dq.exists():   # 2026-10-19 17:21 şef: h05-sec m=10 + H09 TUT → ablasyon (orkestrasyon_durumu); üreticiyle birebir
            self.assertEqual(dq.read_text(encoding="utf-8"), K3.jsonl_metni(U.q_dogrulama(t, 10.0, True)))


# ═════════════════════════ K4 TUR 2 ═════════════════════════
def karsi_kol_tur1(kok, i0=50000):
    """sec_tur2'nin okuduğu tur 1 karşı kolları: k4-tur1-v2 a5, B0_ab94 ve H05_hl10 seed 100–104."""
    for n, s in enumerate(U.TARAMA):
        for v, x in ((U.EBEVEYN, 0.695), ("H05_hl10", 0.720)):
            sahte_kosum(kok, {"varyant": v, "seed": str(s), "asama": 5, "beklenen_egitim_sn": 52.4}, "k4-tur1-v2", x + 0.001 * n,
                        i=i0 + 10 * n + (v == "H05_hl10"))


class T2_Ortak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tablo = U.tablo_yukle()
        cls.D = U.q_tur2_duman(cls.tablo)
        cls.Q = U.q_tur2(cls.tablo)
        cls.B = U.beklenti_tur2(cls.tablo)
        cls.kok = gecici("test_k4t2_")
        cls.kd = cls.kok / "kuyruk"
        U.tur2_duman(cls.kd)
        U.tur2(cikti_dir=cls.kd, kok=cls.kok)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def asama(self, k, Q=None):
        return [j for j in (Q or self.Q) if int(j["asama"]) == k]


class T2_A_Satirlar(T2_Ortak):
    def test_sayilar_ve_seedler(self):
        self.assertEqual([(j["varyant"], j["seed"], j["asama"]) for j in self.D],
                         [("H05b_hl80_duman", "900", 1), ("H08_lr2x_duman", "900", 1), ("H02_ls0p714_duman", "900", 1)])
        self.assertEqual(Counter(int(j["asama"]) for j in self.Q), Counter({2: 8, 3: 65}))
        a2 = self.asama(2)
        self.assertEqual(Counter(j["varyant"] for j in a2), Counter({"B0_ab94_surukleme": 1, "H05_hl10_surukleme": 1, "H05b_hl80": 2,
                                                                    "H08_lr2x": 2, "H02_ls0p714": 2}))
        self.assertTrue(all(j["seed"] == "900" for j in a2 if j["varyant"].endswith("_surukleme")))
        s = {}
        for j in self.asama(3):
            s.setdefault(j["varyant"], set()).add(int(j["seed"]))
        self.assertEqual(set(s), {a for k in U.TUR2_KART.values() for a, _ in k[0]})
        self.assertTrue(all(v == set(U.TARAMA) for v in s.values()))

    def test_seed_oncelikli_serpistirme(self):
        a3 = self.asama(3)
        kol = U._seviyeler("H05b") + U._seviyeler("H08") + U._seviyeler("H02")
        for i, sd in enumerate(U.TARAMA):
            g = a3[i * len(kol):(i + 1) * len(kol)]
            self.assertTrue(all(int(j["seed"]) == sd for j in g))
            r = i % len(kol)
            self.assertEqual([j["varyant"] for j in g], list(kol[r:] + kol[:r]))

    def test_komut_ve_tek_degisken(self):
        port = ast_hyp(WS / "varyantlar" / "ortak" / "airbench94.py")
        h05 = ast_hyp(WS / U.H05_VARYANT)
        eb = U.k4_satir(U.kollar2(self.tablo)[0], U.EBEVEYN, 900, 2, "x")["komut"]
        for j in self.D + self.Q:
            a = RK.arguman(argv_of(j))
            self.assertEqual((a.betik, a.veri, a.bolum, a.cihaz, a.norm, a.isinma_epoch), ("airbench94", "cifar100", "val", "cuda", "kaynak", 1.0))
            self.assertTrue(a.isinma and a.isinma_birak)
            taban = j["varyant"].replace("_duman", "").replace("_surukleme", "")
            kart = U.kart_of(taban)
            if kart:
                (anahtar, deger), = hyp_of(j)["opt"].items()
                self.assertEqual(anahtar, U.TUR2_KART[kart][1])
                self.assertEqual(deger, dict(U.TUR2_KART[kart][0])[taban])
                self.assertIn(anahtar, (h05 if kart == "H05b" else port)["opt"])
                self.assertEqual(j["ebeveyn"], U.TUR2_KART[kart][2])
                self.assertEqual(j["hipotez"], kart)
                self.assertEqual(a.varyant is not None, kart == "H05b")
            k = list(j["komut"])
            k[k.index("--seed") + 1] = "900"
            for bayrak in ("--hyp-json", "--varyant"):
                if bayrak in k:
                    i = k.index(bayrak); del k[i:i + 2]
            self.assertEqual(k, eb, j["varyant"])

    def test_plasebo_cakismasi_yok(self):
        """(b) Aynı aşama + aynı seed'de iki satırın komutu (ad dışında) aynı OLMAMALI — kollar_farkli ile çakışan kontrol satırı yok."""
        for Q in (self.D, self.Q):
            g = Counter((j["asama"], j["seed"], json.dumps(j["komut"][2:])) for j in Q)
            self.assertEqual(max(g.values()), 1)

    def test_dus(self):
        Q = U.q_tur2(self.tablo, ("H05b_hl80", "H08_lr2x"))
        self.assertEqual(Counter(int(j["asama"]) for j in Q), Counter({2: 8, 3: 55}))
        self.assertEqual({j["varyant"] for j in self.asama(2, Q)} - {"B0_ab94_surukleme", "H05_hl10_surukleme"},
                         {"H05b_hl40", "H08_lr1p41x", "H02_ls0p714"})
        for bad in (("H02_ls0p714",), ("H05b_hl20", "H05b_hl40", "H05b_hl80"), ("H05_hl10",)):
            with self.assertRaises(K3.Ret):
                U.q_tur2(self.tablo, bad)


class T2_B_Beklenti(T2_Ortak):
    def test_kaynak_varyant_min(self):
        for k, a in self.B["asama"].items():
            vs = {j["varyant"] for j in self.asama(int(k))}
            for r in a["kurallar"]:
                if r["tur"] in ("aralik", "tavan", "ikincil_aralik"):
                    self.assertIn("kaynak", r)
                if r.get("varyant"):
                    self.assertIn(r["varyant"], vs)
                if r["tur"] == "min_kosum":
                    self.assertEqual(r["n"], len(self.asama(int(k))))
                self.assertNotEqual(r["tur"], "yon_vs", "üç kart iki yönlü: yön kuralı yok")
        d = U.beklenti_tur2_duman(self.tablo)["asama"]["1"]["kurallar"]
        self.assertIn({"tur": "min_kosum", "n": 3, "kaynak": "mekanik: aşamadaki satır sayısı kadar başarılı koşum"}, d)

    def test_esikler(self):
        r2 = {(r["tur"], r.get("varyant"), r.get("metrik")): r for r in self.B["asama"]["2"]["kurallar"]}
        self.assertEqual(r2[("aralik", "H05b_hl80", None)]["ust"], round((0.7210 + 0.7176) / 2 + 0.02, 4))   # 0.7393
        self.assertEqual(r2[("aralik", "H08_lr2x", None)]["ust"], 0.714)
        self.assertEqual(r2[("aralik", "H02_ls0p714", None)]["ust"], 0.706)
        self.assertEqual(r2[("ikincil_aralik", None, "val_acc")]["ust"], 0.740)
        self.assertIn("DURDURUCU", r2[("aralik", "H05b_hl80", None)]["kaynak"])
        self.assertEqual((r2[("aralik", "B0_ab94_surukleme", None)]["alt"], r2[("aralik", "B0_ab94_surukleme", None)]["ust"]), (0.677, 0.707))
        self.assertEqual((r2[("aralik", "H05_hl10_surukleme", None)]["alt"], r2[("aralik", "H05_hl10_surukleme", None)]["ust"]), (0.706, 0.736))
        t = r2[("ikincil_aralik", None, "egitim_sure_sn")]
        self.assertAlmostEqual(t["alt"], 0.95 * 52.42, places=2); self.assertAlmostEqual(t["ust"], 1.05 * 52.42, places=2)
        r3 = {(r["tur"], r.get("varyant")): r for r in self.B["asama"]["3"]["kurallar"]}
        self.assertEqual(r3[("aralik", "H05b_hl20")]["ust"], round(0.71980 + 0.02, 4))
        self.assertEqual(r3[("aralik", "H02_ls0p00")]["ust"], round(0.69664 + 0.012, 4))


class T2_C_Kapi(T2_Ortak):
    def kur(self, deger, sure=None):
        kok = gecici("test_k4t2kapi_")
        self.addCleanup(shutil.rmtree, kok, True)
        for i, j in enumerate(self.asama(2)):
            sahte_kosum(kok, j, "k4-tur2", deger(j), (sure or {}).get(j["varyant"]), i=i)
        return kapi(kok, "k4-tur2", 2, self.kd / "k4-tur2.beklenti.json")

    @staticmethod
    def normal(j):
        return {"B0_ab94_surukleme": 0.6905, "H05_hl10_surukleme": 0.7190, "H05b_hl80": 0.718, "H08_lr2x": 0.690,
                "H02_ls0p714": 0.684}[j["varyant"]] + (0.002 if j["seed"] == "901" else 0)

    def test_normal_gecer_ve_ihlaller(self):
        rc, out = self.kur(self.normal)
        self.assertIn(rc, (0, 1), out)
        for bozuk in ({"H05b_hl80": 0.745}, {"B0_ab94_surukleme": 0.674}, {"H05_hl10_surukleme": 0.738}, {"H08_lr2x": 0.716},
                      {"H02_ls0p714": 0.708}):
            rc, out = self.kur(lambda j: bozuk.get(j["varyant"], self.normal(j)))
            self.assertEqual(rc, 2, f"{bozuk}\n{out}")
        rc, _ = self.kur(self.normal, sure={"H08_lr2x": 56.0})
        self.assertEqual(rc, 2)


class T2_D_NDevVeAkis(T2_Ortak):
    def test_n_dev(self):
        kok = gecici("test_k4t2ndev_")
        self.addCleanup(shutil.rmtree, kok, True)
        i = 0
        for q, Q in (("k4-tur2-duman", self.D), ("k4-tur2", self.Q),
                     ("k4-tur2-dogrulama", U.q_tur2_dogrulama(self.tablo, {"H05b": "H05b_hl40", "H08": "H08_lr1p41x", "H02": "H02_ls0p05"}))):
            for j in Q:
                sahte_kosum(kok, j, q, 0.70, i=i); i += 1
        r = ND.say(kok, "2026-10-19T00:00:00")
        self.assertEqual(r["n_dev"], 65 + 45)
        self.assertEqual(r["dislanan_sayi"], {"onucus_seed": 3 + 8})

    def test_duman_okuma_ve_tur2(self):
        kok = gecici("test_k4t2dum_")
        self.addCleanup(shutil.rmtree, kok, True)
        kd = kok / "kuyruk"
        self.assertIsNone(U.duman_degerlendir(kok))
        sahte_kosum(kok, self.D[0], "k4-tur2-duman", 0.01, rc=95, i=1, neden="kayip_nan=nan (NaN/Inf) — ıraksama")
        sahte_kosum(kok, self.D[1], "k4-tur2-duman", 0.69, i=2)
        sahte_kosum(kok, self.D[2], "k4-tur2-duman", 0.68, i=3)
        dd = U.duman_degerlendir(kok)
        self.assertEqual((dd["dus"], dd["hata"], dd["eksik"]), (["H05b_hl80"], [], []))
        oz = U.tur2(cikti_dir=kd, kok=kok)
        self.assertEqual(oz["dus"], ["H05b_hl80"])
        Q = KQ.oku_kuyruk(kd / "k4-tur2.jsonl")
        self.assertNotIn("H05b_hl80", {j["varyant"] for j in Q})
        self.assertIn("H05b_hl40", {j["varyant"] for j in Q if j["asama"] == 2})
        with self.assertRaises(K3.Ret):
            U.tur2(dus=[], cikti_dir=kd, kok=kok, kuru=True)                 # elle --dus duman sonucuyla uyuşmalı
        # ön-uçuşta H08_lr2x ıraksarsa yeni adla yeniden üretimde o da düşer
        j = next(x for x in self.asama(2) if x["varyant"] == "H08_lr2x")
        sahte_kosum(kok, j, "k4-tur2", 0.01, rc=95, i=4, neden="adım 129: val_acc=0.01 < alt sınır 0.05 (beklenti ihlali — şans düzeyi/öğrenmiyor)")
        oz = U.tur2(cikti_dir=kd, kok=kok, ad="k4-tur2-v2")
        self.assertEqual(oz["dus"], ["H05b_hl80", "H08_lr2x"])

    def test_duman_hata_durdurur(self):
        for bozuk in ({"i": 2, "val": 0.01, "rc": 95, "neden": "kayip_nan=nan (NaN/Inf)"},   # H02 ıraksadı: düşürme yok
                      {"i": 1, "val": 0.69, "rc": 0, "sure": 58.0},                         # süre bandı dışı
                      {"i": 1, "val": 0.69, "rc": 1}):                                      # çökme
            kok = gecici("test_k4t2dh_")
            self.addCleanup(shutil.rmtree, kok, True)
            for n, j in enumerate(self.D):
                if n == bozuk["i"]:
                    sahte_kosum(kok, j, "k4-tur2-duman", bozuk["val"], sure=bozuk.get("sure"), rc=bozuk["rc"], i=n, neden=bozuk.get("neden"))
                else:
                    sahte_kosum(kok, j, "k4-tur2-duman", 0.69, i=n)
            with self.assertRaises(K3.Ret):
                U.tur2(cikti_dir=kok / "kuyruk", kok=kok, kuru=True)


class T2_E_Secim(T2_Ortak):
    def kur_tarama(self, art, iraksa=(), basarisiz=()):
        kok = gecici("test_k4t2sec_")
        self.addCleanup(shutil.rmtree, kok, True)
        karsi_kol_tur1(kok)
        for i, j in enumerate(self.asama(3)):
            n = int(j["seed"]) - 100
            ref = 0.720 if U.kart_of(j["varyant"]) == "H05b" else 0.695
            if (j["varyant"], j["seed"]) in iraksa:
                sahte_kosum(kok, j, "k4-tur2", 0.01, rc=95, i=i, neden="kayip_nan=nan (NaN/Inf) — ıraksama")
            elif (j["varyant"], j["seed"]) in basarisiz:
                sahte_kosum(kok, j, "k4-tur2", 0.69, rc=1, i=i)
            else:
                sahte_kosum(kok, j, "k4-tur2", ref + 0.001 * n + art.get(j["varyant"], 0.0), i=i)
        return kok

    def test_secim(self):
        kok = self.kur_tarama({"H05b_hl20": 0.001, "H05b_hl40": 0.002, "H05b_hl80": 0.009, "H08_lr1p41x": 0.004, "H02_ls0p05": -0.001},
                              iraksa={("H05b_hl80", "103")})
        r = U.sec_tur2("H05b", kok)
        self.assertEqual((r["secim"], r["dusen"]), ("H05b_hl40", ["H05b_hl80 (taramada ıraksadı)"]))   # m=80 tamamen düştü
        self.assertEqual(U.sec_tur2("H08", kok)["secim"], "H08_lr1p41x")
        r = U.sec_tur2("H02", kok)
        self.assertIsNone(r["secim"]); self.assertTrue(r["karar"].startswith("ÖLDÜR"))
        kok2 = self.kur_tarama({}, basarisiz={("H02_ls0p30", "101")}, iraksa={("H02_ls0p50", "102")})
        self.assertEqual(U.sec_tur2("H02", kok2)["karar"], "EKSİK")

    def test_dogrulama_tur2(self):
        Q = U.q_tur2_dogrulama(self.tablo, {"H05b": "H05b_hl40", "H08": None, "H02": "H02_ls0p05"})
        self.assertEqual(Counter(j["varyant"] for j in Q), Counter({"H05b_hl40": 15, "H02_ls0p05": 15}))
        self.assertEqual({int(j["seed"]) for j in Q}, set(U.DOGRULAMA))
        self.assertEqual({j["asama"] for j in Q}, {3})
        self.assertEqual(U.seviye_ad("H08", 16.26), "H08_lr1p41x")
        with self.assertRaises(K3.Ret):
            U.seviye_ad("H05b", 10)
        with self.assertRaises(K3.Ret):
            U.q_tur2_dogrulama(self.tablo, {"H05b": None, "H08": None, "H02": None})
        with self.assertRaises(K3.Ret):
            U.q_tur2_dogrulama(self.tablo, {"H05b": "H08_lr2x"})

    def test_tur1_referanslari_runs_ile_ayni(self):
        R = {}
        for k in U.kosumlari_oku_tum(WS, lambda q: q in ("k4-tur1", "k4-tur1-v2")):
            R[(k["kuyruk"], k["varyant"], k["seed"])] = k["m"].get("val_acc")
        if not R:
            self.skipTest("tur 1 koşumları yok")
        for v, (a, b) in U.TUR1_ONUCUS.items():
            self.assertAlmostEqual(R[("k4-tur1", v, 900)], a, places=4); self.assertAlmostEqual(R[("k4-tur1", v, 901)], b, places=4)
        for v, o in U.TUR1_TARAMA_ORT.items():
            self.assertAlmostEqual(sum(R[("k4-tur1-v2", v, s)] for s in U.TARAMA) / 5, o, places=5)


class T2_F_GercekDosyalar(unittest.TestCase):
    def test_ws_eslesir(self):
        kd = WS / "kuyruk"
        if not (kd / "k4-tur2-duman.jsonl").exists():
            self.skipTest("k4-tur2-duman yazılmamış")
        t = U.tablo_yukle()
        self.assertEqual((kd / "k4-tur2-duman.jsonl").read_text(encoding="utf-8"), K3.jsonl_metni(U.q_tur2_duman(t)))
        self.assertEqual(json.loads((kd / "k4-tur2-duman.beklenti.json").read_text(encoding="utf-8")), U.beklenti_tur2_duman(t))
        if (kd / "k4-tur2.jsonl").exists():   # düşmesiz üretim + şef sürüklenme revizyonu (±0.015) artık üreticinin VARSAYILANI
            self.assertEqual((kd / "k4-tur2.jsonl").read_text(encoding="utf-8"), K3.jsonl_metni(U.q_tur2(t)))
            self.assertEqual(json.loads((kd / "k4-tur2.beklenti.json").read_text(encoding="utf-8")), U.beklenti_tur2(t))
        if (kd / "k4-tur2-v2.jsonl").exists():   # ön-uçuşta m=80 ıraksadı → --dus H05b_hl80 (beklentide şefin v2 notu: yalnız bantlar)
            self.assertEqual((kd / "k4-tur2-v2.jsonl").read_text(encoding="utf-8"), K3.jsonl_metni(U.q_tur2(t, ("H05b_hl80",))))
            bant = lambda b: [(r["alt"], r["ust"]) for r in b["asama"]["2"]["kurallar"] if "surukleme" in str(r.get("varyant"))]  # noqa: E731
            self.assertEqual(bant(json.loads((kd / "k4-tur2-v2.beklenti.json").read_text(encoding="utf-8"))),
                             bant(U.beklenti_tur2(t, ("H05b_hl80",))))
        dq = kd / "k4-tur2-dogrulama.jsonl"
        if dq.exists():   # şef seçimi: H05b ÖLDÜR, H08 lr×2, H02 ε=0.1 (orkestrasyon_durumu 10-20 00:14)
            self.assertEqual(dq.read_text(encoding="utf-8"),
                             K3.jsonl_metni(U.q_tur2_dogrulama(t, {"H05b": None, "H08": "H08_lr2x", "H02": "H02_ls0p10"})))


class T2_G_SeciciDus(T2_Ortak):
    """Hata düzeltmesi (tur 2): kart kuralıyla önceden düşmüş seviye (tarama satırı hiç yazılmamış) EKSİK sayılmamalı."""

    def test_dus_eksik_sayilmaz(self):
        kok = gecici("test_k4t2dus_")
        self.addCleanup(shutil.rmtree, kok, True)
        karsi_kol_tur1(kok)
        Q = U.q_tur2(self.tablo, ("H05b_hl80",))
        for i, j in enumerate(x for x in Q if x["asama"] == 3):
            sahte_kosum(kok, j, "k4-tur2-v2", (0.720 if j["varyant"].startswith("H05b") else 0.695) - 0.004, i=i)
        self.assertEqual(U.sec_tur2("H05b", kok)["karar"], "EKSİK")                 # eski davranış (--dus yok)
        r = U.sec_tur2("H05b", kok, ("H05b_hl80",))
        self.assertTrue(r["karar"].startswith("ÖLDÜR")); self.assertEqual(r["dusen"], ["H05b_hl80 (önceden düşürüldü: --dus)"])
        with self.assertRaises(K3.Ret):
            U.sec_tur2("H02", kok, ("H02_ls0p714",))                                  # H02'de düşürme kuralı yok
        with self.assertRaises(K3.Ret):
            U.sec_tur2("H05b", kok, ("H08_lr2x",))
        r = subprocess.run([sys.executable, str(WS / "scripts" / "k4_kuyruk_uret.py"), "h05b-sec", "--dus", "H05b_hl80"], capture_output=True)
        self.assertEqual(r.returncode, 0)


# ═════════════════════════ K4 TUR 3 ═════════════════════════
TABLO_LOG = "-----\n" + "".join(f"|     | {e:>3} | 0.1 | {5.0 * e:.4f} |\n" for e in range(1, 11)) + "-----\n"


def sahte_h04(kok, j, kuyruk, i, ayrilan=3000.0, toplam=6141.0, rc=0, log=TABLO_LOG, sure=None, val=0.72):
    d = sahte_kosum(kok, j, kuyruk, val, sure=sure, rc=rc, i=i)
    w = dict(U.H04_W)[j["varyant"].replace("_duman", "")]
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    m.update({"n_egitim": 45000, "adim": 426, "gpu_bellek_ayrilan_tepe_mb": ayrilan, "gpu_toplam_mb": toplam})
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"veri": {"veri": "cifar100", "bolum": "val"}, "isinma_birak": True,
                                             "hyp_etkin": {"net": {"widths": U.BD.genislikler(w)}, "opt": {"batch_size": 1024}}}),
                                 encoding="utf-8")
    (d / "stdout.log").write_text(log, encoding="utf-8")
    return d


class T3_Ortak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tablo = U.tablo_yukle()
        cls.D = U.q_tur3_duman(cls.tablo)
        cls.Q = U.q_tur3(cls.tablo)
        cls.B = U.beklenti_tur3(cls.tablo)
        cls.kok = gecici("test_k4t3_")
        cls.kd = cls.kok / "kuyruk"
        U.tur3_duman(cls.kd)
        U.tur3(cikti_dir=cls.kd, kok=cls.kok)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def asama(self, k, Q=None):
        return [j for j in (Q or self.Q) if int(j["asama"]) == k]


class T3_A_Satirlar(T3_Ortak):
    def test_sayilar_seed_sira(self):
        self.assertEqual([(j["varyant"], j["seed"], j["asama"]) for j in self.D], [("H04_w2x_duman", "900", 1), ("H06_cut8_duman", "900", 1)])
        self.assertEqual(Counter(int(j["asama"]) for j in self.Q), Counter({2: 3, 3: 2, 4: 55}))
        self.assertEqual([(j["varyant"], j["seed"]) for j in self.asama(2)],
                         [("B0_ab94_surukleme", "900"), ("H06_cut8", "900"), ("H06_cut8", "901")])
        self.assertEqual([(j["varyant"], j["seed"]) for j in self.asama(3)], [("H04_w2x", "900"), ("H04_w2x", "901")])
        s = {}
        for j in self.asama(4):
            s.setdefault(j["varyant"], set()).add(int(j["seed"]))
        self.assertEqual(s, {"H06_cut4": set(U.TARAMA), "H06_cut8": set(U.TARAMA), "H04_w0p75x": set(U.DOGRULAMA),
                             "H04_w1p5x": set(U.DOGRULAMA), "H04_w2x": set(U.DOGRULAMA)})
        a4 = self.asama(4)
        h04 = [j for j in a4 if j["varyant"].startswith("H04")]
        kol = U._seviyeler3("H04")
        for i, sd in enumerate(U.DOGRULAMA):
            g = h04[i * 3:(i + 1) * 3]
            r = i % 3
            self.assertEqual([j["varyant"] for j in g], list(kol[r:] + kol[:r])); self.assertTrue(all(int(j["seed"]) == sd for j in g))

    def test_komut_tek_degisken(self):
        port = ast_hyp(WS / "varyantlar" / "ortak" / "airbench94.py")
        h06 = ast_hyp(WS / U.H06_VARYANT)
        eb = U.k4_satir(U.kollar3(self.tablo)[0], U.EBEVEYN, 900, 2, "x")["komut"]
        for j in self.D + self.Q:
            a = RK.arguman(argv_of(j))
            self.assertEqual((a.betik, a.veri, a.bolum, a.cihaz, a.norm, a.isinma_epoch), ("airbench94", "cifar100", "val", "cuda", "kaynak", 1.0))
            self.assertTrue(a.isinma and a.isinma_birak)
            taban = j["varyant"].replace("_duman", "").replace("_surukleme", "")
            kart = U.kart3_of(taban)
            h = hyp_of(j)
            if kart == "H04":
                w = dict(U.H04_W)[taban]
                self.assertEqual(h, {"net": {"widths": U.BD.genislikler(w)}})
                self.assertIn("widths", port["net"]); self.assertEqual(set(h["net"]["widths"]), set(port["net"]["widths"]))
                self.assertEqual(j["ek_yuk_tahmin_sn"], U.H04_EK_YUK[w])
                self.assertAlmostEqual(j["beklenen_egitim_sn"], {0.75: 39.35, 1.5: 101.60, 2.0: 139.64}[w], delta=0.01)   # H04 kartı
                self.assertIsNone(a.varyant)
            elif kart == "H06":
                self.assertEqual(h, {"aug": {"cutout": dict(U.H06_S)[taban], "flip": True, "translate": 2}})
                self.assertEqual(set(h["aug"]), set(h06["aug"]))
                self.assertEqual(RK.varyant_yolu(a.varyant), (WS / U.H06_VARYANT).resolve())
            else:
                self.assertEqual(j["varyant"], "B0_ab94_surukleme")
            if kart:
                self.assertEqual((j["hipotez"], j["ebeveyn"]), (kart, U.EBEVEYN))
            k = list(j["komut"])
            k[k.index("--seed") + 1] = "900"
            for bayrak in ("--hyp-json", "--varyant"):
                if bayrak in k:
                    i = k.index(bayrak); del k[i:i + 2]
            self.assertEqual(k, eb, j["varyant"])
        for Q in (self.D, self.Q):
            self.assertEqual(max(Counter((j["asama"], j["seed"], json.dumps(j["komut"][2:])) for j in Q).values()), 1)

    def test_dus_ve_dogrulama(self):
        Q = U.q_tur3(self.tablo, ("H04_w2x",))
        self.assertEqual(Counter(int(j["asama"]) for j in Q), Counter({2: 3, 3: 2, 4: 40}))
        self.assertEqual({j["varyant"] for j in self.asama(3, Q)}, {"H04_w1p5x"})
        for bad in (("H06_cut8",), ("H04_w0p75x", "H04_w1p5x", "H04_w2x")):
            with self.assertRaises(K3.Ret):
                U.q_tur3(self.tablo, bad)
        D = U.q_tur3_dogrulama(self.tablo, "H06_cut4")
        self.assertEqual([(j["varyant"], int(j["seed"]), j["asama"]) for j in D], [("H06_cut4", s, 3) for s in U.DOGRULAMA])
        self.assertEqual(U.seviye_ad3("H06", 8), "H06_cut8")
        for bad in (None, "H04_w2x"):
            with self.assertRaises(K3.Ret):
                U.q_tur3_dogrulama(self.tablo, bad)


class T3_B_Beklenti(T3_Ortak):
    def test_kurallar(self):
        for k, a in self.B["asama"].items():
            vs = {j["varyant"] for j in self.asama(int(k))}
            for r in a["kurallar"]:
                if r["tur"] in ("aralik", "tavan", "ikincil_aralik"):
                    self.assertIn("kaynak", r)
                if r.get("varyant"):
                    self.assertIn(r["varyant"], vs)
                if r["tur"] == "min_kosum":
                    self.assertEqual(r["n"], len(self.asama(int(k))))
        r2 = {(r["tur"], r.get("varyant"), r.get("metrik")): r for r in self.B["asama"]["2"]["kurallar"]}
        s = r2[("aralik", "B0_ab94_surukleme", None)]
        self.assertEqual((s["alt"], s["ust"]), (0.677, 0.707))                         # ±0.015 varsayılan (tur 2 şef revizyonu)
        self.assertIn("ŞEF REVİZYONU", s["kaynak"]); self.assertIn("≤ 0.006", s["kaynak"])   # kaynak metni korunur
        self.assertEqual(r2[("aralik", "H06_cut8", None)]["ust"], 0.704)
        self.assertAlmostEqual(r2[("ikincil_aralik", None, "egitim_sure_sn")]["ust"], 1.05 * 52.42, places=2)
        r3 = {(r["tur"], r.get("varyant"), r.get("metrik")): r for r in self.B["asama"]["3"]["kurallar"]}
        t = r3[("ikincil_aralik", None, "egitim_sure_sn")]
        self.assertAlmostEqual(t["alt"], 0.75 * 139.64, delta=0.05); self.assertAlmostEqual(t["ust"], 1.25 * 139.64, delta=0.05)
        self.assertEqual(r3[("aralik", "H04_w2x", None)]["alt"], round(0.694 - 0.0071, 4))
        r4 = {(r["tur"], r.get("varyant")): r for r in self.B["asama"]["4"]["kurallar"]}
        self.assertEqual(r4[("aralik", "H06_cut4")]["ust"], round(0.69664 + 0.01, 4))
        self.assertFalse(any(r["tur"] == "ikincil_aralik" and r["metrik"] == "egitim_sure_sn" and r["ust"] < 600
                             for r in self.B["asama"]["4"]["kurallar"]), "a4 karışık süre sınıfı: yalnız mekanik süre")
        sd = self.B["_sure_denetimi"]["varyant"]
        self.assertAlmostEqual(sd["H04_w2x"]["beklenen_sn"], 139.64, delta=0.01); self.assertEqual(sd["H06_cut8"]["beklenen_sn"], 52.42)

    def test_tur2_suruklenme_ile_ayni_kural(self):
        k2 = [r for r in U.beklenti_tur2(self.tablo)["asama"]["2"]["kurallar"] if r.get("varyant") == "B0_ab94_surukleme"][0]
        k3 = [r for r in self.B["asama"]["2"]["kurallar"] if r.get("varyant") == "B0_ab94_surukleme"][0]
        self.assertEqual((k2["alt"], k2["ust"]), (k3["alt"], k3["ust"]))


class T3_C_Kapi(T3_Ortak):
    def kur(self, asama, deger, sure=None):
        kok = gecici("test_k4t3kapi_")
        self.addCleanup(shutil.rmtree, kok, True)
        for i, j in enumerate(self.asama(asama)):
            sahte_kosum(kok, j, "k4-tur3", deger(j), (sure or {}).get(j["varyant"]), i=i)
        return kapi(kok, "k4-tur3", asama, self.kd / "k4-tur3.beklenti.json")

    @staticmethod
    def normal(j):
        return {"B0_ab94_surukleme": 0.690, "H06_cut8": 0.680, "H04_w2x": 0.742}[j["varyant"]] + (0.002 if j["seed"] == "901" else 0)

    def test_gecer_ve_durdurur(self):
        for k in (2, 3):
            rc, out = self.kur(k, self.normal)
            self.assertIn(rc, (0, 1), out)
        rc, out = self.kur(2, lambda j: 0.690 if j["varyant"] != "H06_cut8" or j["seed"] == "901" else 0.690)   # H06 s900 = B0 s900
        self.assertEqual(rc, 2); self.assertIn("plasebo", out)
        for bozuk in ({"B0_ab94_surukleme": 0.670}, {"H06_cut8": 0.712}):
            rc, _ = self.kur(2, lambda j: bozuk.get(j["varyant"], self.normal(j)))
            self.assertEqual(rc, 2, bozuk)
        rc, _ = self.kur(2, self.normal, sure={"H06_cut8": 56.0}); self.assertEqual(rc, 2)
        rc, _ = self.kur(3, self.normal, sure={"H04_w2x": 52.5}); self.assertEqual(rc, 2)          # genişlik yutulmuş (plasebo)
        rc, _ = self.kur(3, lambda j: 0.68); self.assertEqual(rc, 2)                               # ham Δ ters
        rc, _ = self.kur(3, self.normal, sure={"H04_w2x": 150.0}); self.assertIn(rc, (0, 1))       # ±%5 dışı ama P bandında: UYARI


class T3_D_NDevVeDuman(T3_Ortak):
    def test_n_dev(self):
        kok = gecici("test_k4t3ndev_")
        self.addCleanup(shutil.rmtree, kok, True)
        i = 0
        for q, Q in (("k4-tur3-duman", self.D), ("k4-tur3", self.Q), ("k4-tur3-dogrulama", U.q_tur3_dogrulama(self.tablo, "H06_cut4"))):
            for j in Q:
                sahte_kosum(kok, j, q, 0.70, i=i); i += 1
        r = ND.say(kok, "2026-10-19T00:00:00")
        self.assertEqual(r["n_dev"], 55 + 15)
        self.assertEqual(r["dislanan_sayi"], {"onucus_seed": 2 + 5})
        oz = U.tur3(cikti_dir=gecici("test_k4t3oz_") / "kuyruk", kok=gecici("test_k4t3bos_"), kuru=True)
        self.assertEqual(oz["kuyruklar"]["k4-tur3"]["n_dev"], 55)
        self.assertAlmostEqual(oz["kuyruklar"]["k4-tur3"]["asama"]["4"]["duvar_gpu_sa"], 1.75 + 0.25, delta=0.02)   # H04 kartı 1.75 + H06 tarama

    def duman(self, h04=None, h06=None):
        kok = gecici("test_k4t3dum_")
        self.addCleanup(shutil.rmtree, kok, True)
        sahte_h04(kok, self.D[0], "k4-tur3-duman", 1, **(h04 or {}))
        sahte_kosum(kok, self.D[1], "k4-tur3-duman", 0.68, i=2, **(h06 or {}))
        return kok

    def test_duman_degerlendir(self):
        dd = U.duman3_degerlendir(self.duman())
        self.assertEqual((dd["dus"], dd["hata"], dd["eksik"]), ([], [], []))
        dd = U.duman3_degerlendir(self.duman(h04={"ayrilan": 5800.0}))                   # (c) ≥ 0.92·kart → bellek-uygun değil
        self.assertEqual(dd["dus"], ["H04_w2x"]); self.assertEqual(dd["hata"], [])
        dd = U.duman3_degerlendir(self.duman(h04={"rc": 1, "log": "torch.OutOfMemoryError: CUDA out of memory"}))
        self.assertEqual(dd["dus"], ["H04_w2x"])
        dd = U.duman3_degerlendir(self.duman(h04={"sure": 150.0}))                      # ±%5 dışı → yalnız UYARI
        self.assertEqual((dd["dus"], dd["hata"]), ([], [])); self.assertTrue(dd["uyari"])
        for k in (self.duman(h04={"sure": 52.5}), self.duman(h04={"rc": 1, "log": "Traceback ValueError"}),
                  self.duman(h06={"sure": 56.0}), self.duman(h06={"rc": 95, "neden": "kayip_nan=nan (NaN/Inf)"})):
            dd = U.duman3_degerlendir(k)
            self.assertTrue(dd["hata"], dd)
            with self.assertRaises(K3.Ret):
                U.tur3(cikti_dir=k / "kuyruk", kok=k, kuru=True)

    def test_tur3_otomatik_dus(self):
        kok = self.duman(h04={"ayrilan": 5800.0})
        oz = U.tur3(cikti_dir=kok / "kuyruk", kok=kok)
        self.assertEqual(oz["dus"], ["H04_w2x"])
        Q = KQ.oku_kuyruk(kok / "kuyruk" / "k4-tur3.jsonl")
        self.assertNotIn("H04_w2x", {j["varyant"] for j in Q})
        with self.assertRaises(K3.Ret):
            U.tur3(dus=[], cikti_dir=kok / "kuyruk", kok=kok, kuru=True, ad="k4-tur3-x")
        # duman temiz, ön-uçuşta (a3) w2 bellek-uygun değil → yeniden üretimde düşer
        kok2 = self.duman()
        for n, j in enumerate(self.asama(3)):
            sahte_h04(kok2, j, "k4-tur3", 10 + n, ayrilan=5900.0)
        self.assertEqual(U.duman3_degerlendir(kok2)["dus"], ["H04_w2x"])


class T3_E_Secim(T3_Ortak):
    def test_h06_sec(self):
        kok = gecici("test_k4t3sec_")
        self.addCleanup(shutil.rmtree, kok, True)
        karsi_kol_tur1(kok)
        art = {"H06_cut4": -0.004, "H06_cut8": -0.012}
        for i, j in enumerate(x for x in self.asama(4) if x["varyant"].startswith("H06")):
            sahte_kosum(kok, j, "k4-tur3", 0.695 + 0.001 * (int(j["seed"]) - 100) + art[j["varyant"]], i=i)
        r = U.sec_tur3("H06", kok)
        self.assertIsNone(r["secim"]); self.assertTrue(r["karar"].startswith("ÖLDÜR"))
        with self.assertRaises(K3.Ret):
            U.sec_tur3("H06", kok, ("H06_cut8",))           # H06'da düşürme kuralı yok
        with self.assertRaises(K3.Ret):
            U.sec_tur3("H04", kok)


class T3_F_GercekDosyalar(unittest.TestCase):
    def test_ws_eslesir(self):
        kd = WS / "kuyruk"
        if not (kd / "k4-tur3-duman.jsonl").exists():
            self.skipTest("k4-tur3-duman yazılmamış")
        t = U.tablo_yukle()
        self.assertEqual((kd / "k4-tur3-duman.jsonl").read_text(encoding="utf-8"), K3.jsonl_metni(U.q_tur3_duman(t)))
        self.assertEqual(json.loads((kd / "k4-tur3-duman.beklenti.json").read_text(encoding="utf-8")), U.beklenti_tur3_duman(t))
        if (kd / "k4-tur3.jsonl").exists():
            self.assertEqual((kd / "k4-tur3.jsonl").read_text(encoding="utf-8"), K3.jsonl_metni(U.q_tur3(t)))
            self.assertEqual(json.loads((kd / "k4-tur3.beklenti.json").read_text(encoding="utf-8")), U.beklenti_tur3(t))


# ═════════════════════════ K4 TUR 4 (H11 birleşim kartı) ═════════════════════════
H11_KART_HYP_OPT = {"C": {"head_lr_mult"}, "B": {"head_lr_mult", "lr", "batch_size"}, "A": {"head_lr_mult", "lr", "batch_size"}}


class T4_Ortak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tablo = U.tablo_yukle()
        cls.D = U.q_tur4_duman(cls.tablo)
        cls.Q = U.q_tur4(cls.tablo)
        cls.BD_ = U.beklenti_tur4_duman(cls.tablo)
        cls.B = U.beklenti_tur4(cls.tablo)
        cls.kok = gecici("test_k4t4_")
        cls.kd = cls.kok / "kuyruk"
        U.tur4_duman(cls.kd)
        U.tur4(cikti_dir=cls.kd, kok=cls.kok)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def asama(self, k, Q=None):
        return [j for j in (Q or self.Q) if int(j["asama"]) == k]


class T4_A_R(unittest.TestCase):
    """R = Ψ_K (r_hyp_uret.psi; üretici YALNIZ R'yi çağırır): sınır koşulu, CIFAR-100 (§1a), Tiny (§1b; Ş1 etkin koruma, Ş4), K_b (Ş3)."""
    def test_sinir_kosulu_K10(self):
        for _, bil in U.ADAYLAR:
            r = U.r_psi(10, bil)
            self.assertEqual((r["m"], r["lr"], r["batch_size"], r["genislik_izgara"], r["koruma_bagladi"]), (1.0, 11.5, 1024, 1.0, False))

    def test_cifar100(self):
        r = {h: U.r_psi(100, b) for h, b in U.ADAYLAR}
        bek = {"C": (10.0, 11.5, 1024, 1.0), "B": (10.0, 23.0, 512, 1.0), "A": (10.0, 23.0, 512, 2.0)}
        for h, (m, lr, B, w) in bek.items():
            self.assertEqual(r[h]["m"], m); self.assertAlmostEqual(r[h]["lr"], lr, places=12)
            self.assertEqual((r[h]["batch_size"], r[h]["genislik_izgara"]), (B, w))
        self.assertAlmostEqual(r["B"]["m_etkin_carpan"], 20.0, places=9)        # Ş1: etkin 20 ≤ 40 → koruma devreye girmez
        self.assertFalse(any(x["koruma_bagladi"] for x in r.values()))
        self.assertAlmostEqual(U.R.A_LR, 0.30103, places=5); self.assertAlmostEqual(U.R.A_W, 0.30103, places=5)

    def test_tiny_s1_etkin_koruma_ve_s4_izgara(self):
        c, b, a = (U.r_psi(200, bil) for _, bil in U.ADAYLAR)
        self.assertEqual((c["m"], c["lr"], c["koruma_bagladi"]), (20.0, 11.5, False))           # C: literal = etkin = 20 ≤ 40
        self.assertAlmostEqual(b["lr"], 28.34, delta=0.005)
        self.assertEqual(b["m_literal"], 20.0)
        self.assertTrue(b["koruma_bagladi"]); self.assertAlmostEqual(b["m"], 16.23, delta=0.005)  # H11 §1b: 40·11.5/28.34
        self.assertAlmostEqual(b["m_etkin_carpan"], 40.0, places=9)
        self.assertAlmostEqual(a["genislik_ham"], 2.46, delta=0.005); self.assertEqual(a["genislik_izgara"], 2.0)   # Ş4
        x = U.r_psi(1000, ("H05",))
        self.assertEqual((x["m_literal"], x["m"], x["koruma_bagladi"]), (100.0, 40.0, True))     # C: etkin = literal tavan 40

    def test_kb_ve_izgara(self):
        self.assertEqual(U.r_psi(31.0, ("H05", "H09", "H08"))["batch_size"], 1024)
        self.assertEqual(U.r_psi(31.7, ("H05", "H09", "H08"))["batch_size"], 512)
        self.assertAlmostEqual(U.R.K_B, 31.6, delta=0.03)                                         # Ş3 (R: √1000 = 31.62)
        for w, bek in ((0.5, 0.75), (0.75, 0.75), (0.9, 1.0), (1.3, 1.5), (1.5, 1.5), (1.7, 1.5), (1.9, 2.0), (2.0, 2.0), (2.46, 2.0)):
            self.assertEqual(U.R.izgara_kirp(w), bek, w)

    def test_kuyruk_R_ile_ayni(self):
        """Şef 2026-10-25: hyp ELLE yazılmaz — her H11 satırının --hyp-json'u ve --kural min_adim'i R.r_hyp(cifar100, aday, T=G) ile
        BİREBİR; referans (şef): @T C 9.8340/423, B 10.6128/924, A 4.0605/354; A@½T 1.9343/169 min_adim MUAF (Ş6)."""
        t = U.tablo_yukle()
        Q = U.q_tur4_duman(t) + U.q_tur4(t)
        n = 0
        for j in Q:
            hc = U.h11_coz(j["varyant"])
            if not hc:
                continue
            x = U.R.r_hyp("cifar100", hc[0], T=dict(U.G4)[hc[1]], tablo=t)
            self.assertEqual(hyp_of(j), x["hyp"], j["varyant"])
            self.assertEqual(al(argv_of(j), "--hyp-json"), json.dumps(x["hyp"], separators=(",", ":"), sort_keys=True))
            self.assertEqual(json.loads(j["kural"]).get("min_adim"), x["min_adim"]["kural"], j["varyant"])
            self.assertEqual(j["adim_beklenen"], x["phi"]["adim_toplam"])
            self.assertEqual(RK.varyant_yolu(RK.arguman(argv_of(j)).varyant), (WS / x["varyant"]).resolve())
            n += 1
        self.assertEqual(n, 4 + 4 + 135)
        ref = {("C", 52.42): (9.8340, 423, False), ("B", 52.42): (10.6128, 924, False), ("A", 52.42): (4.0605, 354, False),
               ("A", 26.21): (1.9343, 169, True)}
        for (h, G), (E, adim, muaf) in ref.items():
            x = U.R.r_hyp("cifar100", h, T=G, tablo=t)
            self.assertAlmostEqual(x["hyp"]["opt"]["train_epochs"], E, delta=6e-5)
            self.assertEqual((x["phi"]["adim_toplam"], x["min_adim"]["muaf"]), (adim, muaf))
            self.assertNotEqual(x["hyp"]["opt"]["train_epochs"], E)                                # tam hassasiyet (4 hane değil)
        self.assertIsNone(U.R.r_hyp("cifar100", "A", T=26.21, tablo=t)["min_adim"]["kural"])


class T4_B_Satirlar(T4_Ortak):
    def test_sayilar_seed_sira(self):
        self.assertEqual([(j["varyant"], j["seed"], j["asama"]) for j in self.D],
                         [("H11_A_g05_duman", "900", 1), ("H11_A_g1_duman", "900", 1), ("H11_B_g1_duman", "900", 1),
                          ("H11_C_g1_duman", "900", 1)])
        self.assertEqual(Counter(int(j["asama"]) for j in self.Q), Counter({2: 6, 3: 135}))
        self.assertEqual([(j["varyant"], j["seed"]) for j in self.asama(2)],
                         [("B0_ab94_surukleme", "900"), ("H05_hl10_surukleme", "900"), ("H11_A_g1", "900"), ("H11_B_g1", "900"),
                          ("H11_B_g1", "901"), ("H11_A_g1", "901")])
        s = {}
        for j in self.asama(3):
            s.setdefault(j["varyant"], []).append(int(j["seed"]))
        self.assertEqual(set(s), {f"H11_{h}_{g}" for h in "CBA" for g in ("g05", "g1", "g2")})
        for v, ss in s.items():
            self.assertEqual(sorted(ss), list(range(300, 315)), v)                                  # M5: aynı seed kümesi, B0 yok (Ş5)
        self.assertFalse(any(j["varyant"].startswith("B0") for j in self.asama(3)))
        kol = U.tur4_tam_kollari()
        self.assertEqual(kol[:3], ("H11_C_g05", "H11_C_g1", "H11_C_g2"))
        a3 = self.asama(3)
        for i, sd in enumerate(U.TAM4):                                                              # seed-öncelikli, döndürülmüş
            g = a3[i * 9:(i + 1) * 9]
            r = i % 9
            self.assertEqual([j["varyant"] for j in g], list(kol[r:] + kol[:r])); self.assertTrue(all(int(j["seed"]) == sd for j in g))
        self.assertEqual([j["varyant"] for j in a3[:9]], ["H11_C_g05", "H11_C_g1", "H11_C_g2", "H11_B_g05", "H11_B_g1", "H11_B_g2",
                                                          "H11_A_g05", "H11_A_g1", "H11_A_g2"])

    def test_sema_kosum_komutu(self):
        anahtar = ["varyant", "seed", "etiket", "hipotez", "ebeveyn", "gpu_zorunlu", "asama", "zaman_siniri_dk", "kural", "komut"]
        for q, Q in (("k4-tur4-duman", self.D), ("k4-tur4", self.Q)):
            for j in Q:
                self.assertEqual(list(j)[:10], anahtar)
                cmd = KQ.kosum_komutu(WS, q, j)
                self.assertIn("--gpu-zorunlu", cmd); self.assertEqual(cmd[cmd.index("--") + 1:], j["komut"])
                self.assertEqual(cmd[cmd.index("--asama") + 1], str(j["asama"]))
                self.assertEqual(j["zaman_siniri_dk"], 20.0)
            self.assertEqual(KQ.oku_kuyruk(self.kd / f"{q}.jsonl"), [json.loads(json.dumps(j)) for j in Q])
        for j in self.D + self.Q:
            if j["varyant"].startswith("H11"):
                self.assertEqual((j["hipotez"], j["ebeveyn"]), ("H11", "H05_hl10"))
        self.assertEqual({(j["varyant"], j["hipotez"], j["ebeveyn"]) for j in self.asama(2) if j["varyant"].endswith("_surukleme")},
                         {("B0_ab94_surukleme", None, None), ("H05_hl10_surukleme", "H05", "B0_ab94")})

    def test_komut_hyp_kart_1a(self):
        h05 = ast_hyp(WS / U.H05_VARYANT)
        sur = next(j for j in self.Q if j["varyant"] == "H05_hl10_surukleme")["komut"]

        def alt_kume(o, t, yol):
            for k, v in o.items():
                self.assertIn(k, t, f"{yol}.{k} H05 varyant hyp'inde yok (rakip_kos reddederdi)")
                if isinstance(v, dict):
                    alt_kume(v, t[k], f"{yol}.{k}")
        for j in self.D + self.Q:
            a = RK.arguman(argv_of(j))
            self.assertEqual((a.betik, a.veri, a.bolum, a.cihaz, a.norm, a.isinma_epoch), ("airbench94", "cifar100", "val", "cuda", "kaynak", 1.0))
            self.assertTrue(a.isinma and a.isinma_birak and not a.isinma_tut)
            self.assertFalse(a.derle or a.dogruluk_gizle or a.konsol_maske)
            self.assertNotIn("test", argv_of(j)[argv_of(j).index("--bolum") + 1])
            hc = U.h11_coz(j["varyant"])
            if not hc:
                continue
            ad = U.h11_ad(*hc)
            h = hyp_of(j)
            alt_kume(h, h05, "hyp")
            self.assertEqual(RK.varyant_yolu(a.varyant), (WS / U.H05_VARYANT).resolve())
            self.assertEqual(set(h["opt"]) - {"train_epochs"}, H11_KART_HYP_OPT[hc[0]])
            self.assertEqual(h["opt"]["head_lr_mult"], 10.0)
            self.assertAlmostEqual(h["opt"]["train_epochs"], U.H11_KART_E[ad], delta=2e-4)          # H11 §1a (elle, 4 hane)
            self.assertEqual(j["adim_beklenen"], U.H11_KART_ADIM[ad])
            self.assertEqual(j["adim_beklenen"], math.ceil(U.BD.adim_per_epoch(45000, h["opt"].get("batch_size", 1024)) * h["opt"]["train_epochs"]))
            if hc[0] in "BA":
                self.assertEqual((h["opt"]["lr"], h["opt"]["batch_size"]), (23.0, 512))
            if hc[0] == "A":
                self.assertEqual(h["net"], {"widths": {"block1": 128, "block2": 512, "block3": 512}})
            else:
                self.assertNotIn("net", h)
            self.assertEqual(j["butce_G_sn"], dict(U.G4)[hc[1]])
            self.assertLess(abs(j["beklenen_egitim_sn"] - j["butce_G_sn"]) / j["butce_G_sn"], 0.005)   # doldurucu ≈ G
            # tek değişken zinciri: komut, sürüklenme H05_hl10 komutundan yalnız --seed ve --hyp-json ile ayrışır
            k = list(j["komut"]); e = list(sur)
            k[k.index("--seed") + 1] = e[e.index("--seed") + 1]
            k[k.index("--hyp-json") + 1] = e[e.index("--hyp-json") + 1]
            self.assertEqual(k, e, j["varyant"])
        for Q in (self.D, self.Q):
            self.assertEqual(max(Counter((j["asama"], j["seed"], json.dumps(j["komut"][2:])) for j in Q).values()), 1)

    def test_ic_ice_zincir(self):
        K, _ = U.kollar4(self.tablo)
        for g, _ in U.G4:
            c, b, a = (K[U.h11_ad(h, g)]["hyp"] for h in "CBA")
            self.assertEqual({k: v for k, v in b["opt"].items() if k not in ("lr", "batch_size", "train_epochs")},
                             {k: v for k, v in c["opt"].items() if k != "train_epochs"})                       # B = C + {lr, B}
            self.assertEqual({k: v for k, v in a.items() if k != "net"}["opt"].keys(), b["opt"].keys())      # A = B + widths
            self.assertEqual({k: v for k, v in a["opt"].items() if k != "train_epochs"},
                             {k: v for k, v in b["opt"].items() if k != "train_epochs"})

    def test_C_T_tur1_H05_hl10_ile(self):
        """Sürüklenme H05_hl10 satırı tur 1 H05_hl10 komutuyla BİT-AYNI; C@T komutu ondan yalnız hyp'e eklenen train_epochs (kart §1a:
        ortak doldurucu 9.834 ep, 423 adım; tur 1 9.9 ep, 426 adım) ile ayrışır."""
        t1 = U.k4_satir(U.kollar(self.tablo)[0], "H05_hl10", 900, 3, "x")["komut"]
        sur = next(j for j in self.Q if j["varyant"] == "H05_hl10_surukleme")
        self.assertEqual(sur["komut"], t1)
        dosya = WS / "kuyruk" / "k4-tur1-v2.jsonl"
        if dosya.exists():
            gercek = next(j for j in KQ.oku_kuyruk(dosya) if j["varyant"] == "H05_hl10" and j["seed"] == "900")
            self.assertEqual(sur["komut"], gercek["komut"]); self.assertEqual(sur["kural"], gercek["kural"])
        dosya2 = WS / "kuyruk" / "k4-tur2-v2.jsonl"
        if dosya2.exists():
            g2 = next(j for j in KQ.oku_kuyruk(dosya2) if j["varyant"] == "H05_hl10_surukleme")
            self.assertEqual(sur["komut"], g2["komut"])
        b0 = next(j for j in self.Q if j["varyant"] == "B0_ab94_surukleme")
        self.assertEqual(b0["komut"], U.k4_satir(U.kollar(self.tablo)[0], U.EBEVEYN, 900, 3, "x")["komut"])
        for j in [x for x in self.D + self.Q if x["varyant"].startswith("H11_C_g1")]:
            h = hyp_of(j)
            self.assertEqual({"opt": {k: v for k, v in h["opt"].items() if k != "train_epochs"}}, {"opt": {"head_lr_mult": 10.0}})
            self.assertEqual(j["adim_beklenen"], 423)
            k = list(j["komut"]); k[k.index("--seed") + 1] = "900"
            k[k.index("--hyp-json") + 1] = t1[t1.index("--hyp-json") + 1]
            self.assertEqual(k, t1)
            self.assertEqual(j["kural"], sur["kural"])

    def test_min_adim_s6(self):
        for j in self.D + self.Q:
            kur = json.loads(j["kural"])
            B = hyp_of(j).get("opt", {}).get("batch_size", 1024)
            muaf = j["adim_beklenen"] < 3 * (45000 // B)
            self.assertEqual(muaf, j["varyant"].replace("_duman", "") == "H11_A_g05", j["varyant"])
            self.assertEqual("min_adim_muaf" in j, muaf)
            bek = {"nan_kes": True, "min_adim": 3 * (45000 // B), "alt_sinir": {"val_acc": 0.05}, "sabit_sn": 600}
            if muaf:                                                     # Ş6 (R): min_adim anahtarı YAZILMAZ
                del bek["min_adim"]
            self.assertEqual(kur, bek)

    def test_ek_yuk_ve_butce(self):
        for j in self.Q:
            hc = U.h11_coz(j["varyant"])
            if hc:
                E = hyp_of(j)["opt"]["train_epochs"]
                self.assertAlmostEqual(j["ek_yuk_tahmin_sn"], 30 + (2.04 if hc[0] == "A" else 0.75) * E, places=2)
        oz = U.tur4(cikti_dir=gecici("test_k4t4oz_") / "kuyruk", kok=gecici("test_k4t4bos_"), kuru=True)
        q = oz["kuyruklar"]["k4-tur4"]
        self.assertEqual(q["n_dev"], 135)
        self.assertAlmostEqual(q["asama"]["3"]["duvar_gpu_sa"], 3.76, delta=0.02)                          # H11 bütçe satırı
        od = U.tur4_duman(cikti_dir=gecici("test_k4t4oz_") / "kuyruk", kuru=True)["kuyruklar"]["k4-tur4-duman"]
        self.assertAlmostEqual(q["asama"]["2"]["duvar_gpu_sa"] + od["duvar_gpu_sa"], 0.24, delta=0.02)      # N_dev dışı
        aday = {}
        for j in self.asama(3):
            aday.setdefault(j["aday"], 0.0)
            aday[j["aday"]] += j["beklenen_egitim_sn"] + j["ek_yuk_tahmin_sn"]
        for h, sa in (("C", 1.247), ("B", 1.256), ("A", 1.261)):
            self.assertAlmostEqual(aday[h] / 3600, sa, delta=0.01, msg=h)

    def test_dus(self):
        Q = U.q_tur4(self.tablo, ("A",))
        self.assertEqual(Counter(int(j["asama"]) for j in Q), Counter({2: 4, 3: 90}))
        self.assertNotIn("A", {j.get("aday") for j in Q})
        Q = U.q_tur4(self.tablo, ("A", "B"))
        self.assertEqual([j["varyant"] for j in self.asama(2, Q)], ["B0_ab94_surukleme", "H05_hl10_surukleme"])
        for bad in (("D",), ("C", "B", "A"), ("H04",)):
            with self.assertRaises(K3.Ret):
                U.q_tur4(self.tablo, bad)

    def test_doldurucu_reddi_DURUR(self):
        """Ş6: butce_doldurucu reddederse üretici DURUR (Ret → CLI rc=2); muafiyet dışı min_adim ihlali de DURUR."""
        orj = U.BD.epoch_doldur

        def red(T, *a, **k):  # noqa: E306
            if T < 30:
                raise U.BD.ButceHatasi(f"bütçe yetersiz: T={T}")
            return orj(T, *a, **k)
        U.BD.epoch_doldur = red
        self.assertIs(U.R.BD, U.BD)
        try:
            with self.assertRaises(K3.Ret):
                U.q_tur4_duman(self.tablo)
            self.assertEqual(U.main(["tur4-duman", "--kuru"]), 2)
            self.assertEqual(U.main(["tur4", "--kuru"]), 2)
        finally:
            U.BD.epoch_doldur = orj
        eski = U.MIN_ADIM_MUAF
        U.MIN_ADIM_MUAF = ()
        try:
            with self.assertRaises(K3.Ret):
                U.kollar4(self.tablo)
        finally:
            U.MIN_ADIM_MUAF = eski

        class GeriCek:
            def __getattr__(s, ad):
                return getattr(self.tablo, ad)

            def geri_cekil(s, veri, w, B):
                return (1.5, B, "geri çekilme (1)") if w == 2.0 else (w, B, None)
        with self.assertRaises(K3.Ret):
            U.kollar4(GeriCek())

    def test_uygunluk_tablosu_karttaki_ile(self):
        u = json.loads((WS / "sonuclar" / "kalibrasyon" / "hucre_uygunluk.json").read_text(encoding="utf-8"))
        for w, B in ((1.0, 1024), (1.0, 512), (2.0, 512)):
            self.assertTrue(U.BD.uygun_mu(u, "cifar100", w, B)); self.assertTrue(self.tablo.uygun("cifar100", w, B))
        self.assertTrue(self.tablo.sha256())


class T4_C_Beklenti(T4_Ortak):
    def test_kurallar_kaynak_varyant_min(self):
        for B, Q in ((self.BD_, self.D), (self.B, self.Q)):
            for k, a in B["asama"].items():
                vs = {j["varyant"] for j in self.asama(int(k), Q)}
                self.assertTrue(vs, k)
                for r in a["kurallar"]:
                    if r["tur"] in ("aralik", "tavan", "ikincil_aralik"):
                        self.assertIn("kaynak", r)
                    if r.get("varyant"):
                        self.assertIn(r["varyant"], vs)
                    if r["tur"] == "min_kosum":
                        self.assertEqual(r["n"], len(vs and self.asama(int(k), Q)))
        self.assertEqual(set(self.BD_["asama"]), {"1"}); self.assertEqual(set(self.B["asama"]), {"2", "3"})

    def test_esikler(self):
        r2 = {(r["tur"], r.get("varyant"), r.get("metrik"), r.get("ust")): r for r in self.B["asama"]["2"]["kurallar"]}
        x = {(t, v, m): r for (t, v, m, _), r in r2.items()}
        s = x[("aralik", "B0_ab94_surukleme", None)]; self.assertEqual((s["alt"], s["ust"]), (0.677, 0.707))
        s = x[("aralik", "H05_hl10_surukleme", None)]; self.assertEqual((s["alt"], s["ust"]), (0.706, 0.736))
        self.assertIn(("aralik", "H11_B_g1", None, 0.748), r2)                                            # TUR4-PLAN §1
        self.assertEqual(r2[("aralik", "H11_B_g1", None, 0.748)]["alt"], 0.0)
        self.assertIn(("aralik", "H11_B_g1", None, 1.0), r2)
        self.assertEqual(r2[("aralik", "H11_B_g1", None, 1.0)]["alt"], round(0.694 + 0.020 - 0.0071, 4))
        self.assertIn(("aralik", "H11_A_g1", None, round(0.694 + 0.27 * 0.3048, 4)), r2)
        self.assertFalse(any(r["tur"] == "yon_vs" for r in self.B["asama"]["2"]["kurallar"]))
        t = x[("ikincil_aralik", None, "egitim_sure_sn")]
        self.assertEqual((t["alt"], t["ust"]), (round(0.95 * 52.42, 3), round(1.05 * 52.42, 3)))
        for st in (self.BD_["asama"]["1"], self.B["asama"]["2"], self.B["asama"]["3"]):
            k = st["kurallar"]
            self.assertIn(0.793, [r["ust"] for r in k if r["tur"] == "ikincil_aralik" and r["metrik"] == "val_acc"])
            self.assertIn(0.816, [r["ust"] for r in k if r["tur"] == "aralik" and not r.get("varyant")])
            self.assertIn(0.793, [r["ust"] for r in k if r["tur"] == "aralik" and not r.get("varyant")])
            self.assertIn("kollar_farkli", [r["tur"] for r in k])
        r3 = {r.get("varyant"): r for r in self.B["asama"]["3"]["kurallar"] if r["tur"] == "aralik" and r.get("varyant")}
        self.assertEqual(len(r3), 9)
        for ad, bek in (("H11_C_g1", 3.6), ("H11_B_g1", 5.4), ("H11_A_g1", 8.2), ("H11_C_g05", 4.6), ("H11_B_g2", 4.9), ("H11_A_g05", 10.4)):
            v = U.H11_VEKIL[U.h11_coz(ad)[1]][0]
            self.assertAlmostEqual(100 * (r3[ad]["ust"] - v), bek, delta=0.06, msg=ad)                    # kart pp eşikleri
        self.assertFalse(any(r["tur"] == "ikincil_aralik" and r["metrik"] == "egitim_sure_sn" and r["ust"] < 600
                             for r in self.B["asama"]["3"]["kurallar"] + self.BD_["asama"]["1"]["kurallar"]), "karışık G: mekanik süre")
        sd = self.B["_sure_denetimi"]["varyant"]
        for g, G in U.G4:
            for h in "CBA":
                self.assertEqual(sd[U.h11_ad(h, g)]["beklenen_sn"], G)
        self.assertAlmostEqual(self.B["_R"]["aday"]["B"]["psi"]["m_etkin_carpan"], 20.0, places=9)
        self.assertFalse(self.B["_R"]["aday"]["B"]["psi"]["koruma_bagladi"])
        self.assertIsNone(self.B["_R"]["aday"]["A"]["hucre"]["g05"]["min_adim"])

    def test_dus_beklentisi(self):
        b = U.beklenti_tur4(self.tablo, ("A",))
        self.assertFalse(any("H11_A" in str(r.get("varyant")) for st in b["asama"].values() for r in st["kurallar"]))
        self.assertEqual([r["n"] for r in b["asama"]["3"]["kurallar"] if r["tur"] == "min_kosum"], [90])


class T4_D_Kapi(T4_Ortak):
    @staticmethod
    def normal(j):
        v = j["varyant"].replace("_duman", "")
        base = {"B0_ab94_surukleme": 0.690, "H05_hl10_surukleme": 0.720}.get(v)
        if base is None:
            h, g = U.h11_coz(v)
            base = {"C": 0.720, "B": 0.726, "A": 0.700}[h] - {"g05": 0.07, "g1": 0.0, "g2": -0.025}[g]
        return base + 0.001 * (int(j["seed"]) % 7)

    def kur(self, kuyruk, Q, asama, deger, sure=None, bek=None):
        kok = gecici("test_k4t4kapi_")
        self.addCleanup(shutil.rmtree, kok, True)
        for i, j in enumerate(self.asama(asama, Q)):
            sahte_kosum(kok, j, kuyruk, deger(j), (sure or {}).get(j["varyant"]), i=i)
        return kapi(kok, kuyruk, asama, bek or self.kd / f"{kuyruk}.beklenti.json")

    def test_duman(self):
        rc, out = self.kur("k4-tur4-duman", self.D, 1, self.normal)
        self.assertIn(rc, (0, 1), out)
        rc, out = self.kur("k4-tur4-duman", self.D, 1, lambda j: 0.70)                                     # plasebo (hepsi aynı)
        self.assertEqual(rc, 2); self.assertIn("plasebo", out)
        rc, _ = self.kur("k4-tur4-duman", self.D, 1, lambda j: 0.80 if "A_g1" in j["varyant"] else self.normal(j))
        self.assertEqual(rc, 2)                                                                            # ≥ 0.793 İNCELE

    def test_onucus(self):
        rc, out = self.kur("k4-tur4", self.Q, 2, self.normal)
        self.assertIn(rc, (0, 1), out)
        for bozuk in ({"B0_ab94_surukleme": 0.676}, {"H05_hl10_surukleme": 0.738}, {"H11_B_g1": 0.750}, {"H11_B_g1": 0.700},
                      {"H11_A_g1": 0.780}):
            rc, out = self.kur("k4-tur4", self.Q, 2, lambda j: bozuk.get(j["varyant"], self.normal(j)))
            self.assertEqual(rc, 2, (bozuk, out))
        rc, _ = self.kur("k4-tur4", self.Q, 2, self.normal, sure={"H11_A_g1": 20.7})                        # genişlik yutuldu (P)
        self.assertEqual(rc, 2)
        rc, _ = self.kur("k4-tur4", self.Q, 2, self.normal, sure={"H11_B_g1": 55.2})                        # süre G +%5.3
        self.assertEqual(rc, 2)
        rc, out = self.kur("k4-tur4", self.Q, 2, lambda j: 0.71 if j["varyant"] in ("H11_A_g1", "H11_B_g1") and j["seed"] == "900"
                           else self.normal(j))
        self.assertIn(rc, (0, 1, 2))
        rc, out = self.kur("k4-tur4", self.Q, 2, lambda j: self.normal({"varyant": "H11_B_g1", "seed": j["seed"]})
                           if j["varyant"] == "H11_A_g1" else self.normal(j))                              # A = B bit-aynı
        self.assertEqual(rc, 2); self.assertIn("plasebo", out)

    def test_tam(self):
        rc, out = self.kur("k4-tur4", self.Q, 3, self.normal)
        self.assertIn(rc, (0, 1), out)
        rc, _ = self.kur("k4-tur4", self.Q, 3, lambda j: self.normal(j) + (0.05 if j["varyant"] == "H11_C_g1" else 0))
        self.assertEqual(rc, 2)                                                                            # C@T +5 pp > 3.6 tavan


class T4_E_NDevVeAkis(T4_Ortak):
    def test_n_dev(self):
        kok = gecici("test_k4t4ndev_")
        self.addCleanup(shutil.rmtree, kok, True)
        i = 0
        for q, Q in (("k4-tur4-duman", self.D), ("k4-tur4", self.Q)):
            for j in Q:
                sahte_kosum(kok, j, q, 0.72, i=i); i += 1
        r = ND.say(kok, "2026-10-19T00:00:00")
        self.assertEqual(r["n_dev"], 135)
        self.assertEqual(r["dislanan_sayi"], {"onucus_seed": 4 + 6})

    def duman(self, ozel=None):
        kok = gecici("test_k4t4dum_")
        self.addCleanup(shutil.rmtree, kok, True)
        for i, j in enumerate(self.D):
            kw = dict((ozel or {}).get(j["varyant"], {}))
            val = kw.pop("val", 0.70)
            sahte_kosum(kok, j, "k4-tur4-duman", val, i=i, **kw)
        return kok

    def test_duman_degerlendir(self):
        self.assertIsNone(U.duman4_degerlendir(gecici("test_k4t4bos_")))
        dd = U.duman4_degerlendir(self.duman())
        self.assertEqual((dd["dus"], dd["hata"], dd["eksik"]), ([], [], []))
        dd = U.duman4_degerlendir(self.duman({"H11_B_g1_duman": {"rc": 95, "neden": "kayip=nan (NaN/Inf) — ıraksama"}}))
        self.assertEqual((dd["dus"], dd["hata"]), (["B"], []))
        dd = U.duman4_degerlendir(self.duman({"H11_A_g05_duman": {"val": 0.011}}))                       # rc=0, val < 0.02 → ıraksama
        self.assertEqual(dd["dus"], ["A"])
        for oz in ({"H11_A_g05_duman": {"sure": 28.0}}, {"H11_C_g1_duman": {"sure": 49.5}}, {"H11_A_g1_duman": {"rc": 98}}):
            k = self.duman(oz)
            dd = U.duman4_degerlendir(k)
            self.assertTrue(dd["hata"], (oz, dd))
            with self.assertRaises(K3.Ret):
                U.tur4(cikti_dir=k / "kuyruk", kok=k, kuru=True)
        k = self.duman({"H11_A_g05_duman": {"sure": 27.4}})                                                # +%4.5: bant içi
        self.assertEqual(U.duman4_degerlendir(k)["hata"], [])

    def test_tur4_otomatik_dus(self):
        kok = self.duman({"H11_A_g1_duman": {"rc": 95, "neden": "adım 300: val_acc=0.01 < alt sınır 0.05"}})
        oz = U.tur4(cikti_dir=kok / "kuyruk", kok=kok)
        self.assertEqual(oz["dus"], ["A"])
        Q = KQ.oku_kuyruk(kok / "kuyruk" / "k4-tur4.jsonl")
        self.assertEqual(len(Q), 4 + 90); self.assertFalse(any("H11_A" in j["varyant"] for j in Q))
        with self.assertRaises(K3.Ret):
            U.tur4(dus=[], cikti_dir=kok / "kuyruk", kok=kok, kuru=True, ad="k4-tur4-x")
        self.assertEqual(U.main(["tur4", "--kuru", "--dus", "x"]), 2)

    def test_tur4_devam(self):
        kok = self.duman()
        i = 100
        for j in self.asama(2):
            sahte_kosum(kok, j, "k4-tur4", self.normal_(j), i=i); i += 1
        a3 = self.asama(3)
        for j in a3[:20]:
            sahte_kosum(kok, j, "k4-tur4", self.normal_(j), i=i); i += 1
        ilk_A = next(n for n, j in enumerate(a3) if j["aday"] == "A")
        self.assertLess(ilk_A, 20)
        # 21. satır: A ıraksadı (rc=95) → kuyruk --ilk-hatada-dur ile durdu
        bozuk = next(j for j in a3[20:] if j["aday"] == "A")
        sahte_kosum(kok, bozuk, "k4-tur4", 0.01, rc=95, neden="kayip=nan (NaN/Inf) — ıraksama", i=i); i += 1
        b_hata = next(j for j in a3[20:] if j["aday"] == "B")
        sahte_kosum(kok, b_hata, "k4-tur4", 0.70, rc=98, i=i); i += 1
        oz = U.tur4_devam(cikti_dir=kok / "kuyruk", kok=kok)
        self.assertEqual(oz["dus"], ["A"])
        Q = KQ.oku_kuyruk(kok / "kuyruk" / "k4-tur4-v2.jsonl")
        bitti = {(j["varyant"], j["seed"]) for j in a3[:20]}
        bek = [j for j in a3 if j["aday"] != "A" and (j["varyant"], j["seed"]) not in bitti]
        self.assertEqual([(j["varyant"], j["seed"]) for j in Q], [(j["varyant"], j["seed"]) for j in bek])
        self.assertIn((b_hata["varyant"], b_hata["seed"]), {(j["varyant"], j["seed"]) for j in Q})       # rc=98 → tekrar
        self.assertEqual(oz["tekrar"], [f"{b_hata['varyant']}/s{b_hata['seed']}"])
        self.assertEqual(oz["kuyruklar"]["k4-tur4-v2"]["n_dev"], len(bek))
        b = json.loads((kok / "kuyruk" / "k4-tur4-v2.beklenti.json").read_text(encoding="utf-8"))
        self.assertEqual([r["n"] for r in b["asama"]["3"]["kurallar"] if r["tur"] == "min_kosum"], [len(bek)])
        # ön-uçuş eksikse devam üretilmez
        kok2 = self.duman()
        sahte_kosum(kok2, self.asama(2)[0], "k4-tur4", 0.69, i=500)
        with self.assertRaises(K3.Ret):
            U.tur4_devam(cikti_dir=kok2 / "kuyruk", kok=kok2, kuru=True)

    def normal_(self, j):
        return T4_D_Kapi.normal(j)

    def test_tur4_sure(self):
        kok = self.duman({"H11_A_g05_duman": {"sure": 28.0}})
        sahte_kosum(kok, self.asama(2)[0], "k4-tur4", 0.69, sure=52.0, i=600)
        r = {x["varyant"]: x for x in U.tur4_sure(kok)}
        self.assertFalse(r["H11_A_g05_duman"]["gecerli"]); self.assertEqual(r["H11_A_g05_duman"]["G"], 26.21)
        self.assertTrue(r["H11_C_g1_duman"]["gecerli"])
        self.assertTrue(r["B0_ab94_surukleme"]["gecerli"]); self.assertEqual(r["B0_ab94_surukleme"]["G"], 52.42)


class T4_F_HypDosyalari(T4_Ortak):
    def test_hyp_yaz_ve_koruma(self):
        h = gecici("test_k4t4hyp_")
        self.addCleanup(shutil.rmtree, h, True)
        d = U.tur4_hyp_yaz(h / "hyp", kuru=True)
        self.assertFalse((h / "hyp").exists()); self.assertEqual(set(d.values()), {"yeni"}); self.assertEqual(len(d), 9)
        U.tur4_hyp_yaz(h / "hyp")
        self.assertEqual(set(U.tur4_hyp_yaz(h / "hyp").values()), {"degismedi"})
        for j in self.asama(3)[:9]:
            self.assertEqual(json.loads((h / "hyp" / f"{j['varyant']}.json").read_text(encoding="utf-8")), hyp_of(j))
        (h / "hyp" / "H11_B_g1.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(K3.Ret):
            U.tur4_hyp_yaz(h / "hyp")

    def test_yazim_koruma(self):
        kd = self.kok / "kuyruk"
        oz = U.tur4(cikti_dir=kd, kok=self.kok)
        self.assertEqual((oz["kuyruklar"]["k4-tur4"]["durum"], oz["kuyruklar"]["k4-tur4"]["beklenti_durum"]), ("degismedi", "degismedi"))
        with self.assertRaises(K3.Ret):
            U.tur4(dus=["A"], cikti_dir=kd, kok=self.kok, kuru=True)                                       # içerik farklı, --uzerine-yaz yok


class T4_G_GercekDosyalar(unittest.TestCase):
    def test_ws_eslesir(self):
        kd = WS / "kuyruk"
        if not (kd / "k4-tur4-duman.jsonl").exists():
            self.skipTest("k4-tur4-duman yazılmamış")
        t = U.tablo_yukle()
        self.assertEqual((kd / "k4-tur4-duman.jsonl").read_text(encoding="utf-8"), K3.jsonl_metni(U.q_tur4_duman(t)))
        self.assertEqual(json.loads((kd / "k4-tur4-duman.beklenti.json").read_text(encoding="utf-8")), U.beklenti_tur4_duman(t))
        if (kd / "k4-tur4.jsonl").exists():
            self.assertEqual((kd / "k4-tur4.jsonl").read_text(encoding="utf-8"), K3.jsonl_metni(U.q_tur4(t)))
            self.assertEqual(json.loads((kd / "k4-tur4.beklenti.json").read_text(encoding="utf-8")), U.beklenti_tur4(t))
        for ad, metin in U.tur4_hyp_metinleri(t).items():
            y = U.H11_HYP_DIR / ad
            if y.exists():
                self.assertEqual(y.read_text(encoding="utf-8"), metin)


class Z_TorchYok(unittest.TestCase):
    def test_torch_import_edilmedi(self):
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)

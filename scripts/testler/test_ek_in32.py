# -*- coding: utf-8 -*-
"""test_ek_in32.py — EK (imagenet32_50 / imagenet32_200) sarmalayıcılarının GPU'suz testleri. Hiçbir test doğruluğu okunmaz/yazılmaz
(CPU koşumu yalnız val + --dogruluk-gizle; tahlil testi SENTETİK metriklerle sahte kökte). Son sınıf: mühürlü dosyalar ve mevcut kuyruk/
dosyaları değişmedi.
Koşturma (Git Bash, env.sh):  CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_ek_in32.py
"""
import hashlib
import math
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
TESTLER = Path(__file__).resolve().parent
SCRIPTS = TESTLER.parent
WS = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import ek_veri_kayit as EK  # noqa: E402

PY = str(WS / "env" / ".venv" / "Scripts" / "python.exe")


class _S(io.StringIO):
    """main()'ler sys.stdout.reconfigure çağırır (mühürlü r_hyp_uret dahil) → yakalama tamponunda etkisiz."""

    def reconfigure(self, **_):
        pass


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def muhur_satirlari():
    out = []
    for s in (WS / "sonuclar" / "muhur" / "MUHUR.txt").read_text(encoding="utf-8").splitlines():
        if s.strip() and not s.startswith("#"):
            h, y = s.split(None, 1)
            out.append((h, y.strip()))
    return out


BASLANGIC_KUYRUK = {p.name: sha(p) for p in (WS / "kuyruk").iterdir() if p.is_file()}
BASLANGIC_RUNS = len(list((WS / "runs").iterdir()))

SAHTE_HUCRE = [{"veri": None, "genislik_carpani": w, "batch_size": B, "uygun": True, "neden": [], "olcum": {"n": 2}}
               for w, B in ((1.0, 1024), (1.0, 512), (0.75, 512), (0.75, 1024))]


def sahte_kal_dir():
    d = Path(tempfile.mkdtemp(prefix="ek_kal_"))
    for v in EK.EK_VERILER:
        h = [dict(x, veri=v) for x in SAHTE_HUCRE]
        sabit = ([{"genislik_carpani": 1.0, "tta_level": 2, "n_deger": 2500, "t_sabit_sn": 0.5},
                  {"genislik_carpani": 0.75, "tta_level": 2, "n_deger": 2500, "t_sabit_sn": 0.4}] if v == "imagenet32_50" else
                 [{"genislik_carpani": 1.0, "tta_level": 2, "n_deger": 10000, "t_sabit_sn": 99.0}])   # mühürlüyü EZMEMELİ
        j = {"sema": "ek_kalibrasyon/1", "veri": v, "durum": "OLCULMUS", "KURU": True,
             "temel_kalibrasyon_sha256": EK.MUHURLU_KAL_SHA, "uygunluk": {"hucreler": h}, "sabit": sabit}
        (d / f"ek_{EK.EK_VERILER[v][0]}_kalibrasyon.json").write_text(json.dumps(j), encoding="utf-8")
    return d


class A_Kayit(unittest.TestCase):
    def test_boyutlar_veriden(self):
        self.assertEqual(EK.boyut("in32_50"), (50, 25000, 2500, 2500))
        self.assertEqual(EK.boyut("in32_100n500"), (100, 50000, 5000, 5000))
        self.assertEqual(EK.boyut("imagenet32_200"), (200, 100000, 10000, 10000))

    def test_kayit_eklenir_ezilmez(self):
        BD = EK.kaydet_doldurucu()
        R = EK.kaydet_r()
        K5 = EK.kaydet_k5()
        self.assertEqual(BD.VERI_BOYUT["imagenet32_50"], (25000, 2500))
        self.assertEqual(BD.VERI_BOYUT["imagenet32_100_n500"], (50000, 5000))
        self.assertEqual(BD.VERI_BOYUT["imagenet32_100"], (121689, 5000))          # mühürlü aynen
        self.assertEqual(R.VERI_TANIM["imagenet32_200"], (200, 500.0, 100000, 10000, "imagenet32_200"))
        self.assertEqual(R.VERI_TANIM["tinyimagenet32"], (200, 450.0, 90000, 10000, "tinyimagenet32"))
        self.assertEqual(K5.KISA_AD["imagenet32_50"], "in32_50")
        self.assertEqual(K5.ALT_SANS["imagenet32_200"], 0.02)
        self.assertTrue(K5.RAKIP_KOS.endswith("ek_rakip_kos.py"))
        EK.kaydet_k5()                                                            # idempotent
        with self.assertRaises(EK.EkHata):
            EK._ekle({"x": 1}, "x", 2, "deneme")


class B_UygunlukYamasi(unittest.TestCase):
    def setUp(self):
        self.eski = EK.KAL_DIR
        self.BD = EK.kaydet_doldurucu()
        self.tb = self.BD.KalibrasyonTablosu.yukle(EK.MUHURLU_KAL)

    def tearDown(self):
        EK.KAL_DIR = self.eski

    def test_ek_kal_yokken_hucre_uygun_degil(self):
        EK.KAL_DIR = Path(tempfile.mkdtemp())
        self.assertFalse(self.tb.uygun("imagenet32_50", 1.0, 1024))
        with self.assertRaises(self.BD.UygunlukHatasi):
            self.tb.geri_cekil("imagenet32_200", 1.0, 512)

    def test_muhurlu_hucreler_degismez(self):
        EK.KAL_DIR = sahte_kal_dir()
        for h in self.tb.veri["uygunluk"]["hucreler"]:
            self.assertEqual(self.tb.uygun(h["veri"], h["genislik_carpani"], h["batch_size"]), h["uygun"] is True)
        self.assertEqual(self.tb.geri_cekil("imagenet32_100", 1.0, 512)[:2], (0.75, 512))   # IN32-100 mühürlü geri çekilme

    def test_ek_kal_ile(self):
        EK.KAL_DIR = sahte_kal_dir()
        self.assertEqual(self.tb.geri_cekil("imagenet32_200", 1.0, 512), (1.0, 512, None))
        self.assertFalse(self.tb.uygun("imagenet32_200", 2.0, 512))                     # ölçülmemiş
        self.assertEqual(self.tb.t_sabit(1.0, 2, 2500), 0.5)                            # yalnız EK'te var
        self.assertAlmostEqual(self.tb.t_sabit(1.0, 2, 10000), 1.8618, places=4)        # mühürlü EZİLMEZ (EK 99.0)
        with self.assertRaises(self.BD.KalibrasyonHatasi):
            self.tb.t_sabit(1.5, 2, 2500)


class C_KalKuyrugu(unittest.TestCase):
    def test_satirlar(self):
        import ek_kalibrasyon as KAL
        for v, n in (("in32_50", 25000), ("in32_100n500", 50000), ("in32_200", 100000)):
            s = KAL.satirlar(v)
            self.assertEqual(len(s), 8)
            self.assertEqual([j["asama"] for j in s], [1, 2, 2, 2, 3, 3, 3, 3])
            for j in s:
                k = j["komut"]
                self.assertTrue(k[1].endswith("scripts/ek_rakip_kos.py"))
                self.assertIn("--dogruluk-gizle", k)
                self.assertEqual(k[k.index("--bolum") + 1], "val")
                self.assertEqual(k[k.index("--veri") + 1], EK.veri_adi(v))
                self.assertTrue(j["varyant"].startswith(f"EKKAL_{v}_"))
                kur = json.loads(j["kural"])
                self.assertTrue(kur["nan_kes"])
                B = json.loads(k[k.index("--hyp-json") + 1])["opt"]["batch_size"]
                self.assertEqual(kur["min_adim"], 3 * (n // B))
            b = KAL.beklenti(v, s)
            self.assertNotIn("test_", json.dumps(b))
            self.assertNotIn("val_acc", json.dumps(b))

    def test_yazilan_kuyruk_ile_ayni(self):
        import ek_kalibrasyon as KAL
        oz = KAL.kuyruk_yaz(["in32_50", "in32_100n500", "in32_200"], WS / "kuyruk", kuru=True)
        self.assertEqual(len(oz), 3)
        for o in oz.values():
            self.assertEqual((o["durum"], o["beklenti_durum"]), ("degismedi", "degismedi"))


class D_EkRakipKos(unittest.TestCase):
    def kos(self, args):
        r = subprocess.run([PY, str(SCRIPTS / "ek_rakip_kos.py"), *args], capture_output=True, text=True, encoding="utf-8",
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUTF8="1"))
        return r

    def test_muhursuz_red(self):
        t = tempfile.mkdtemp()
        r = self.kos(["--ek-muhur", str(Path(t) / "yok.json"), "--betik", "airbench94", "--veri", "imagenet32_50", "--bolum", "val",
                      "--seed", "0", "--cihaz", "cpu", "--cikti", t])
        self.assertEqual(r.returncode, 2)
        self.assertIn("EK MÜHÜR", r.stderr)
        self.assertFalse((Path(t) / "metrics.json").exists())

    def test_ana_veri_red(self):
        t = tempfile.mkdtemp()
        r = self.kos(["--betik", "airbench94", "--veri", "cifar100", "--bolum", "val", "--seed", "0", "--cihaz", "cpu", "--cikti", t])
        self.assertEqual(r.returncode, 2)

    def test_bozuk_muhur_red(self):
        t = Path(tempfile.mkdtemp())
        (t / "m.json").write_text(json.dumps({"durum": "MUHURLENDI", "dosyalar": [
            {"yol": "scripts/ek_veri_kayit.py", "sha256": "0" * 64, "bayt": None}]}), encoding="utf-8")
        r = self.kos(["--ek-muhur", str(t / "m.json"), "--betik", "airbench94", "--veri", "imagenet32_50", "--bolum", "val",
                      "--seed", "0", "--cihaz", "cpu", "--cikti", str(t)])
        self.assertEqual(r.returncode, 2)

    def test_cpu_val_gizli_mini_kosum(self):
        """Küçük gerçek alt küme (sınıf başına 12; --veri-kok/--split-json), CPU, --dogruluk-gizle: kayıt + köprü uçtan uca;
        doğruluk HİÇBİR çıktıda yok. (Tam veri CPU'da çok yavaş — 500 s'de bitmedi.)"""
        import numpy as np
        import torch
        t = Path(tempfile.mkdtemp())
        kok = t / "veri" / "imagenet32_50"
        kok.mkdir(parents=True)
        tr = torch.load(WS / "data" / "hazir" / "imagenet32_50" / "train.pt", weights_only=False)
        lb = tr["labels"].numpy()
        sec = np.sort(np.concatenate([np.flatnonzero(lb == c)[:12] for c in range(50)]))
        torch.save({"images": tr["images"][sec], "labels": tr["labels"][sec], "classes": tr["classes"]}, kok / "train.pt")
        lb2 = lb[sec]
        va = [int(i) for c in range(50) for i in np.flatnonzero(lb2 == c)[:2]]
        tr_i = sorted(set(range(len(sec))) - set(va))
        (t / "split.json").write_text(json.dumps({"seed": 0, "n_val": len(va), "train_idx": tr_i, "val_idx": sorted(va)}))
        (t / "m.json").write_text(json.dumps({"durum": "MUHURLENDI", "dosyalar": [
            {"yol": "scripts/ek_veri_kayit.py", "sha256": sha(SCRIPTS / "ek_veri_kayit.py"), "bayt": None}]}), encoding="utf-8")
        hyp = json.dumps({"opt": {"train_epochs": 2, "batch_size": 64}, "net": {"tta_level": 0}})
        r = self.kos(["--ek-muhur", str(t / "m.json"), "--betik", "airbench94", "--veri", "imagenet32_50", "--bolum", "val", "--seed", "0",
                      "--cihaz", "cpu", "--norm", "kaynak", "--hyp-json", hyp, "--dogruluk-gizle", "--veri-kok", str(t / "veri"),
                      "--split-json", str(t / "split.json"), "--cikti", str(t / "run")])
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        m = json.loads((t / "run" / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual((m["num_classes"], m["n_egitim"], m["n_deger"]), (50, 500, 100))
        self.assertTrue(m["dogruluk_gizli"])
        self.assertFalse([k for k in m if "acc" in k])
        meta = json.loads((t / "run" / "meta.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["argv"][0].endswith("ek_rakip_kos.py"))
        self.assertEqual(meta["veri"]["veri"], "imagenet32_50")
        self.assertNotIn("_acc=0", r.stdout)
        shutil.rmtree(t, ignore_errors=True)


class E_R(unittest.TestCase):
    def setUp(self):
        self.eski = EK.KAL_DIR
        EK.KAL_DIR = sahte_kal_dir()
        self.R = EK.kaydet_r()

    def tearDown(self):
        EK.KAL_DIR = self.eski

    def test_psi_ve_phi(self):
        r50 = self.R.r_hyp("imagenet32_50", "B", T=72.8)
        self.assertAlmostEqual(r50["psi"]["m"], 5.0)
        self.assertAlmostEqual(r50["psi"]["lr"], 18.66847, places=4)
        self.assertEqual(r50["uygunluk"]["etkin"], {"genislik_carpani": 1.0, "batch_size": 512})
        self.assertEqual(r50["phi"]["t_sabit_sn"], 0.5)
        self.assertEqual(r50["uyarilar"], [])
        r100 = self.R.r_hyp("imagenet32_100_n500", "B", T=58.9)
        self.assertEqual((r100["psi"]["m"], r100["psi"]["lr"]), (10.0, 23.0))
        self.assertEqual(r100["uygunluk"]["etkin"], {"genislik_carpani": 1.0, "batch_size": 512})   # tam IN32-100'deki 0.75 YOK
        self.assertAlmostEqual(r100["phi"]["t_sabit_sn"], 0.953, places=3)
        self.assertEqual(r100["phi"]["adim_per_epoch"], 97)
        r200 = self.R.r_hyp("imagenet32_200", "B", T=118.8)
        rt = self.R.r_hyp("tinyimagenet32", "B", T=118.8)
        self.assertEqual(r200["psi"], rt["psi"])                                        # aynı K → aynı Ψ
        self.assertEqual(r200["phi"]["adim_per_epoch"], 195)
        self.assertAlmostEqual(r200["phi"]["t_sabit_sn"], 1.8618, places=4)

    def test_cli_ek_r_hyp(self):
        import ek_r_hyp_uret as ER
        o = _S()
        with redirect_stdout(o):
            rc = ER.main(["uret", "--veri", "in32_200", "--aday", "B", "--yalniz-hyp"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(o.getvalue())["opt"]["batch_size"], 512)


class F_K5KuruTest(unittest.TestCase):
    def setUp(self):
        self.eski = EK.KAL_DIR
        EK.KAL_DIR = sahte_kal_dir()
        self.out = Path(tempfile.mkdtemp(prefix="ek_k5_"))

    def tearDown(self):
        EK.KAL_DIR = self.eski
        shutil.rmtree(self.out, ignore_errors=True)

    def uret(self, *a):
        import ek_k5_kuyruk_uret as EKK
        o, e = _S(), _S()
        with redirect_stdout(o), redirect_stderr(e):
            rc = EKK.main(list(a))
        return rc, o.getvalue(), e.getvalue()

    def oku(self, ad):
        s = [json.loads(x) for x in (self.out / f"{ad}.jsonl").read_text(encoding="utf-8").splitlines()]
        b = json.loads((self.out / f"{ad}.beklenti.json").read_text(encoding="utf-8"))
        return s, b

    def test_b0_ve_hedef(self):
        for v, T in (("in32_50", 29.5), ("in32_100n500", 58.9), ("in32_200", 118.8)):
            k = v.replace("_", "-")
            rc, o, e = self.uret("hedef-b0", "--veri", v, "--kuru-test", "--cikti-dir", str(self.out))
            self.assertEqual(rc, 0, e)
            s, b = self.oku(f"ek-{k}-b0")
            self.assertEqual([int(j["seed"]) for j in s], list(range(2000, 2005)))
            rc, o, e = self.uret("hedef", "--veri", v, "--kuru-test", "--cikti-dir", str(self.out), "--T-hedef-kuru", str(T))
            self.assertEqual(rc, 0, e)
            s, b = self.oku(f"ek-{k}")
            self.assertEqual(len(s), 115)
            kol = {}
            for j in s:
                kol.setdefault(j["k5_kol"], []).append(int(j["seed"]))
                c = j["komut"]
                self.assertTrue(c[1].endswith("ek_rakip_kos.py"))
                for bayrak in ("--konsol-maske", "--isinma-birak"):
                    self.assertIn(bayrak, c)
                self.assertEqual(c[c.index("--bolum") + 1], "test")
                self.assertEqual(c[c.index("--egitim-kumesi") + 1], "split")
                self.assertEqual(c[c.index("--veri") + 1], EK.veri_adi(v))
                self.assertEqual(json.loads(j["kural"]), {"nan_kes": False, "sabit_sn": 600})
                self.assertTrue(j["varyant"].startswith("KURU_"))
            self.assertEqual(sorted(kol["R"]), list(range(2000, 2040)))
            self.assertEqual(sorted(kol["B2akt"]), list(range(2000, 2040)))
            self.assertEqual(sorted(kol["B0"]), list(range(2005, 2040)))
            self.assertNotIn('"test_', json.dumps(b))
            r = next(j for j in s if j["k5_kol"] == "R")
            hyp = json.loads(r["komut"][r["komut"].index("--hyp-json") + 1])
            self.assertEqual(hyp["opt"]["batch_size"], 512)
            self.assertAlmostEqual(hyp["opt"]["head_lr_mult"], {"in32_50": 5.0, "in32_100n500": 10.0}.get(v, 40 * 11.5 / (11.5 * 20 ** math.log10(2))), places=6)

    def test_kuru_kuyruk_dizinine_yazamaz(self):
        rc, o, e = self.uret("hedef-b0", "--veri", "in32_50", "--kuru-test", "--cikti-dir", str(WS / "kuyruk"))
        self.assertEqual(rc, 2)

    def test_gercek_uretim_muhursuz_red(self):
        if EK.EK_MUHUR.exists():
            self.skipTest("EK mühür var")
        rc, o, e = self.uret("hedef-b0", "--veri", "in32_50", "--cikti-dir", str(self.out))
        self.assertEqual(rc, 2)
        self.assertIn("EK MÜHÜR", e)


class G_Tahlil(unittest.TestCase):
    def test_sentetik(self):
        import numpy as np
        import ek_tahlil_in32 as T
        kok = Path(tempfile.mkdtemp(prefix="ek_tahlil_"))
        for v in ("imagenet32_50", "imagenet32_100_n500", "imagenet32_200"):
            (kok / "data" / "hazir" / v).mkdir(parents=True)
            for f in ("hazirlama.json", "wnids.json"):
                shutil.copy2(WS / "data" / "hazir" / v / f, kok / "data" / "hazir" / v / f)
        rng = np.random.default_rng(1)
        i = 0
        for kisa, kuyruk in (("in32_50", "ek-in32-50"), ("in32_100n500", "ek-in32-100n500"), ("in32_200", "ek-in32-200")):
            for kol, kay in (("R", 0.004), ("B0", 0.0), ("B2_akt", 0.003)):
                for s in range(2000, 2040):
                    d = kok / "runs" / f"r{i:05d}"
                    i += 1
                    d.mkdir(parents=True)
                    (d / "config.json").write_text(json.dumps({"kuyruk": kuyruk + ("-b0" if kol == "B0" and s < 2005 else ""),
                                                               "varyant": f"{kol}_FINAL_{kisa}_T94h", "seed": s}))
                    (d / ".done").write_text(json.dumps({"rc": 0}))
                    (d / "metrics.json").write_text(json.dumps({"test_acc": 0.5 + kay + rng.normal(0, 0.003),
                                                                "alt_grup": {"sinif_0": 0.5, "sinif_1": 0.6}}))
        r = T.analiz(kok, B=500)
        self.assertEqual([x["id"] for x in r["birincil"]], ["H_E1", "H_E2", "H_E3", "H_E4", "H_E5", "H_E6"])
        self.assertIn("R-B0", r["betimsel"]["K_egilimi"])
        self.assertTrue(all(x["n"] == 40 for x in r["birincil"]))
        # bir seed eksik → DUR
        shutil.rmtree(kok / "runs" / "r00000")
        with self.assertRaises(T.Dur):
            T.analiz(kok, B=200)
        shutil.rmtree(kok, ignore_errors=True)


class H_Muhur(unittest.TestCase):
    def test_liste_ve_ana_muhur(self):
        import ek_muhur as M
        kay, eksik = M.kayitlar()
        self.assertEqual(eksik, [])
        self.assertEqual(M.ana_muhur_denetimi(), [])


class Z_MuhurluDosyalarDegismedi(unittest.TestCase):
    def test_muhur_txt(self):
        bozuk = [y for h, y in muhur_satirlari() if y != "hipotezler/ON-KAYIT-TASLAK.md" and sha(WS / y) != h]
        self.assertEqual(bozuk, [])

    def test_kuyruk_ve_runs(self):
        simdi = {p.name: sha(p) for p in (WS / "kuyruk").iterdir() if p.is_file()}
        degisen = [k for k, v in BASLANGIC_KUYRUK.items() if simdi.get(k) != v]
        self.assertEqual(degisen, [])
        # runs/'a EK test koşumu yazılmadı (şefin eşzamanlı kuyrukları sayıyı değiştirebilir → ad denetimi)
        self.assertEqual([p.name for p in (WS / "runs").iterdir() if "EKKAL" in p.name or "in32_50" in p.name
                          or "in32_200" in p.name or "in32_100n500" in p.name], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

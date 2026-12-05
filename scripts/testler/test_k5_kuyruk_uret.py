# -*- coding: utf-8 -*-
"""k5_kuyruk_uret.py — CPU testleri (GPU YOK, torch İÇE AKTARILMAZ; test kilidi AÇILMAZ; WS/kuyruk'a YAZILMAZ).

Koşturma (Git Bash, env.sh yüklü):  CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_k5_kuyruk_uret.py
Girdiler SAHTE (geçici dizinde): mühür (sahte / "gerçek-biçimli" doğru sha'lı), B2 dondurulmus.json × G. Satırlar SK/kuyruk.py'nin KENDİ
okuyucusuyla, komutlar rakip_kos.py / b1_kos.py'nin KENDİ ayrıştırıcılarıyla, kapılar SK/beklenti_kontrol.py'nin KENDİSİYLE sınanır.
  A mühür + kuru-test damgası + yazım korumaları      B satır/seed/aşama sayıları (C/B/A)        C komut sözleşmesi (test kipi)
  D değerler (R ≡ r_hyp_uret, B0 Φ_T, B2 ≡ hyp_kur, ablasyon tek-değişken, n_deger politikası)    E serpiştirme
  F hedef iki aşama + T_94^hedef (yalnız süre alanları)                                          G beklenti kapıları (sahte koşumlar)
  H test kilidi CANLI (köprü rc=3; kilit dosyası varsa atlanır)                                    I denetle (değer basmadan)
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
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from collections import Counter  # noqa: E402
from contextlib import redirect_stdout, redirect_stderr  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

TESTLER = Path(__file__).resolve().parent
WS = TESTLER.parents[1]
sys.path.insert(0, str(WS / "scripts"))
SK = Path(r"E:\yzmakaleuretimskill\.claude\skills\konudan-makale\scripts")

import k5_kuyruk_uret as U  # noqa: E402
import k3_kuyruk_uret as K3  # noqa: E402
import butce_doldurucu as BD  # noqa: E402
import r_hyp_uret as R  # noqa: E402
import b2_tpe as B  # noqa: E402
import rakip_kos as RK  # noqa: E402  (modül düzeyi yalnız stdlib)
import b1_kos as B1K  # noqa: E402  (modül düzeyi yalnız stdlib + rakip_kos)

_spec = importlib.util.spec_from_file_location("sk_kuyruk", SK / "kuyruk.py")
KQ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(KQ)

TMP_KOK = Path(r"E:\yzmakaleuretimskill\.tmp")
TB = R.tablo_yukle()
G = {"g05": 26.21, "g1": 52.42, "g2": 104.84}
SENTINEL = 0.123457          # sahte doğruluk; hedef kapı/denetim çıktılarında GÖRÜNMEMELİ


def gecici(onek="test_k5kuyruk_"):
    TMP_KOK.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=onek, dir=TMP_KOK))


def sahte_donmus(dizin, kip="sahte", eksik=(), p_ek=None):
    """b2_tpe dondurulmus.json biçiminde sahte donmuş konfigler (G başına farklı, uzayda)."""
    ps = {"g1": dict(B.B0, lr=20.0, head_lr_mult=12.0, batch_size=512, label_smoothing=0.25, cutout=4),
          "g05": dict(B.B0, lr=18.0, head_lr_mult=8.0, tta_level=1),
          "g2": dict(B.B0, genislik_carpani=1.5, tta_level=1, translate=3)}
    for g, p in ps.items():
        if g in eksik:
            continue
        p = dict(p, **(p_ek or {}))
        ep = BD.epoch_doldur(G[g], TB, p["genislik_carpani"], p["batch_size"], p["tta_level"], 45000, 5000, p["cutout"], veri="cifar100")
        j = {"calisma": f"c100_{g}", "kip": kip, "veri": "cifar100", "T": G[g], "konfig_ozet": f"SAHTE_{g}", "params": p,
             "hyp_json": B.hyp_kur(p, ep["epoch"]), "norm": p["norm"], "epoch": ep, "varyant_yolu": B.VARSAYILAN_VARYANT,
             "ayarlar": {"uzay_parametreleri": {"head_lr_m_yildiz": 10, "head_lr_m_max_test": 40, "hedef_genislet": None,
                                                "head_lr_ust": 40.0}}}
        (Path(dizin) / f"c100_{g}").mkdir(parents=True, exist_ok=True)
        (Path(dizin) / f"c100_{g}" / "dondurulmus.json").write_text(json.dumps(j), encoding="utf-8")
    return Path(dizin)


def sahte_muhur(yol, aday="B", gercek=False, **ek):
    j = {"durum": "MUHURLENDI" if gercek else "SAHTE", "aday": aday}
    if gercek:
        j.update(kalibrasyon_sha256=U.sha_dosya(U.KALIBRASYON), hucre_uygunluk_sha256=U.sha_dosya(U.UYGUNLUK))
    j.update(ek)
    Path(yol).write_text(json.dumps(j), encoding="utf-8")
    return Path(yol)


def ctx_of(muhur, aday="B", kuru=True):
    return U.muhur_oku(muhur, aday, kuru, tablo=TB)


def argv_of(j):
    k = j["komut"]
    assert Path(k[0]).name == "python.exe", k[:2]
    return k[1], k[2:]


def al(a, bayrak):
    return a[a.index(bayrak) + 1] if bayrak in a else None


def ast_hyp(yol):
    agac = ast.parse(Path(yol).read_text(encoding="utf-8"))
    dugum = next(n.value for n in agac.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "hyp")
    return eval(compile(ast.Expression(dugum), "hyp", "eval"), {"__builtins__": {}})


def sahte_kosum(kok, j, kuyruk, i, acc=0.70, sure=None, sure_gecerli=1, rc=0, ek_m=None):
    rid = f"20261026-{100000 + i:06d}_{j['varyant']}_s{j['seed']}"
    d = Path(kok) / "runs" / rid
    d.mkdir(parents=True)
    sure = j["beklenen_egitim_sn"] if sure is None else sure
    m = {"egitim_sure_sn": sure, "sure_gecerli": sure_gecerli, "test_acc": acc, "test_acc_notta": acc - 0.01, **(ek_m or {})}
    (d / "config.json").write_text(json.dumps({"run_id": rid, "varyant": j["varyant"], "seed": j["seed"], "kuyruk": kuyruk,
                                               "asama": j["asama"]}), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": rc, "sure_sn": sure + 40, "metrics": m}), encoding="utf-8")
    return d


def kapi(kok, kuyruk, asama, beklenti):
    r = subprocess.run([sys.executable, str(SK / "beklenti_kontrol.py"), "--kok", str(kok), "--kuyruk", kuyruk, "--asama", str(asama),
                        "--beklenti", str(beklenti)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout


def cli(*argv):
    r = subprocess.run([sys.executable, str(WS / "scripts" / "k5_kuyruk_uret.py"), *map(str, argv)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=str(WS))
    return r.returncode, r.stdout + r.stderr


class Ortak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok = gecici()
        cls.b2dir = sahte_donmus(cls.kok / "b2")
        cls.muhur = sahte_muhur(cls.kok / "MUHUR.json", "B")
        cls.Q, cls.ctx, cls.b2 = {}, {}, {}
        for aday in R.ADAYLAR:
            m = sahte_muhur(cls.kok / f"MUHUR_{aday}.json", aday)
            ctx = ctx_of(m, aday)
            b2 = U.b2_donmus_oku(cls.b2dir, ctx, TB)
            cls.ctx[aday], cls.b2[aday] = ctx, b2
            cls.Q[aday] = U.kur_cifar100(ctx, b2, TB)
        cls.H = {}
        for v in ("tinyimagenet32", "imagenet32_100"):
            cls.H[v] = {**U.kur_hedef_b0(cls.ctx["B"], v, TB), **U.kur_hedef(cls.ctx["B"], cls.b2["B"], v, 106.78 if v[0] == "t" else 143.23,
                                                                             TB)}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)

    def satirlar(self, aday="B", ad=U.AD_C100):
        return self.Q[aday][ad][0]


# ───────────────────────── A ─────────────────────────
class A_MuhurVeKuru(Ortak):
    def test_muhur_yok_rc2(self):
        rc, out = cli("cifar100", "--aday", "B", "--b2-donmus", self.b2dir, "--muhur", self.kok / "YOK.json")
        self.assertEqual(rc, 2, out)
        self.assertIn("MÜHÜR YOK", out)
        rc, out = cli("cifar100", "--aday", "B", "--b2-donmus", self.b2dir, "--muhur", self.kok / "YOK.json", "--kuru-test")
        self.assertEqual(rc, 2, out)

    def test_varsayilan_muhur_bugun_yok_rc2(self):
        """Bugün (mühür öncesi) varsayılan yol sonuclar/muhur/MUHUR.json yok → gerçek kip rc=2 (mühürsüz kuyruk üretilmez)."""
        if U.MUHUR.exists():
            self.skipTest("mühür artık var")
        rc, out = cli("cifar100", "--aday", "B", "--b2-donmus", self.b2dir)
        self.assertEqual(rc, 2, out)

    def test_sahte_muhur_gercek_kipte_rc2_kuru_testte_uyari(self):
        with self.assertRaises(U.Ret):
            ctx_of(self.muhur, "B", kuru=False)
        c = ctx_of(self.muhur, "B", kuru=True)
        self.assertTrue(c["kuru"])
        self.assertFalse(c["gercek"])
        self.assertTrue(any("MUHURLENDI" in u for u in c["uyarilar"]))

    def test_gercek_bicimli_muhur_sha_ve_aday(self):
        m = sahte_muhur(self.kok / "M_ok.json", "B", gercek=True)
        c = ctx_of(m, "B", kuru=False)
        self.assertTrue(c["gercek"])
        self.assertEqual(c["uyarilar"], [])
        with self.assertRaises(U.Ret):                               # aday mühürden farklı
            ctx_of(m, "A", kuru=False)
        m2 = sahte_muhur(self.kok / "M_sha.json", "B", gercek=True, kalibrasyon_sha256="0" * 64)
        with self.assertRaises(U.Ret):
            ctx_of(m2, "B", kuru=False)
        with self.assertRaises(U.Ret):                               # aday uyuşmazlığı kuru-test'te de RET
            ctx_of(m, "C", kuru=True)

    def test_muhur_r_json_tutarlilik(self):
        rj = self.kok / "R_cifar100_params.json"
        rj.write_text(json.dumps(R.r_hyp("cifar100", "B", None, tablo=TB)), encoding="utf-8")
        m = sahte_muhur(self.kok / "M_r.json", "B", gercek=True, r_json={"cifar100": {"yol": str(rj), "sha256": U.sha_dosya(rj)}})
        ctx_of(m, "B", kuru=False)
        bozuk = json.loads(rj.read_text(encoding="utf-8"))
        bozuk["psi"]["lr"] = 99.0
        rj2 = self.kok / "R_bozuk.json"
        rj2.write_text(json.dumps(bozuk), encoding="utf-8")
        m2 = sahte_muhur(self.kok / "M_r2.json", "B", gercek=True, r_json={"cifar100": {"yol": str(rj2)}})
        with self.assertRaises(U.Ret):
            ctx_of(m2, "B", kuru=False)

    def test_gercek_kipte_sahte_donmus_reddi(self):
        c = ctx_of(sahte_muhur(self.kok / "M_ok2.json", "B", gercek=True), "B", kuru=False)
        with self.assertRaises(B.Durdur):
            U.b2_donmus_oku(self.b2dir, c, TB)
        d2 = sahte_donmus(self.kok / "b2_gercek", kip="gercek")
        self.assertEqual(sorted(U.b2_donmus_oku(d2, c, TB)), ["g05", "g1", "g2"])

    def test_b2_eksik_G_ve_pay0_aktarim(self):
        d3 = sahte_donmus(self.kok / "b2_eksik", eksik=("g2",))
        with self.assertRaises(U.Ret):
            U.b2_donmus_oku(d3, self.ctx["B"], TB)
        c = ctx_of(sahte_muhur(self.kok / "M_akt.json", "B", b2_aktarim_G=[104.84]), "B")
        b = U.b2_donmus_oku(d3, c, TB)
        self.assertTrue(b["g2"]["aktarim"])
        self.assertEqual(b["g2"]["params"], b["g1"]["params"])
        with self.assertRaises(U.Ret):                               # T_94 donmuşu zorunlu
            U.b2_donmus_oku(sahte_donmus(self.kok / "b2_t94yok", eksik=("g1",)), c, TB)

    def test_kuru_damga_her_satirda(self):
        for aday in R.ADAYLAR:
            for ad, (sat, bek, _) in self.Q[aday].items():
                for j in sat:
                    self.assertTrue(j["varyant"].startswith("KURU_"), j["varyant"])
                    self.assertTrue(j["etiket"].startswith("[KURU]"))
                    self.assertIs(j["KURU"], True)
                self.assertTrue(bek["_aciklama"].startswith("KURU"))

    def test_kuru_test_kuyruk_altina_yazilmaz(self):
        sat = self.Q["B"]
        with self.assertRaises(U.Ret):
            U.yaz(sat, self.ctx["B"], U.KUYRUK_DIR / "k5_kuru_deneme", False, False, {})
        rc, out = cli("cifar100", "--aday", "B", "--b2-donmus", self.b2dir, "--muhur", self.muhur, "--kuru-test", "--cikti-dir",
                      WS / "kuyruk" / "x")
        self.assertEqual(rc, 2, out)
        self.assertFalse((WS / "kuyruk" / "x").exists())
        self.assertFalse(any(p.name.startswith("k5") for p in (WS / "kuyruk").iterdir()))

    def test_kuru_test_yazim_ve_korumalar(self):
        cd = self.kok / "cikti"
        oz = U.yaz(self.Q["B"], self.ctx["B"], cd, False, False, {})
        self.assertTrue(oz["yazildi"] and oz["KURU"])
        self.assertEqual(KQ.oku_kuyruk(cd / "k5-cifar100.jsonl"), self.satirlar())
        oz2 = U.yaz(self.Q["B"], self.ctx["B"], cd, False, False, {})
        self.assertEqual(oz2["kuyruklar"]["k5-cifar100"]["durum"], "degismedi")
        Q2 = U.kur_cifar100(self.ctx["B"], self.b2["B"], TB, betimsel_n=5)       # betimsel farklı → içerik farklı
        with self.assertRaises(K3.Ret):
            U.yaz(Q2, self.ctx["B"], cd, False, False, {})
        bek = json.loads((cd / "k5-cifar100.beklenti.json").read_text(encoding="utf-8"))
        self.assertIn("asama", bek)


# ───────────────────────── B ─────────────────────────
class B_Sayilar(Ortak):
    def test_kol_seed_kumeleri(self):
        n_abl = {"C": 0, "B": 3, "A": 4}
        for aday in R.ADAYLAR:
            sat = self.satirlar(aday)
            v = {}
            for j in sat:
                v.setdefault(j["varyant"].replace("KURU_", ""), []).append(int(j["seed"]))
            S, SU, SA = list(range(1000, 1040)), list(range(1000, 1069)), list(range(1000, 1010))
            for g in U.G_ADLARI:
                self.assertEqual(sorted(v[f"R_FINAL_cifar100_{g}"]), S)
                self.assertEqual(sorted(v[f"B0_FINAL_cifar100_{g}"]), S if g == "g1" else SU)
                self.assertEqual(sorted(v[f"B2_FINAL_cifar100_{g}"]), S if g == "g1" else SU)
            self.assertEqual(sorted(v["B1_FINAL_cifar100_g1"]), S)
            abl = [k for k in v if "_eksi_" in k]
            self.assertEqual(len(abl), n_abl[aday])
            for k in abl:
                self.assertEqual(sorted(v[k]), SA)
            self.assertEqual(len(sat), 120 + 178 + 178 + 40 + 10 * n_abl[aday])
            self.assertEqual(len(set((j["varyant"], j["seed"]) for j in sat)), len(sat))
            self.assertEqual(Counter(j["asama"] for j in sat), Counter({2: 4 + n_abl[aday], 3: 3, 4: 3, 5: len(sat) - 10 - n_abl[aday]}))

    def test_ilk_blok_sinif_ve_seed(self):
        for j in self.satirlar():
            if j["asama"] in (2, 3, 4):
                self.assertEqual(j["seed"], "1000")
                self.assertEqual(j["k5_sinif"], {2: "g1", 3: "g05", 4: "g2"}[j["asama"]])

    def test_betimsel(self):
        sat = self.satirlar("B", U.AD_BETIMSEL)
        self.assertEqual(len(sat), 20)
        self.assertEqual(Counter(j["asama"] for j in sat), Counter({2: 1, 3: 1, 4: 18}))
        self.assertNotIn(U.AD_BETIMSEL, U.kur_cifar100(self.ctx["B"], self.b2["B"], TB, betimsel_n=0))
        with self.assertRaises(U.Ret):
            U.kur_cifar100(self.ctx["B"], self.b2["B"], TB, betimsel_n=11)

    def test_muhur_n_degerleri_seedleri_belirler(self):
        c = ctx_of(sahte_muhur(self.kok / "M_n.json", "B", n=43, n_uc=70), "B")
        v = Counter(j["varyant"] for j in U.kur_cifar100(c, self.b2["B"], TB, betimsel_n=0)[U.AD_C100][0])
        self.assertEqual(v["KURU_R_FINAL_cifar100_g1"], 43)
        self.assertEqual(v["KURU_B0_FINAL_cifar100_g2"], 70)
        with self.assertRaises(U.Ret):
            ctx_of(sahte_muhur(self.kok / "M_n2.json", "B", n=40, n_uc=30), "B")


# ───────────────────────── C ─────────────────────────
class C_Komut(Ortak):
    def test_test_kipi_sozlesmesi(self):
        port = ast_hyp(WS / "varyantlar" / "ortak" / "airbench94.py")
        h05 = ast_hyp(WS / R.VARYANT)
        b2v = ast_hyp(WS / B.VARSAYILAN_VARYANT)

        def alt_kume(o, t, yol):
            for k, v in o.items():
                self.assertIn(k, t, f"{yol}.{k}")
                if isinstance(v, dict):
                    alt_kume(v, t[k], f"{yol}.{k}")
        tum = [j for aday in R.ADAYLAR for q in self.Q[aday].values() for j in q[0]] + \
              [j for v in self.H.values() for q in v.values() for j in q[0]]
        for j in tum:
            betik_dosya, argv = argv_of(j)
            self.assertEqual(json.loads(j["kural"]), {"nan_kes": False, "sabit_sn": 600})
            self.assertTrue(j["gpu_zorunlu"])
            self.assertTrue(j["test_kipi"])
            cmd = KQ.kosum_komutu(WS, "k5-x", j)
            self.assertIn("--gpu-zorunlu", cmd)
            self.assertEqual(cmd[cmd.index("--") + 1:], j["komut"])
            hedef = j["veri"] != "cifar100"
            if Path(betik_dosya).name == "b1_kos.py":
                a = B1K.arguman(argv)
                self.assertEqual((a.kip, a.veri, a.bolum, a.egitim_kumesi, a.cihaz, a.cizelge, a.norm), ("sabit", "cifar100", "test", "split",
                                                                                                         "cuda", "lineer", "egitim"))
                self.assertTrue(a.isinma and a.derle)
                self.assertEqual(a.sure_butcesi_sn, 52.42)
                continue
            a = RK.arguman(argv)
            self.assertEqual((a.bolum, a.egitim_kumesi, a.cihaz), ("test", "split", "cuda"))
            self.assertTrue(a.isinma and a.isinma_birak and not a.isinma_tut)
            self.assertEqual(a.isinma_epoch, 1.0)
            self.assertFalse(a.derle or a.dogruluk_gizle)
            self.assertEqual(a.konsol_maske, hedef, j["varyant"])     # hedef gizliliği; CIFAR-100'de preds_test.pt gerekir
            self.assertEqual(str(a.seed), j["seed"])
            self.assertEqual(a.cikti, "{RUN_DIR}")
            self.assertEqual(a.veri, j["veri"])
            kol = j["k5_kol"]
            if kol in ("R", "abl"):
                self.assertEqual(RK.varyant_yolu(a.varyant), (WS / R.VARYANT).resolve())
                alt_kume(RK.hyp_oku(a.hyp_json), h05, "hyp")
                self.assertEqual(a.norm, "kaynak")
            elif kol in ("B2", "B2akt"):
                self.assertEqual(RK.varyant_yolu(a.varyant), (WS / B.VARSAYILAN_VARYANT).resolve())
                alt_kume(RK.hyp_oku(a.hyp_json), b2v, "hyp")
            else:
                self.assertIsNone(a.varyant)
                self.assertEqual(a.norm, "kaynak")
                if a.hyp_json:
                    alt_kume(RK.hyp_oku(a.hyp_json), port, "hyp")

    def test_eski_koruma_degismedi(self):
        with self.assertRaises(ValueError):                       # K4 üreticilerinin test kilidi koruması aynen
            K3.rk_komut("py", "airbench94", "cifar100", "test", 0, False)


# ───────────────────────── D ─────────────────────────
class D_Degerler(Ortak):
    def _bul(self, ad, seed="1000", aday="B", q=U.AD_C100):
        return next(j for j in self.Q[aday][q][0] if j["varyant"] == "KURU_" + ad and j["seed"] == seed)

    def _hyp(self, j):
        a = j["komut"]
        return json.loads(al(a, "--hyp-json")) if "--hyp-json" in a else None

    def test_R_r_hyp_ile_ayni(self):
        for aday in R.ADAYLAR:
            for g, Gv in G.items():
                j = self._bul(f"R_FINAL_cifar100_{g}", aday=aday)
                x = R.r_hyp("cifar100", aday, T=Gv, n_deger=10000, tablo=TB)
                self.assertEqual(self._hyp(j), x["hyp"])
                self.assertAlmostEqual(j["beklenen_egitim_sn"], x["phi"]["beklenen_sure_sn"], places=3)
                self.assertTrue(abs(j["beklenen_egitim_sn"] - Gv) / Gv < 0.01)

    def test_n_deger_politikasi(self):
        """test: CIFAR-100 t_sabit 10 000 → epoch val politikasından küçük; val politikası = mühürdeki val tanımı (uyarısız)."""
        Qv = U.kur_cifar100(self.ctx["B"], self.b2["B"], TB, politika="val", betimsel_n=0)[U.AD_C100][0]
        jv = next(j for j in Qv if j["varyant"] == "KURU_R_FINAL_cifar100_g1")
        jt = self._bul("R_FINAL_cifar100_g1")
        Ev, Et = self._hyp(jv)["opt"]["train_epochs"], self._hyp(jt)["opt"]["train_epochs"]
        self.assertEqual(Ev, R.r_hyp("cifar100", "B", T=52.42, tablo=TB)["phi"]["epoch"])
        self.assertLess(Et, Ev)
        Hv = U.kur_hedef(self.ctx["B"], self.b2["B"], "tinyimagenet32", 106.78, TB, politika="val")["k5-tiny"][0]
        Ht = self.H["tinyimagenet32"]["k5-tiny"][0]
        self.assertEqual([j["komut"] for j in Hv], [j["komut"] for j in Ht])       # hedeflerde iki politika aynı

    def test_B0_phi_ve_tanim(self):
        self.assertIsNone(self._hyp(self._bul("B0_FINAL_cifar100_g1")))
        for g in ("g05", "g2"):
            d = BD.epoch_doldur(G[g], TB, 1.0, 1024, 2, 45000, 10000, veri="cifar100")
            self.assertEqual(self._hyp(self._bul(f"B0_FINAL_cifar100_{g}")), {"opt": {"train_epochs": d["epoch"]}})
        b0 = self._bul("B0_FINAL_cifar100_g1")
        self.assertTrue(b0["sure_bandi_sn"][0] <= b0["beklenen_egitim_sn"] <= b0["sure_bandi_sn"][1])   # 9.9 ep + test TTA ±%5 içinde

    def test_B2_hyp_kur_ve_epoch(self):
        for g, Gv in G.items():
            p = self.b2["B"][g]["params"]
            d = BD.epoch_doldur(Gv, TB, p["genislik_carpani"], p["batch_size"], p["tta_level"], 45000, 10000, p["cutout"], veri="cifar100")
            self.assertEqual(self._hyp(self._bul(f"B2_FINAL_cifar100_{g}")), B.hyp_kur(p, d["epoch"]))

    def test_ablasyon_tek_degisken(self):
        for aday, gerile in U.ABL_ADAY.items():
            r = self._hyp(self._bul("R_FINAL_cifar100_g1", aday=aday))
            for geri in gerile:
                h = self._hyp(self._bul(f"R_FINAL_cifar100_g1_eksi_{geri}", aday=aday))
                fark = set()
                for k in set(r["opt"]) | set(h["opt"]):
                    if k != "train_epochs" and r["opt"].get(k) != h["opt"].get(k):
                        fark.add(k)
                if r.get("net") != h.get("net"):
                    fark.add("widths")
                self.assertEqual(fark, {{"headlr": "head_lr_mult", "batch": "batch_size", "lr": "lr", "genislik": "widths"}[geri]},
                                 (aday, geri))
                if geri == "headlr":
                    self.assertEqual(h["opt"]["head_lr_mult"], 1.0)

    def test_hedef_R_degerleri(self):
        t = self.H["tinyimagenet32"]["k5-tiny"][0]
        i = self.H["imagenet32_100"]["k5-in32"][0]
        hr = json.loads(al(next(j for j in t if j["k5_kol"] == "R")["komut"], "--hyp-json"))
        self.assertAlmostEqual(hr["opt"]["head_lr_mult"], 40 * 11.5 / (11.5 * 20 ** R.A_LR), places=9)    # Ş1 16.23
        hi = json.loads(al(next(j for j in i if j["k5_kol"] == "R")["komut"], "--hyp-json"))
        self.assertEqual(hi["opt"]["batch_size"], 512)
        self.assertEqual(hi["net"]["widths"], BD.genislikler(0.75))
        self.assertEqual(hr, R.r_hyp("tinyimagenet32", "B", T=106.78, tablo=TB)["hyp"])


# ───────────────────────── E ─────────────────────────
class E_Serpistirme(Ortak):
    def test_seed_oncelikli_ve_dondurme(self):
        a5 = [j for j in self.satirlar() if j["asama"] == 5]
        seeds = [int(j["seed"]) for j in a5]
        self.assertEqual(seeds, sorted(seeds))
        ilkler = []
        for s in range(1001, 1040):
            grup = [j["varyant"] for j in a5 if int(j["seed"]) == s]
            beklenen = 10 + (3 if s < 1010 else 0)                 # R×3, B0×3, B2×3, B1 (+ ablasyon ×3)
            self.assertEqual(len(grup), beklenen, s)
            ilkler.append(grup[0])
        self.assertGreater(len(set(ilkler)), 5)                     # döndürme: ilk kol seed'den seed'e değişir
        for s in range(1040, 1069):
            self.assertEqual(sorted(j["k5_kol"] for j in a5 if int(j["seed"]) == s), ["B0", "B0", "B2", "B2"])

    def test_hedef_serpistirme(self):
        t = self.H["tinyimagenet32"]["k5-tiny"][0]
        self.assertEqual(Counter(j["asama"] for j in t), Counter({2: 3, 3: 112}))
        self.assertEqual({j["seed"] for j in t if j["asama"] == 2 and j["k5_kol"] == "B0"}, {"2005"})
        seeds = [int(j["seed"]) for j in t if j["asama"] == 3]
        self.assertEqual(seeds, sorted(seeds))


# ───────────────────────── F ─────────────────────────
class F_Hedef(Ortak):
    def test_b0_ilk5(self):
        for v, ad in (("tinyimagenet32", "k5-tiny-b0"), ("imagenet32_100", "k5-in32-b0")):
            sat = self.H[v][ad][0]
            self.assertEqual([int(j["seed"]) for j in sat], [2000, 2001, 2002, 2003, 2004])
            self.assertEqual([j["asama"] for j in sat], [2, 3, 3, 3, 3])
            for j in sat:
                a = RK.arguman(argv_of(j)[1])
                self.assertIsNone(a.hyp_json)
                self.assertTrue(a.konsol_maske)
                self.assertIsNone(j["butce_G_sn"])
            bek = self.H[v][ad][1]
            self.assertEqual(bek["metrik"], "egitim_sure_sn")                 # kapı doğruluk OKUMAZ

    def test_hedef_satirlari(self):
        for v, ad, T in (("tinyimagenet32", "k5-tiny", 106.78), ("imagenet32_100", "k5-in32", 143.23)):
            sat = self.H[v][ad][0]
            kol = {}
            for j in sat:
                kol.setdefault(j["k5_kol"], []).append(int(j["seed"]))
            self.assertEqual(sorted(kol["R"]), list(range(2000, 2040)))
            self.assertEqual(sorted(kol["B2akt"]), list(range(2000, 2040)))
            self.assertEqual(sorted(kol["B0"]), list(range(2005, 2040)))
            for j in sat:
                self.assertAlmostEqual(j["butce_G_sn"], T)
                self.assertEqual(j["sure_bandi_sn"], [round(0.95 * T, 3), round(1.05 * T, 3)])
            self.assertEqual(self.H[v][ad][1]["metrik"], "egitim_sure_sn")

    def _kosumlar(self, kok, veri_kisa, sureler, gecerli=None, tekrar=None, rc=None):
        sat = U.kur_hedef_b0(self.ctx["B"], U.VERI_KISA[veri_kisa], TB)[f"k5-{veri_kisa}-b0"][0]
        for i, (j, s) in enumerate(zip(sat, sureler)):
            sahte_kosum(kok, j, f"k5-{veri_kisa}-b0", i, acc=float("nan"), sure=s, sure_gecerli=(gecerli or {}).get(j["seed"], 1),
                        rc=(rc or {}).get(j["seed"], 0))
        for i, (seed, s) in enumerate((tekrar or {}).items()):
            j = next(x for x in sat if x["seed"] == seed)
            j = dict(j, varyant=j["varyant"] + "_suretekrar", asama=3)
            sahte_kosum(kok, j, f"k5-{veri_kisa}-b0-suretekrar", 100 + i, acc=SENTINEL, sure=s)
        return sat

    def test_t_hedef_medyan_yalniz_sure(self):
        kok = gecici()
        try:
            self._kosumlar(kok, "tiny", [106.0, 107.5, 105.9, 108.2, 106.9])
            r = U.t_hedef_oku(kok, "tinyimagenet32", kuru=True)
            self.assertAlmostEqual(r["T"], 106.9)
            self.assertNotIn("acc", json.dumps(r))
            with self.assertRaises(U.Ret):                            # gerçek ad önekiyle (KURU_ değil) bulunmaz
                U.t_hedef_oku(kok, "tinyimagenet32", kuru=False)
        finally:
            shutil.rmtree(kok, ignore_errors=True)

    def test_termal_gecersiz_seed_sure_tekrari(self):
        kok = gecici()
        try:
            self._kosumlar(kok, "in32", [140.0, 190.0, 141.0, 142.0, 143.0], gecerli={"2001": 0})
            with self.assertRaises(U.Ret) as e:
                U.t_hedef_oku(kok, "imagenet32_100", kuru=True)
            self.assertIn("--sure-tekrar 2001", str(e.exception))
            q = U.kur_hedef_b0(self.ctx["B"], "imagenet32_100", TB, sure_tekrar=(2001,))
            self.assertEqual(list(q), ["k5-in32-b0-suretekrar"])
            self.assertEqual([j["varyant"] for j in q["k5-in32-b0-suretekrar"][0]], ["KURU_B0_FINAL_in32_T94h_suretekrar"])
            with self.assertRaises(U.Ret):
                U.kur_hedef_b0(self.ctx["B"], "imagenet32_100", TB, sure_tekrar=(2007,))
            shutil.rmtree(kok / "runs")
            self._kosumlar(kok, "in32", [140.0, 190.0, 141.0, 142.0, 143.0], gecerli={"2001": 0}, tekrar={"2001": 141.5})
            self.assertAlmostEqual(U.t_hedef_oku(kok, "imagenet32_100", kuru=True)["T"], 141.5)
        finally:
            shutil.rmtree(kok, ignore_errors=True)

    def test_cli_hedef_kosumsuz_ve_T_kuru_yalniz_kuru_testte(self):
        rc, out = cli("hedef", "--veri", "tiny", "--aday", "B", "--b2-donmus", self.b2dir, "--muhur", self.muhur, "--kuru-test")
        self.assertEqual(rc, 2, out)                                   # B0 ilk-5 koşumu yok → T yok
        m = sahte_muhur(self.kok / "M_cli.json", "B", gercek=True)
        d2 = sahte_donmus(self.kok / "b2_cli", kip="gercek")
        rc, out = cli("hedef", "--veri", "tiny", "--aday", "B", "--b2-donmus", d2, "--muhur", m, "--T-hedef-kuru", "106.78", "--kuru")
        self.assertEqual(rc, 2, out)
        self.assertIn("yalnız --kuru-test", out)
        rc, out = cli("hedef", "--veri", "tiny", "--aday", "B", "--b2-donmus", self.b2dir, "--muhur", self.muhur, "--kuru-test",
                      "--T-hedef-kuru", "106.78")
        self.assertEqual(rc, 0, out)
        self.assertIn("KURU TEST", out)
        self.assertIn("115 satır", out)


# ───────────────────────── G ─────────────────────────
class G_Kapilar(Ortak):
    def _kur(self, ad, sat, bek, asama, bozan=None):
        kok = gecici()
        (kok / "kuyruk").mkdir()
        by = kok / "kuyruk" / f"{ad}.beklenti.json"
        by.write_text(json.dumps(bek, ensure_ascii=False), encoding="utf-8")
        for i, j in enumerate(x for x in sat if x["asama"] == asama):
            kw = {"acc": 0.70 + 0.001 * i}
            if bozan:
                kw.update(bozan(j, i) or {})
            sahte_kosum(kok, j, ad, i, **kw)
        return kok, by

    def test_c100_a2_gecer_ve_bozulmalar_durdurur(self):
        sat, bek, _ = self.Q["B"][U.AD_C100]
        for asama in (2, 3, 4):
            kok, by = self._kur(U.AD_C100, sat, bek, asama)
            rc, out = kapi(kok, U.AD_C100, asama, by)
            self.assertEqual(rc, 0, out)
            shutil.rmtree(kok, ignore_errors=True)
        for bozan, neden in ((lambda j, i: {"sure": j["beklenen_egitim_sn"] * 1.08} if i == 0 else None, "süre ±%5"),
                             (lambda j, i: {"sure_gecerli": 0} if i == 1 else None, "termal"),
                             (lambda j, i: {"acc": 0.82} if i == 2 else None, "tavan 0.816"),
                             (lambda j, i: {"acc": 0.80} if i == 2 else None, "İNCELE 0.793"),
                             (lambda j, i: {"acc": 0.01} if i == 3 else None, "şans düzeyi"),
                             (lambda j, i: {"acc": 0.70} if i in (0, 1) else None, "plasebo kol")):
            kok, by = self._kur(U.AD_C100, sat, bek, 2, bozan)
            rc, out = kapi(kok, U.AD_C100, 2, by)
            self.assertEqual(rc, 2, f"{neden}: {out}")
            shutil.rmtree(kok, ignore_errors=True)

    def test_hedef_kapisi_dogruluk_basmaz(self):
        sat, bek, _ = self.H["tinyimagenet32"]["k5-tiny"]
        kok, by = self._kur("k5-tiny", sat, bek, 2, lambda j, i: {"acc": SENTINEL})
        try:
            rc, out = kapi(kok, "k5-tiny", 2, by)
            self.assertEqual(rc, 0, out)
            self.assertNotIn(f"{SENTINEL:.4g}", out)
            self.assertNotIn("test_acc", out)
        finally:
            shutil.rmtree(kok, ignore_errors=True)
        kok, by = self._kur("k5-tiny", sat, bek, 2, lambda j, i: {"sure": 0.9 * j["butce_G_sn"]} if i == 0 else None)
        try:
            self.assertEqual(kapi(kok, "k5-tiny", 2, by)[0], 2)
        finally:
            shutil.rmtree(kok, ignore_errors=True)
        sat0, bek0, _ = self.H["tinyimagenet32"]["k5-tiny-b0"]
        kok, by = self._kur("k5-tiny-b0", sat0, bek0, 2, lambda j, i: {"acc": SENTINEL, "sure": j["beklenen_egitim_sn"] * 3.5})
        try:
            rc, out = kapi(kok, "k5-tiny-b0", 2, by)
            self.assertEqual(rc, 2, out)                             # WDDM tipi 3.5× yavaşlama yakalanır
            self.assertNotIn(f"{SENTINEL:.4g}", out)
        finally:
            shutil.rmtree(kok, ignore_errors=True)

    def test_beklenti_kaynakli(self):
        for q in list(self.Q["B"].values()) + [x for v in self.H.values() for x in v.values()]:
            for a, x in q[1]["asama"].items():
                for k in x["kurallar"]:
                    self.assertIn("kaynak", k, (a, k))


# ───────────────────────── H ─────────────────────────
class H_TestKilidi(Ortak):
    def test_kilit_yokken_komutlar_rc3(self):
        """Üretilen satırların komutları (cuda → cpu, {RUN_DIR} → geçici) köprüde test kilidine takılır: rc=3, veri/torch okunmadan."""
        if RK.KILIT.exists():
            self.skipTest("TEST_KILIDI_ACIK var — canlı koşum yapılmaz (eğitim başlardı)")
        kok = gecici()
        try:
            orn = [self.satirlar()[0], next(j for j in self.satirlar() if j["k5_kol"] == "B1"),
                   self.H["tinyimagenet32"]["k5-tiny"][0][0], self.H["imagenet32_100"]["k5-in32-b0"][0][0]]
            for i, j in enumerate(orn):
                k = [x if x != "cuda" else "cpu" for x in j["komut"]]
                k = [x if x != "{RUN_DIR}" else str(kok / f"r{i}") for x in k]
                r = subprocess.run(k, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
                self.assertEqual(r.returncode, 3, r.stderr)
                self.assertIn("TEST KİLİDİ", r.stderr)
                self.assertEqual(list((kok / f"r{i}").iterdir()), [])          # hiçbir çıktı yazılmadı
        finally:
            shutil.rmtree(kok, ignore_errors=True)

    def test_kilit_acik_olsa_bile_egitim_kumesi_zorunlu(self):
        """Kilit (geçici, SÜREÇ İÇİ yamalı yol — gerçek kilit AÇILMAZ) varken --egitim-kumesi yoksa rc=2 (torch importundan önce)."""
        kok = gecici()
        try:
            sahte_kilit = kok / "TEST_KILIDI_ACIK"
            sahte_kilit.write_text("test", encoding="utf-8")
            j = self.satirlar()[0]
            argv = [x for x in argv_of(j)[1]]
            i = argv.index("--egitim-kumesi")
            del argv[i:i + 2]
            argv[argv.index("{RUN_DIR}")] = str(kok / "r")
            argv[argv.index("cuda")] = "cpu"
            with mock.patch.object(RK, "KILIT", sahte_kilit), redirect_stderr(io.StringIO()) as err:
                rc = RK.main(argv)
            self.assertEqual(rc, 2)
            self.assertIn("egitim-kumesi", err.getvalue())
            self.assertNotIn("torch", sys.modules)
            self.assertFalse((WS / "sonuclar" / "TEST_KILIDI_ACIK").exists())
        finally:
            shutil.rmtree(kok, ignore_errors=True)


# ───────────────────────── I ─────────────────────────
class I_Denetle(Ortak):
    def test_denetle_degersiz_cikti(self):
        kok = gecici()
        try:
            (kok / "kuyruk").mkdir()
            sat = self.H["tinyimagenet32"]["k5-tiny"][0]
            (kok / "kuyruk" / "k5-tiny.jsonl").write_text(K3.jsonl_metni(sat), encoding="utf-8")
            for i, j in enumerate(sat[:6]):
                kw = {"acc": SENTINEL}
                if i == 1:
                    kw["sure"] = j["butce_G_sn"] * 1.2
                if i == 2:
                    kw["sure_gecerli"] = 0
                if i == 3:
                    kw["acc"] = 0.9
                sahte_kosum(kok, j, "k5-tiny", i, **kw)
            r = U.denetle(kok, "k5-tiny", dogruluk=True, kuyruk_dir=kok / "kuyruk")
            sor = {x["seed"]: x["sorun"] for x in r["kosum"] if x["sorun"]}
            self.assertEqual(len(sor), 3)
            self.assertEqual(len(r["eksik"]), len(sat) - 6)
            self.assertNotIn(f"{SENTINEL}", json.dumps(r))
            self.assertNotIn("0.9", json.dumps(sor))
        finally:
            shutil.rmtree(kok, ignore_errors=True)


class J_GpuSa(Ortak):
    def test_gpu_sa_tahmini(self):
        oz = U.yaz(self.Q["B"], self.ctx["B"], None, False, True, {})
        c = oz["kuyruklar"][U.AD_C100]
        self.assertTrue(10 < c["duvar_gpu_sa"] < 25, c["duvar_gpu_sa"])
        self.assertTrue(c["zamanlanan_sa"] < c["duvar_gpu_sa"])
        self.assertFalse(oz["yazildi"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

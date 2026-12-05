# -*- coding: utf-8 -*-
"""
B2 BİRLEŞİK VARYANT (varyantlar/B2_birlesik/airbench94_b2.py = H05 + H06) — GPU'SUZ testler (CPU, sentetik veri,
threads=2, BelowNormal, CUDA_VISIBLE_DEVICES=""). Grup K (test_port.py I/F9–F11 üslubu):
  K1 üretici: `_varyant_uret.py --denetle` üç dosya için AYNI; B2 dosyası üretici çıktısıyla bayt-bayt aynı, satır sonu
     ebeveynle aynı; AST: ebeveynden yalnız hyp/main/CifarLoader/+2 fonksiyon farklı, main = H05'inki, CifarLoader ve
     iki fonksiyon = H06'nınki; hyp = ebeveyn + {opt.head_lr_mult: 1.0, aug.cutout: 0}.
  K2 köprü mini koşumları (rakip_kos.py --varyant, CPU, 480 eğitim / 120 val, genişlik 16, batch 64, 2.0 epoch = 14 adım:
     lookahead 5, 10 ve son adım decay=1.0 kapsanır): (a) varsayılanlarda ebeveyn airbench94 ile aynı seed'de bit-bit
     aynı logit (TTA'lı ve TTA'sız), (b) head_lr_mult=4 → farklı, (c) cutout=8 → farklı.
  K3 b2_tpe.py gerçek kip: VARSAYILAN_VARYANT bu dosya ve köprü doğrulamasından geçer; hyp_kur() çıktısı (B0 + uzay
     köşeleri) bu varyantın hyp'ine birleşir (ebeveynde KeyError), B0 → varsayılan hyp'in kendisi; `ara --kip gercek`
     komut satırı kurulumu (Surucu.calis ÇALIŞTIRILMADAN, sahte OLCULMUS tablo, geçici sonuç kökü) rc=0, rc=2 değil.
Koşturma (BelowNormal; tek süreç):
  powershell -File scripts/bn_kos.ps1 -Log <log> -Exe "$PY" -ArgStr "scripts/testler/test_b2_varyant.py"   → SONUC_B2V.md
  python scripts/testler/test_b2_varyant.py -k K2     (ad deseni; kısmi sonuç SONUC_B2V_kismi.md)
"""
import copy
import hashlib
import importlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak as O  # noqa: E402  (torch'tan önce: CUDA gizle, öncelik, threads)
import torch  # noqa: E402

_po = O._po
import rakip_kos  # noqa: E402  (scripts/ ortak.py ile sys.path'te; torch import etmez)

PY = sys.executable
H05_YOL = "varyantlar/H05_headlr/airbench94_headlr.py"
H06_YOL = "varyantlar/H06_cutout/airbench94_cutout.py"
B2_YOL = "varyantlar/B2_birlesik/airbench94_b2.py"
B2_HEDEF = "B2_birlesik/airbench94_b2.py"
MINI_EP = 2.0  # 480 // 64 = 7 adım/epoch × 2.0 = 14 adım (lookahead tuzağı: ≥10 adım; test_port.py MINI_EP notu)
MINI_HYP = {"opt": {"train_epochs": MINI_EP, "batch_size": 64},
            "net": {"widths": {"block1": 16, "block2": 16, "block3": 16}}}


def _varyant_modul(goreli):
    """Varyant portunu köprüyle AYNI yolla yükler (rakip_kos.varyant_yolu + varyant_yukle); önbellekte tutulur."""
    yol = rakip_kos.varyant_yolu(goreli)
    return sys.modules.get(yol.stem) or rakip_kos.varyant_yukle(yol)


def _uretici():
    p = str(O.WS / "varyantlar")
    if p not in sys.path:
        sys.path.insert(0, p)
    return importlib.import_module("_varyant_uret")


def _kopru(*args, timeout=600):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    t = time.time()
    r = subprocess.run([PY, str(O.KOPRU), *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=timeout)
    return r, time.time() - t


def _mini(**ek):
    """MINI_HYP ⊕ ek (opt/aug alt sözlükleri birleşir)."""
    h = copy.deepcopy(MINI_HYP)
    for k, v in ek.items():
        h.setdefault(k, {}).update(v)
    return h


# ═════════════════════ K1 üretici / yapı ═════════════════════
class K1_Uretici(unittest.TestCase):
    def test_k1a_denetle_cli_uc_dosya_ayni(self):
        r = subprocess.run([PY, str(O.WS / "varyantlar" / "_varyant_uret.py"), "--denetle"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        satir = [s for s in r.stdout.splitlines() if s.strip()]
        self.assertEqual(sorted(satir), sorted([f"{h}: AYNI" for h in (
            "H05_headlr/airbench94_headlr.py", "H06_cutout/airbench94_cutout.py", B2_HEDEF)]))

    def test_k1b_bayt_satir_sonu_ast_ve_hyp(self):
        uret = _uretici()
        cikti, diff = uret.uret(B2_HEDEF)
        yol = O.WS / B2_YOL
        self.assertEqual(yol.read_bytes(), cikti.encode("utf-8"))
        self.assertEqual(yol.with_name(yol.name + ".diff").read_bytes(), diff.encode("utf-8"))
        ebeveyn_b = (O.ORTAK / "airbench94.py").read_bytes()
        self.assertEqual(b"\r\n" in yol.read_bytes(), b"\r\n" in ebeveyn_b, "satır sonu ebeveynle aynı olmalı")
        metin = yol.read_text(encoding="utf-8")
        self.assertTrue(metin.isascii())
        self.assertIn("head_lr_mult", metin)      # b2_tpe.py gerçek kip metin denetimi
        self.assertIn("'cutout'", metin)
        e = O.ust_duzey_tanimlar((O.ORTAK / "airbench94.py").read_text(encoding="utf-8"))
        v = O.ust_duzey_tanimlar(metin)
        h5 = O.ust_duzey_tanimlar((O.WS / H05_YOL).read_text(encoding="utf-8"))
        h6 = O.ust_duzey_tanimlar((O.WS / H06_YOL).read_text(encoding="utf-8"))
        self.assertEqual({k for k in set(e) | set(v) if e.get(k) != v.get(k)},
                         {"hyp", "main", "CifarLoader", "make_random_square_masks", "batch_cutout"})
        self.assertEqual(v["main"], h5["main"], "main H05'inkiyle aynı olmalı")
        for ad in ("CifarLoader", "make_random_square_masks", "batch_cutout"):
            self.assertEqual(v[ad], h6[ad], f"{ad} H06'nınkiyle aynı olmalı")
        eb, var = O.port_modul("airbench94"), _varyant_modul(B2_YOL)
        beklenen = copy.deepcopy(eb.hyp)
        beklenen["opt"]["head_lr_mult"] = 1.0
        beklenen["aug"]["cutout"] = 0
        self.assertEqual(var.hyp, beklenen)


# ═════════════════════ K2 köprü mini koşumları ═════════════════════
class K2_KopruMiniKosum(unittest.TestCase):
    SEED = 3
    kosumlar = {}
    sureler = {}

    @classmethod
    def setUpClass(cls):
        cls.kok = O.gecici_dizin("b2v_mini")
        cls.s = O.sentetik_veri(cls.kok, "cifar100", K=100, n_train=600, n_test=200, n_val=120)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.kok, ignore_errors=True)
        for rd in cls.kosumlar.values():
            shutil.rmtree(rd, ignore_errors=True)

    def _kos(self, ad, varyant=None, hyp=None):
        """Aynı ad bir kez koşulur (testler arası paylaşılır). Dönüş: (metrics, meta, preds)."""
        if ad not in self.kosumlar:
            rd = O.gecici_dizin(f"b2v_{ad}")
            ek = ("--varyant", varyant) if varyant else ()
            r, sure = _kopru("--betik", "airbench94", "--veri", "cifar100", "--bolum", "val", "--seed", self.SEED,
                             "--cihaz", "cpu", "--cikti", rd, "--veri-kok", self.kok, "--split-json", self.s["split"],
                             "--hyp-json", json.dumps(hyp if hyp is not None else MINI_HYP), *ek)
            self.sureler[ad] = round(sure, 1)
            self.assertEqual(r.returncode, 0, f"{ad} rc={r.returncode}\nSTDOUT:{r.stdout[-1500:]}\nSTDERR:{r.stderr[-3000:]}")
            type(self).kosumlar[ad] = rd
        rd = self.kosumlar[ad]
        m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        self.assertFalse([k for k in m if k.startswith("test_")], "test_ anahtarı sızmış")
        self.assertEqual(m["adim"], 14, "mini koşum 14 adım olmalı (lookahead tuzağı)")
        self.assertEqual(m["sure_gecerli"], 0)
        self.assertFalse(meta["cuda_baslatildi"])
        if varyant:
            self.assertEqual(m["varyant_dosya"], B2_YOL)
            self.assertEqual(m["varyant_sha256"], hashlib.sha256((O.WS / B2_YOL).read_bytes()).hexdigest())
        return m, meta, torch.load(rd / "preds.pt")

    def test_k2a_varsayilan_ebeveynle_bit_bit_ayni_logit(self):
        me, _, pe = self._kos("ebeveyn")
        mb, metab, pb = self._kos("b2_varsayilan", varyant=B2_YOL)
        self.assertEqual(metab["hyp_etkin"]["opt"]["head_lr_mult"], 1.0)
        self.assertEqual(metab["hyp_etkin"]["aug"]["cutout"], 0)
        self.assertFalse([k for k in me if k.startswith("varyant")], "ebeveyn koşumunda varyant_ anahtarı olmamalı")
        self.assertTrue(torch.equal(pe["logits_tta"], pb["logits_tta"]), "B2 varsayılan ebeveynden farklı logit (TTA)")
        self.assertTrue(torch.equal(pe["logits_notta"], pb["logits_notta"]), "B2 varsayılan ebeveynden farklı logit (TTA'sız)")
        self.assertEqual((me["val_acc"], me["val_acc_notta"]), (mb["val_acc"], mb["val_acc_notta"]))
        self.assertEqual(me["param_sayisi"], mb["param_sayisi"])

    def test_k2b_head_lr_mult4_farkli(self):
        _, _, pe = self._kos("ebeveyn")
        _, meta, p4 = self._kos("b2_head4", varyant=B2_YOL, hyp=_mini(opt={"head_lr_mult": 4.0}))
        self.assertEqual(meta["hyp_etkin"]["opt"]["head_lr_mult"], 4.0)
        self.assertEqual(meta["hyp_etkin"]["aug"]["cutout"], 0)
        self.assertFalse(torch.equal(pe["logits_tta"], p4["logits_tta"]),
                         "head_lr_mult=4 ebeveynle bit-bit aynı — değişiklik devreye girmemiş")

    def test_k2c_cutout8_farkli(self):
        _, _, pe = self._kos("ebeveyn")
        _, meta, p8 = self._kos("b2_cut8", varyant=B2_YOL, hyp=_mini(aug={"cutout": 8}))
        self.assertEqual(meta["hyp_etkin"]["aug"]["cutout"], 8)
        self.assertEqual(meta["hyp_etkin"]["opt"]["head_lr_mult"], 1.0)
        self.assertFalse(torch.equal(pe["logits_tta"], p8["logits_tta"]),
                         "cutout=8 ebeveynle bit-bit aynı — değişiklik devreye girmemiş")


# ═════════════════════ K3 b2_tpe.py gerçek kip ön denetimi ═════════════════════
def _b2():
    import b2_tpe  # optuna içe aktarır; torch'a dokunmaz
    return b2_tpe


class K3_B2TpeGercekKip(unittest.TestCase):
    def test_k3a_varsayilan_yol_ve_kopru_dogrulamasi(self):
        B = _b2()
        self.assertEqual(B.VARSAYILAN_VARYANT, B2_YOL)
        self.assertEqual(rakip_kos.varyant_yolu(B.VARSAYILAN_VARYANT), (O.WS / B2_YOL).resolve())

    def test_k3b_hyp_kur_anahtarlari_varyantta_birlesir(self):
        B = _b2()
        var, eb = _varyant_modul(B2_YOL), O.port_modul("airbench94")
        # B0 (deneme 0) + varsayılan epoch → varsayılan hyp'in KENDİSİ (B0 reçetesi = ebeveyn reçetesi)
        self.assertEqual(_po.hyp_birlestir(var.hyp, B.hyp_kur(dict(B.B0), 9.9)), var.hyp)
        with self.assertRaises(KeyError):   # ebeveyn port head_lr_mult/cutout taşımaz → birleşik varyant zorunlu
            _po.hyp_birlestir(eb.hyp, B.hyp_kur(dict(B.B0), 9.9))
        # uzayın köşeleri: her kategorik değer + log/düzgün uçlar
        kose = []
        for ad, tur, a, b in B.UZAY:
            for deger in (a if tur == "kat" else (a, b)):
                p = dict(B.B0)
                p[ad] = deger
                kose.append(p)
        for p in kose:
            with self.subTest(p={k: v for k, v in p.items() if v != B.B0[k]}):
                h = _po.hyp_birlestir(var.hyp, B.hyp_kur(p, 3.0))
                self.assertEqual(h["opt"]["head_lr_mult"], float(p["head_lr_mult"]))
                self.assertEqual(h["aug"]["cutout"], int(p["cutout"]))
                self.assertTrue(h["aug"]["flip"])

    def test_k3c_ara_gercek_cli_kurulum_rc0_calistirmadan(self):
        B = _b2()
        tmp = O.gecici_dizin("b2v_tpe")
        tablo = json.loads((O.WS / "scripts" / "sablonlar" / "butce_kalibrasyon.SAHTE.json").read_text(encoding="utf-8"))
        tablo["durum"] = "OLCULMUS"   # yalnız ön denetim için (SAHTE tablo gerçek kipte rc=2; bu test onu değil varyantı sınar)
        tyol = tmp / "tablo.json"
        tyol.write_text(json.dumps(tablo), encoding="utf-8")
        yakalanan = []
        orj = B.Surucu.calis

        def sahte_calis(self_):
            yakalanan.append(self_)
            return 0

        argv = ["ara", "--kip", "gercek", "--calisma", "c100_T60", "--n-b2", "100", "--T", "60",
                "--kalibrasyon", str(tyol), "--sonuc-kok", str(tmp / "b2")]
        runs_once = sorted(p.name for p in (O.WS / "runs").iterdir()) if (O.WS / "runs").exists() else []
        try:
            B.Surucu.calis = sahte_calis
            rc = B.main(argv)
            rc_yok = B.main(argv[:-2] + ["--sonuc-kok", str(tmp / "b2_yok"), "--varyant-yolu", "varyantlar/YOK/x.py"])
        finally:
            B.Surucu.calis = orj
            for s in yakalanan:
                s.kapat()
        self.assertEqual(rc, 0, "gerçek kip ön denetimi durdu (rc=2 → birleşik varyant/ayar sorunu)")
        self.assertEqual(rc_yok, 2, "kontrol: olmayan varyant yolunda ön denetim rc=2 vermeli")
        self.assertEqual(len(yakalanan), 1)
        s = yakalanan[0]
        self.assertIsInstance(s.kosucu, B.GercekKosucu)
        self.assertEqual(s.varyant_yolu, B2_YOL)
        ist = {"varyant": "B2_c100_T60_a0000_x", "seed": 3000, "params": dict(B.B0), "kuyruk": "b2-c100_T60", "etiket": "e"}
        k = s.kosucu.komut(ist, tmp / "hyp" / "x.json")
        alt = k[k.index("--") + 1:]
        self.assertEqual(alt[alt.index("--varyant") + 1], B2_YOL)
        self.assertIn("--gpu-zorunlu", k[:k.index("--")])
        runs_sonra = sorted(p.name for p in (O.WS / "runs").iterdir()) if (O.WS / "runs").exists() else []
        self.assertEqual(runs_once, runs_sonra, "ön denetim WS/runs'a dokunmamalı")
        shutil.rmtree(tmp, ignore_errors=True)


# ═════════════════════ koşucu ═════════════════════
class Sonuc(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.kayit, self._t = [], {}

    def startTest(self, test):
        self._t[test.id()] = time.time()
        super().startTest(test)

    def _ekle(self, test, durum, msj=""):
        self.kayit.append((test.id(), durum, time.time() - self._t.get(test.id(), time.time()), msj))

    def addSuccess(self, test):
        super().addSuccess(test); self._ekle(test, "GEÇTİ")

    def addFailure(self, test, err):
        super().addFailure(test, err); self._ekle(test, "KALDI", self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err); self._ekle(test, "HATA", self._exc_info_to_string(err, test))

    def addSkip(self, test, reason):
        super().addSkip(test, reason); self._ekle(test, "ATLANDI", reason)

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            d = "KALDI" if issubclass(err[0], test.failureException) else "HATA"
            self.kayit.append((subtest.id(), d, 0.0, self._exc_info_to_string(err, test)))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    desen = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else None
    yk = unittest.TestLoader()
    if desen:
        yk.testNamePatterns = [f"*{desen}*"]
    suite = yk.loadTestsFromModule(sys.modules[__name__])
    akis = io.StringIO()
    t0 = time.time()
    sonuc = unittest.TextTestRunner(stream=akis, verbosity=2, resultclass=Sonuc).run(suite)
    sure = time.time() - t0
    print(akis.getvalue())
    sayac = {}
    for _, d, _, _ in sonuc.kayit:
        sayac[d] = sayac.get(d, 0) + 1
    cuda_init = torch.cuda.is_initialized()
    L = [f"# B2 birleşik varyant (H05+H06) GPU'suz testleri — SONUÇ ({datetime.now().isoformat(timespec='seconds')})", "",
         "Koşturma: `scripts/bn_kos.ps1` ile BelowNormal, `CUDA_VISIBLE_DEVICES=\"\"`, `torch.set_num_threads(2)`; "
         "köprü alt süreçleri `--cihaz cpu`, sırayla." + (f" Desen: `-k {desen}`." if desen else ""), "",
         "| Ortam | Değer |", "|---|---|",
         f"| python | {sys.version.split()[0]} ({sys.executable}) |",
         f"| torch | {torch.__version__} |",
         f"| torch.get_num_threads() | {torch.get_num_threads()} |",
         f"| CUDA_VISIBLE_DEVICES | `{os.environ.get('CUDA_VISIBLE_DEVICES')!r}` |",
         f"| torch.cuda.is_initialized() (son) | **{cuda_init}** (False olmalı) |",
         f"| makine | {platform.node()} |",
         f"| toplam süre | {sure:.1f} sn |", "",
         "**Özet:** " + ", ".join(f"{k}={v}" for k, v in sorted(sayac.items())) +
         f" (unittest: testsRun={sonuc.testsRun}, failures={len(sonuc.failures)}, errors={len(sonuc.errors)}, "
         f"skipped={len(sonuc.skipped)})", "", "| Test | Durum | Süre (sn) |", "|---|---|---|"]
    for tid, d, s, _ in sonuc.kayit:
        L.append(f"| `{tid.split('.', 1)[1]}` | {d} | {s:.1f} |")
    hatalar = [(t, d, m) for t, d, _, m in sonuc.kayit if d in ("KALDI", "HATA", "ATLANDI")]
    if hatalar:
        L += ["", "## Kalan / hatalı / atlanan ayrıntı", ""]
        for t, d, m in hatalar:
            L += [f"### {t} — {d}", "```", m.strip()[-3000:], "```"]
    if K2_KopruMiniKosum.sureler:
        L += ["", "## Köprü mini koşumları (alt süreç duvar süresi, CPU, torch importu dahil; 14 adım)", "",
              "| Koşum | sn |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in K2_KopruMiniKosum.sureler.items()]
    (O.TESTLER / ("SONUC_B2V.md" if not desen else "SONUC_B2V_kismi.md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    ok = sonuc.wasSuccessful() and not cuda_init
    print(f"B2V_TEST_OZET ok={ok} run={sonuc.testsRun} fail={len(sonuc.failures)} err={len(sonuc.errors)} "
          f"cuda_init={cuda_init} sure={sure:.1f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

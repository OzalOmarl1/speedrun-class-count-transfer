# -*- coding: utf-8 -*-
"""
GPU'SUZ birim testleri (CPU, sentetik veri, torch.set_num_threads(2), BelowNormal, CUDA_VISIBLE_DEVICES="").
  A  port ↔ rakip ileri geçiş (aynı ağırlık + girdi → aynı çıktı, num_classes=10) + TTA infer eşdeğerliği
  B  num_classes=100/200 çıkış şekli
  C  veri sözleşmesi okuyucu (alt kümeler, val∩train=∅, bozuk girdi reddi, whitening/normalizasyon sızıntısızlığı)
  D  test kilidi reddi (köprü CLI, rc≠0, veri okunmadan)
  E  hyp override yoksa varsayılan hyp = rakip (sözlük eşitliği; muon için rakip kaynağından AST ile)
  F  köprü mini koşumları → metrics.json şeması, preds, progress, seed bağlılığı (gerçek eğitim döngüsü, CPU)
  G  yapısal: değişmemesi gereken sınıf/fonksiyonların AST'si rakiple aynı; portlar üreticinin çıktısıyla aynı
  H  termal denetim (sentetik CSV + P25 CSV'nin salt-okunur ayrıştırılması)
  I  K4 varyantları (süreç içi, CPU): H05 m=1 ↔ ebeveyn bit-bit, m≠1 head grubu lr/wd; H06 cutout=0/yok ↔ ebeveyn aynı
     batch'ler, cutout=s → s×s kare yalnız eğitim batch'lerinde; H07 val_acc_notta = final model (lookahead decay=1.0
     sonrası); varyant dosyaları üretici çıktısıyla aynı. Köprü --varyant yolu: F9–F11. (-k varyant → hepsi)
Koşturma: python scripts/testler/calistir.py   (SONUC.md yazar)
"""
import ast
import importlib
import json
import math
import subprocess
import sys
import time
import types
import unittest
from datetime import datetime
from pathlib import Path

import ortak as O  # torch'tan önce (CUDA gizle, öncelik, threads)
import torch

_po = O._po
import veri_sozlesmesi as vs  # noqa: E402

BETIKLER = list(O.RAKIP_DOSYA)
LEGACY = ["airbench94", "airbench95", "airbench96"]
PY = sys.executable
H05_YOL = "varyantlar/H05_headlr/airbench94_headlr.py"
H06_YOL = "varyantlar/H06_cutout/airbench94_cutout.py"


def _varyant_modul(goreli):
    """Varyant portunu köprüyle AYNI yolla (rakip_kos.varyant_yolu + varyant_yukle) yükler; modül önbellekte tutulur."""
    import rakip_kos
    yol = rakip_kos.varyant_yolu(goreli)
    return sys.modules.get(yol.stem) or rakip_kos.varyant_yukle(yol)


def _sifirla_ayar(**kw):
    _po.AYAR.update(veri="cifar10", bolum="test", egitim_kumesi=None, veri_kok=None, split_yolu=None,
                    cihaz="cpu", norm="kaynak", derle=False, num_classes=None, isinma_rastgele_etiket=False)
    _po.AYAR.update(kw)
    _po._ONBELLEK.clear()
    _po._NORM.clear()


def _model_kur(betik, ns_r, port, seed=0):
    """Aynı seed ile rakip ve port modellerini CPU'da kurar; (rakip, port, ileri_fn)."""
    if betik in LEGACY:
        torch.manual_seed(seed); r = ns_r["make_net"]()
        torch.manual_seed(seed); p = port.make_net()
        return r, p, (lambda m, x: m(x))
    if betik == "airbench94_muon":
        torch.manual_seed(seed); r = ns_r["CifarNet"]().to(memory_format=torch.channels_last); r.reset()
        torch.manual_seed(seed); p = port.CifarNet().to(memory_format=torch.channels_last); p.reset()
        return r, p, (lambda m, x: m(x))
    torch.manual_seed(seed); r = ns_r["make_net"](ns_r["hyp"]["net"]); ns_r["reinit_net"](r)
    torch.manual_seed(seed); p = port.make_net(port.hyp["net"]); port.reinit_net(p)
    return r, p, (lambda m, x: m(x))


def _whiten(betik, ns, m, x):
    if betik == "airbench94_muon":
        m.init_whiten(x)
    else:
        ns["init_whitening_conv"](m[0], x)


class A_IleriEsdegerlik(unittest.TestCase):
    """Port ile rakip aynı ağırlık + girdi için bit-bit aynı çıktıyı verir (num_classes=10)."""

    def setUp(self):
        _sifirla_ayar(num_classes=10)

    def _bir(self, betik):
        ns_r = O.rakip_ad_alani(betik)
        port = O.port_modul(betik)
        r, p, ileri = _model_kur(betik, ns_r, port)
        sr, sp_ = r.state_dict(), p.state_dict()
        self.assertEqual(list(sr), list(sp_), "parametre adları/sırası farklı")
        for k in sr:
            self.assertTrue(torch.equal(sr[k], sp_[k]), f"başlangıç ağırlığı farklı: {k}")
        g = torch.Generator().manual_seed(1)
        xw = torch.randn(64, 3, 32, 32, generator=g).half()
        _whiten(betik, ns_r, r, xw)
        _whiten(betik, {"init_whitening_conv": port.init_whitening_conv} if betik != "airbench94_muon" else {}, p, xw)
        x = torch.randn(8, 3, 32, 32, generator=g).half().to(memory_format=torch.channels_last)
        for mod_ad in ("train", "eval"):
            getattr(r, mod_ad)(); getattr(p, mod_ad)()
            with torch.no_grad():
                yr, yp = ileri(r, x), ileri(p, x)
            self.assertEqual(tuple(yr.shape), (8, 10))
            self.assertTrue(torch.equal(yr, yp), f"{betik} {mod_ad}: çıktı farklı (maks fark {(yr.float()-yp.float()).abs().max()})")
        L = types.SimpleNamespace(normalize=lambda t: t, images=x)
        for tta in (0, 1, 2):
            self.assertTrue(torch.equal(ns_r["infer"](r, L, tta), port.infer(p, L, tta)), f"{betik} infer tta={tta} farklı")

    def test_airbench94(self): self._bir("airbench94")
    def test_airbench95(self): self._bir("airbench95")
    def test_airbench96(self): self._bir("airbench96")
    def test_airbench94_muon(self): self._bir("airbench94_muon")
    def test_airbench96_faster(self): self._bir("airbench96_faster")

    def test_muon_optimizator_adimi(self):
        """Muon.step + Newton–Schulz (derle_gec, derleme kapalı) rakiple aynı güncellemeyi üretir."""
        ns_r = O.rakip_ad_alani("airbench94_muon")
        port = O.port_modul("airbench94_muon")
        g = torch.Generator().manual_seed(3)
        w0 = torch.randn(16, 12, 3, 3, generator=g).half()
        gr = torch.randn(16, 12, 3, 3, generator=g).half()
        sonuc = []
        for M in (ns_r["Muon"], port.Muon):
            p = torch.nn.Parameter(w0.clone())
            opt = M([p], lr=0.24, momentum=0.6, nesterov=True)
            for _ in range(3):
                p.grad = gr.clone(); opt.step()
            sonuc.append(p.detach().clone())
        self.assertTrue(torch.equal(*sonuc))


class B_CikisSekli(unittest.TestCase):
    def _bir(self, betik, K):
        _sifirla_ayar(num_classes=K)
        port = O.port_modul(betik)
        if betik in LEGACY:
            m = port.make_net()
        elif betik == "airbench94_muon":
            m = port.CifarNet(); m.reset()
        else:
            m = port.make_net(port.hyp["net"])
        x = torch.randn(3, 3, 32, 32).half().to(memory_format=torch.channels_last)
        with torch.no_grad():
            y = m.eval()(x)
        self.assertEqual(tuple(y.shape), (3, K))

    def test_k100_hepsi(self):
        for b in BETIKLER:
            with self.subTest(betik=b):
                self._bir(b, 100)

    def test_k200_airbench94_ve_muon(self):
        self._bir("airbench94", 200)
        self._bir("airbench94_muon", 200)


class C_VeriSozlesmesi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok = O.gecici_dizin("veri")
        cls.s = O.sentetik_veri(cls.kok, "cifar100", K=100, n_train=600, n_test=200, n_val=120, val_parlak=True)

    def tearDown(self):
        _sifirla_ayar()

    def test_val_alt_kumeleri(self):
        eg, de, bilgi = vs.alt_kumeler("cifar100", "val", None, self.kok, self.s["split"])
        tr = torch.load(self.kok / "cifar100" / "train.pt")
        self.assertTrue(torch.equal(eg["images"], tr["images"][self.s["train_idx"]]))
        self.assertTrue(torch.equal(de["images"], tr["images"][self.s["val_idx"]]))
        self.assertTrue(torch.equal(de["labels"], tr["labels"][self.s["val_idx"]]))
        self.assertEqual(set(eg["idx"].tolist()) & set(de["idx"].tolist()), set())
        self.assertEqual((bilgi["n_egitim"], bilgi["n_deger"], bilgi["num_classes"]), (480, 120, 100))
        self.assertEqual(len(bilgi["split_sha256"]), 64)

    def test_test_tam_ve_split(self):
        eg, de, b = vs.alt_kumeler("cifar100", "test", "tam", self.kok, self.s["split"])
        te = torch.load(self.kok / "cifar100" / "test.pt")
        self.assertEqual(b["n_egitim"], 600)
        self.assertTrue(torch.equal(de["images"], te["images"]))
        eg2, _, b2 = vs.alt_kumeler("cifar100", "test", "split", self.kok, self.s["split"])
        self.assertEqual(b2["n_egitim"], 480)
        with self.assertRaises(vs.SozlesmeHatasi):
            vs.alt_kumeler("cifar100", "val", "tam", self.kok, self.s["split"])

    def test_bozuk_split_reddi(self):
        d = O.gecici_dizin("split")
        tr, va = self.s["train_idx"], self.s["val_idx"]
        vakalar = {
            "kesisim": {"seed": 0, "n_val": len(va) + 1, "train_idx": tr, "val_idx": va + [tr[0]]},
            "aralik_disi": {"seed": 0, "n_val": len(va), "train_idx": tr[:-1] + [10**6], "val_idx": va},
            "yineleme": {"seed": 0, "n_val": len(va) + 1, "train_idx": tr, "val_idx": va + [va[0]]},
            "oran_yok": {"seed": 0, "train_idx": tr, "val_idx": va},
            "n_val_tutarsiz": {"seed": 0, "n_val": 5, "train_idx": tr, "val_idx": va},
        }
        for ad, j in vakalar.items():
            with self.subTest(vaka=ad):
                y = d / f"{ad}.json"
                y.write_text(json.dumps(j), encoding="utf-8")
                with self.assertRaises(vs.SozlesmeHatasi):
                    vs.yukle_split(y, 600)

    def test_bozuk_pt_reddi(self):
        d = O.gecici_dizin("pt")
        im = torch.randint(0, 256, (10, 32, 32, 3), dtype=torch.uint8)
        lb = torch.arange(10, dtype=torch.int64) % 5
        vakalar = {
            "float_goruntu": {"images": im.float(), "labels": lb, "classes": list("abcde")},
            "nchw": {"images": im.permute(0, 3, 1, 2).contiguous(), "labels": lb, "classes": list("abcde")},
            "int32_etiket": {"images": im, "labels": lb.int(), "classes": list("abcde")},
            "etiket_aralik": {"images": im, "labels": lb + 5, "classes": list("abcde")},
            "classes_yok": {"images": im, "labels": lb},
        }
        for ad, v in vakalar.items():
            with self.subTest(vaka=ad):
                torch.save(v, d / f"{ad}.pt")
                with self.assertRaises(vs.SozlesmeHatasi):
                    vs.yukle_pt(d / f"{ad}.pt")

    def test_sinif_sayisi_uyumsuz(self):
        kok = O.gecici_dizin("k")
        s = O.sentetik_veri(kok, "cifar100", K=10, n_train=100, n_test=20, n_val=20)
        with self.assertRaises(vs.SozlesmeHatasi):
            vs.alt_kumeler("cifar100", "val", None, kok, s["split"])

    def test_port_yukleyici_ve_whitening_sizintisiz(self):
        """Port CifarLoader eğitim görüntüleri = train_idx (artan) sırası; whitening'in 'ilk N' dilimi val içermez."""
        _sifirla_ayar(veri="cifar100", bolum="val", veri_kok=str(self.kok), split_yolu=str(self.s["split"]), norm="kaynak")
        port = O.port_modul("airbench94")
        L = port.CifarLoader("yoksayilir", train=True, batch_size=64, aug=port.hyp["aug"])
        T = port.CifarLoader("yoksayilir", train=False, batch_size=2000)
        tr = torch.load(self.kok / "cifar100" / "train.pt")
        beklenen = (tr["images"][self.s["train_idx"]].half() / 255).permute(0, 3, 1, 2)
        self.assertTrue(torch.equal(L.images, beklenen))
        self.assertTrue(torch.equal(T.labels, tr["labels"][self.s["val_idx"]]))
        # val görüntüleri parlak (≥200) üretildi; eğitim yükleyicisinde hiçbiri yok
        self.assertLess(int((L.images.float().amin(dim=(1, 2, 3)) >= 200 / 255).sum()), 5)
        self.assertEqual(int((T.images.float().amin(dim=(1, 2, 3)) >= 200 / 255 - 1e-3).sum()), 120)

    def test_norm_egitimden(self):
        _sifirla_ayar(veri="cifar100", bolum="val", veri_kok=str(self.kok), split_yolu=str(self.s["split"]), norm="egitim")
        m, s = _po.norm_istat(torch.zeros(3), torch.ones(3))
        tr = torch.load(self.kok / "cifar100" / "train.pt")
        x = tr["images"][self.s["train_idx"]].double() / 255
        self.assertTrue(torch.allclose(m.double(), x.mean(dim=(0, 1, 2)), atol=1e-6))
        self.assertTrue(torch.allclose(s.double(), x.std(dim=(0, 1, 2)), atol=1e-6))
        tum = tr["images"].double() / 255
        self.assertGreater(float((tum.mean(dim=(0, 1, 2)) - m.double()).abs().max()), 0.01, "val istatistiği sızmış olabilir")
        _sifirla_ayar(norm="kaynak")
        a, b = torch.tensor([0.1, 0.2, 0.3]), torch.tensor([0.4, 0.5, 0.6])
        self.assertIs(_po.norm_istat(a, b)[0], a)  # 'kaynak' → rakip sabitleri aynen

    def test_isinma_rastgele_etiket(self):
        _sifirla_ayar(veri="cifar100", bolum="val", veri_kok=str(self.kok), split_yolu=str(self.s["split"]))
        gercek = _po.veri_al(True)["labels"]
        _po.AYAR["isinma_rastgele_etiket"] = True
        rast = _po.veri_al(True)["labels"]
        deger = _po.veri_al(False)["labels"]
        self.assertFalse(torch.equal(gercek, rast))
        self.assertTrue(torch.equal(deger, torch.load(self.kok / "cifar100" / "train.pt")["labels"][self.s["val_idx"]]))

    def test_cuda_istenir_ama_yoksa_hata(self):
        """Sessiz CPU düşüşü yok. torch.cuda.is_available sahte (gerçek CUDA çağrısı YAPILMAZ — hafif mod)."""
        _sifirla_ayar(cihaz="cuda")
        gercek = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        try:
            with self.assertRaises(RuntimeError):
                _po.cihaz()
        finally:
            torch.cuda.is_available = gercek


def _kopru(*args, timeout=600):
    env = __import__("os").environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8")
    t = time.time()
    r = subprocess.run([PY, str(O.KOPRU), *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=timeout)
    return r, time.time() - t


class D_TestKilidi(unittest.TestCase):
    def test_kilitli_veriler_reddedilir(self):
        if (O.WS / "sonuclar" / "TEST_KILIDI_ACIK").exists():
            self.skipTest("TEST_KILIDI_ACIK mevcut — kilit açık, red sınanamaz")
        for veri in ("cifar100", "tinyimagenet32", "imagenet32_100"):
            with self.subTest(veri=veri):
                rd = O.gecici_dizin("kilit")
                r, _ = _kopru("--betik", "airbench94", "--veri", veri, "--bolum", "test", "--seed", 0,
                              "--cihaz", "cpu", "--cikti", rd, "--egitim-kumesi", "tam",
                              "--veri-kok", O.gecici_dizin("bos"))
                self.assertEqual(r.returncode, 3, r.stderr[-500:])
                self.assertIn("TEST KİLİDİ", r.stderr)
                self.assertFalse((rd / "metrics.json").exists())

    def test_cikti_ve_cihaz_zorunlu(self):
        r, _ = _kopru("--betik", "airbench94", "--veri", "cifar100", "--bolum", "val", "--seed", 0, "--cikti", "x")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--cihaz", r.stderr)


def _muon_rakip_sabitleri():
    """airbench94_muon.py kaynağından main()/CifarNet/BatchNorm içindeki sabit hiperparametreleri AST ile çıkarır."""
    agac = ast.parse(O.rakip_kaynak("airbench94_muon"))
    s = {}
    for n in ast.walk(agac):
        if isinstance(n, ast.FunctionDef) and n.name == "main":
            for a in ast.walk(n):
                if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name):
                    ad, v = a.targets[0].id, a.value
                    if ad in ("batch_size", "bias_lr", "head_lr") and isinstance(v, ast.Constant):
                        s[ad] = v.value
                    elif ad == "wd":
                        s["weight_decay"] = v.left.value
                    elif ad == "total_train_steps":
                        s["train_epochs"] = v.args[0].left.value
                    elif ad == "whiten_bias_train_steps":
                        s["whiten_bias_epochs"] = v.args[0].left.value
                if isinstance(a, ast.Call):
                    fad = ast.unparse(a.func)
                    kw = {k.arg: k.value for k in a.keywords}
                    if fad == "torch.optim.SGD":
                        s["sgd_momentum"] = kw["momentum"].value
                    elif fad == "Muon":
                        s["muon_lr"], s["muon_momentum"] = kw["lr"].value, kw["momentum"].value
                    elif fad == "F.cross_entropy":
                        s["label_smoothing"] = kw["label_smoothing"].value
                    elif fad == "CifarLoader" and "aug" in kw:
                        s["aug"] = {k.arg: k.value.value for k in kw["aug"].keywords}
                    elif fad == "evaluate" and kw.get("tta_level") is not None and kw["tta_level"].value != 0:
                        s["tta_level"] = kw["tta_level"].value
        if isinstance(n, ast.ClassDef) and n.name == "CifarNet":
            for a in ast.walk(n):
                if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name) and a.targets[0].id == "widths":
                    s["widths"] = {k.arg: k.value.value for k in a.value.keywords}
        if isinstance(n, ast.ClassDef) and n.name == "BatchNorm":
            init = next(f for f in n.body if isinstance(f, ast.FunctionDef) and f.name == "__init__")
            ad = [x.arg for x in init.args.args]
            s["batchnorm_momentum"] = init.args.defaults[ad.index("momentum") - (len(ad) - len(init.args.defaults))].value
    return s


class E_HypEsitligi(unittest.TestCase):
    def test_legacy_ve_faster_hyp_esit(self):
        for b in LEGACY + ["airbench96_faster"]:
            with self.subTest(betik=b):
                self.assertEqual(O.port_modul(b).hyp, O.rakip_ad_alani(b)["hyp"])

    def test_muon_hyp_rakip_sabitleriyle_esit(self):
        s = _muon_rakip_sabitleri()
        h = O.port_modul("airbench94_muon").hyp
        beklenen = {
            "opt": {k: s[k] for k in ("train_epochs", "batch_size", "bias_lr", "head_lr", "weight_decay", "sgd_momentum",
                                      "muon_lr", "muon_momentum", "label_smoothing", "whiten_bias_epochs")},
            "aug": s["aug"],
            "net": {"widths": s["widths"], "batchnorm_momentum": s["batchnorm_momentum"], "tta_level": s["tta_level"]},
        }
        self.assertEqual(h, beklenen)

    def test_override_bos_esit_ve_kopya(self):
        for b in BETIKLER:
            h = O.port_modul(b).hyp
            h2 = _po.hyp_birlestir(h, {})
            self.assertEqual(h, h2)
            self.assertIsNot(h, h2)

    def test_override_derin_ve_bilinmeyen_anahtar(self):
        h = O.port_modul("airbench94").hyp
        onceki = json.dumps(h, sort_keys=True, default=str)
        h2 = _po.hyp_birlestir(h, {"opt": {"label_smoothing": 0.05}, "net": {"widths": {"block1": 96}}})
        self.assertEqual(h2["opt"]["label_smoothing"], 0.05)
        self.assertEqual(h2["net"]["widths"], {"block1": 96, "block2": 256, "block3": 256})
        self.assertEqual(json.dumps(h, sort_keys=True, default=str), onceki, "taban hyp değişti")
        with self.assertRaises(KeyError):
            _po.hyp_birlestir(h, {"opt": {"label_smothing": 0.1}})
        with self.assertRaises(TypeError):
            _po.hyp_birlestir(h, {"opt": 3})


# Lookahead'li aileler (legacy, faster) en az 10 adım koşmalı: rakip her 5 adımda bir EMA günceller ve son adımda
# modeli EMA'ya sıfırlar (decay=1.0) → <5 adımda değerlendirilen model BAŞLANGIÇ ağırlıklarıdır ve köprü üzerinden
# eşdeğerlik/fark testleri boşa geçer (şef bulgusu 2026-10-13, f10). 480 // 64 = 7 adım/epoch × 2.0 = 14 adım.
MINI_EP = 2.0
MINI_HYP = {
    "legacy": {"opt": {"train_epochs": MINI_EP, "batch_size": 64}, "net": {"widths": {"block1": 16, "block2": 16, "block3": 16}}},
    "muon": {"opt": {"train_epochs": 0.5, "batch_size": 64}, "net": {"widths": {"block1": 16, "block2": 16, "block3": 16}}},
    "faster": {"opt": {"train_epochs": MINI_EP, "batch_size": 64, "batch_size_masked": 32},
               "net": {"widths": {"block1": 16, "block2": 16, "block3": 16}},
               "proxy": {"widths": {"block1": 16, "block2": 16, "block3": 16}}},
}
ZORUNLU_SAYISAL = ["egitim_sure_sn", "sure_gecerli", "epoch", "epoch_hyp", "adim", "ornek_gecis", "ornek_gecis_geri",
                   "flop_tahmini", "flop_egitim", "flop_tta", "flop_ileri_ornek", "param_sayisi", "num_classes",
                   "n_egitim", "n_deger", "seed", "tta_level", "baslangic_epoch", "bitis_epoch"]


def _aile(b):
    return "legacy" if b in LEGACY else ("muon" if b.endswith("muon") else "faster")


class F_KopruMiniKosum(unittest.TestCase):
    """Gerçek eğitim döngüsü (rakibin main()'i) CPU'da, çok küçük model/veri, <1 epoch."""

    @classmethod
    def setUpClass(cls):
        cls.kok = O.gecici_dizin("mini")
        cls.s100 = O.sentetik_veri(cls.kok, "cifar100", K=100, n_train=600, n_test=200, n_val=120)
        cls.s10 = O.sentetik_veri(cls.kok, "cifar10", K=10, n_train=400, n_test=100, n_val=50)
        cls.s200 = O.sentetik_veri(cls.kok, "tinyimagenet32", K=200, n_train=800, n_test=200, n_val=200)
        cls.sureler = {}

    def _kos(self, betik, veri="cifar100", bolum="val", seed=0, ekstra=(), hyp=None, beklenen_rc=0):
        rd = O.gecici_dizin(f"run_{betik}")
        s = {"cifar100": self.s100, "cifar10": self.s10, "tinyimagenet32": self.s200}[veri]
        r, sure = _kopru("--betik", betik, "--veri", veri, "--bolum", bolum, "--seed", seed, "--cihaz", "cpu",
                         "--cikti", rd, "--veri-kok", self.kok, "--split-json", s["split"],
                         "--hyp-json", json.dumps(hyp if hyp is not None else MINI_HYP[_aile(betik)]), *ekstra)
        vy = f"/{Path(ekstra[list(ekstra).index('--varyant') + 1]).stem}" if "--varyant" in ekstra else ""
        self.sureler[f"{betik}{vy}/{veri}/{bolum}/s{seed}"] = round(sure, 1)
        self.assertEqual(r.returncode, beklenen_rc, f"rc={r.returncode}\nSTDOUT:{r.stdout[-1500:]}\nSTDERR:{r.stderr[-3000:]}")
        return rd, r

    def _sema(self, rd, on, K, n_deger):
        m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        for k in [f"{on}_acc", f"{on}_acc_notta", f"{on}_nll", f"{on}_ece"] + ZORUNLU_SAYISAL:
            self.assertIn(k, m)
            self.assertIsInstance(m[k], (int, float), k)
            self.assertTrue(math.isfinite(m[k]), k)
        self.assertTrue(0 <= m[f"{on}_acc"] <= 1 and 0 <= m[f"{on}_acc_notta"] <= 1)
        self.assertEqual(m["sure_gecerli"], 0)
        self.assertTrue(m["cihaz"].startswith("cpu"))
        self.assertIn("threads=2", m["cihaz"])
        self.assertEqual(m["num_classes"], K)
        self.assertEqual(m["n_deger"], n_deger)
        self.assertLess(m["baslangic_epoch"], m["bitis_epoch"])
        datetime.fromisoformat(m["baslangic_iso"]); datetime.fromisoformat(m["bitis_iso"])
        self.assertGreater(m["flop_tahmini"], 0)
        self.assertAlmostEqual(m["epoch"], m["ornek_gecis"] / m["n_egitim"], places=9)
        self.assertIsInstance(m["alt_grup"], dict)
        self.assertTrue(0 < len(m["alt_grup"]) <= K)
        self.assertTrue(all(0 <= v <= 1 for v in m["alt_grup"].values()))
        diger = "test" if on == "val" else "val"
        self.assertFalse([k for k in m if k.startswith(diger + "_")], f"{diger}_ anahtarı sızmış")
        for k, v in m.items():  # düz sözlük: iç içe yalnız alt_grup
            if k != "alt_grup":
                self.assertNotIsInstance(v, (dict, list), k)
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        self.assertFalse(meta["cuda_baslatildi"])
        self.assertEqual(len(meta["port_sha256"]), 64)
        pr = torch.load(rd / ("preds.pt" if on == "val" else "preds_test.pt"))
        self.assertEqual(tuple(pr["logits_tta"].shape), (n_deger, K))
        self.assertEqual(len(pr["labels"]), n_deger)
        return m, pr

    def test_f1_airbench94_val_isinma_progress(self):
        rd, _ = self._kos("airbench94", ekstra=("--isinma", "--isinma-epoch", "0.25"))
        m, _ = self._sema(rd, "val", 100, 120)
        pr = json.loads((rd / "progress.json").read_text(encoding="utf-8"))
        self.assertIn("val_acc", pr); self.assertIn("adim", pr); self.assertIn("loss", pr)
        self.assertEqual(m["adim"], math.ceil(480 // 64 * MINI_EP))
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["isinma"])

    def test_f2_seed_bagli_ve_tekrar_uretilebilir(self):
        a, _ = self._kos("airbench94", seed=0)
        b, _ = self._kos("airbench94", seed=0)
        c, _ = self._kos("airbench94", seed=1)
        la = torch.load(a / "preds.pt")["logits_tta"]
        lb = torch.load(b / "preds.pt")["logits_tta"]
        lc = torch.load(c / "preds.pt")["logits_tta"]
        self.assertFalse(torch.equal(la, lc), "R5: farklı seed aynı logit — seed bağlı değil")
        self.assertTrue(torch.equal(la, lb), "aynı seed CPU'da farklı logit (determinizm)")

    def test_f3_legacy95_96(self):
        for b in ("airbench95", "airbench96"):
            with self.subTest(betik=b):
                rd, _ = self._kos(b)
                self._sema(rd, "val", 100, 120)

    def test_f4_muon_isinma(self):
        rd, _ = self._kos("airbench94_muon", ekstra=("--isinma",))
        m, _ = self._sema(rd, "val", 100, 120)
        self.assertEqual(m["adim"], math.ceil(0.5 * (480 // 64)))

    def test_f5_faster_isinma(self):
        rd, _ = self._kos("airbench96_faster", ekstra=("--isinma",))
        m, _ = self._sema(rd, "val", 100, 120)
        self.assertEqual(m["ornek_gecis_geri"], m["adim"] * 32)

    def test_f6_cifar10_test_muaf_ve_test_anahtari(self):
        rd, _ = self._kos("airbench94", veri="cifar10", bolum="test")
        m, _ = self._sema(rd, "test", 10, 100)
        self.assertIn("test_acc", m)
        self.assertFalse((rd / "preds.pt").exists())
        self.assertEqual(m["n_egitim"], 400)  # CIFAR-10 replikasyonu: tam train (val ayrımı yok)

    def test_f7_tinyimagenet_k200(self):
        rd, _ = self._kos("airbench94", veri="tinyimagenet32")
        self._sema(rd, "val", 200, 200)

    def test_f8_bilinmeyen_hyp_reddi(self):
        rd, r = self._kos("airbench94", hyp={"opt": {"label_smothing": 0.1}}, beklenen_rc=1)
        self.assertIn("bilinmeyen hyp", r.stderr)
        self.assertFalse((rd / "metrics.json").exists())

    def test_f9_varyant_h05_kopru_sema_ve_iz(self):
        """--varyant ile köprü: standart şema + varyant yolu/sha256 metrics.json'da, meta.port = varyant dosyası."""
        import hashlib
        hyp = json.loads(json.dumps(MINI_HYP["legacy"]))
        hyp["opt"]["head_lr_mult"] = 4.0
        rd, _ = self._kos("airbench94", ekstra=("--varyant", H05_YOL), hyp=hyp)
        m, _ = self._sema(rd, "val", 100, 120)
        self.assertEqual(m["varyant_dosya"], H05_YOL)
        self.assertEqual(m["varyant_sha256"], hashlib.sha256((O.WS / H05_YOL).read_bytes()).hexdigest())
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(meta["port"]).resolve(), (O.WS / H05_YOL).resolve())
        self.assertEqual(meta["port_sha256"], m["varyant_sha256"])
        self.assertEqual(Path(meta["ebeveyn_port"]).name, "airbench94.py")
        self.assertEqual(meta["hyp_etkin"]["opt"]["head_lr_mult"], 4.0)

    def test_f10_varyant_kopru_esdegerlik_ve_cutout(self):
        """Köprü üzerinden A-tipi: H05 (m=1 varsayılan) ve H06 (cutout=0 varsayılan) ebeveynle aynı seed'de aynı logit;
        H06 cutout=8 farklı (değişiklik devreye giriyor). Ebeveyn koşumunda varyant_ anahtarı yok (varsayılan şema)."""
        e, _ = self._kos("airbench94", seed=3)
        h5, _ = self._kos("airbench94", seed=3, ekstra=("--varyant", H05_YOL))
        h6, _ = self._kos("airbench94", seed=3, ekstra=("--varyant", H06_YOL))
        hyp = json.loads(json.dumps(MINI_HYP["legacy"]))
        hyp["aug"] = {"cutout": 8}
        h6c, _ = self._kos("airbench94", seed=3, ekstra=("--varyant", H06_YOL), hyp=hyp)
        hyp5 = json.loads(json.dumps(MINI_HYP["legacy"]))
        hyp5["opt"]["head_lr_mult"] = 4.0
        h5x, _ = self._kos("airbench94", seed=3, ekstra=("--varyant", H05_YOL), hyp=hyp5)
        me, _ = self._sema(e, "val", 100, 120)
        self.assertFalse([k for k in me if k.startswith("varyant")], "varsayılan koşumda varyant_ anahtarı olmamalı")
        self._sema(h6c, "val", 100, 120)
        L = {ad: torch.load(rd / "preds.pt")["logits_tta"] for ad, rd in (("e", e), ("h5", h5), ("h6", h6), ("h6c", h6c), ("h5x", h5x))}
        self.assertTrue(torch.equal(L["e"], L["h5"]), "H05 m=1 ebeveynden farklı logit")
        self.assertTrue(torch.equal(L["e"], L["h6"]), "H06 cutout=0 ebeveynden farklı logit")
        self.assertFalse(torch.equal(L["e"], L["h6c"]), "H06 cutout=8 ebeveynle bit-bit aynı — değişiklik devreye girmemiş")
        self.assertFalse(torch.equal(L["e"], L["h5x"]), "H05 m=4 ebeveynle bit-bit aynı — değişiklik devreye girmemiş")

    def test_f11_varyant_gecersiz_yol_reddi(self):
        """rakip/, ortak/, varyantlar/ kökü ve olmayan dosya → rc=2, veri okunmadan, metrics.json yok."""
        for yol in ("rakip/cifar10-airbench/legacy/airbench94.py", "varyantlar/ortak/airbench94.py",
                    "varyantlar/_varyant_uret.py", "varyantlar/H05_headlr/yok.py"):
            with self.subTest(yol=yol):
                rd = O.gecici_dizin("vred")
                r, _ = _kopru("--betik", "airbench94", "--veri", "cifar100", "--bolum", "val", "--seed", 0, "--cihaz", "cpu",
                              "--cikti", rd, "--varyant", yol, "--veri-kok", O.gecici_dizin("bos"))
                self.assertEqual(r.returncode, 2, r.stderr[-800:])
                self.assertIn("VARYANT", r.stderr)
                self.assertFalse((rd / "metrics.json").exists())

    def test_f12_isinma_birak_ayni_logit_ve_sema(self):
        """K3-KAL-TESHIS + şef kararı 2026-10-19 #2: ısınma bırakma VARSAYILAN; açık `--isinma-birak` (mevcut kuyruk satırları)
        varsayılanla AYNI davranır; `--isinma-tut` eski köprü davranışı (metrics'te isinma_birak yok, meta False). Üçü de aynı
        seed'de bit-bit aynı logit (bırakma sayısal sonucu değiştirmez)."""
        hyp = json.loads(json.dumps(MINI_HYP["legacy"]))
        ek = ("--isinma", "--isinma-epoch", "0.25")
        e, _ = self._kos("airbench94", seed=5, hyp=hyp, ekstra=ek)
        b, _ = self._kos("airbench94", seed=5, hyp=hyp, ekstra=ek + ("--isinma-birak",))
        t, _ = self._kos("airbench94", seed=5, hyp=hyp, ekstra=ek + ("--isinma-tut",))
        me, _ = self._sema(e, "val", 100, 120)
        mb, _ = self._sema(b, "val", 100, 120)
        mt, _ = self._sema(t, "val", 100, 120)
        self.assertEqual(me["isinma_birak"], 1)
        self.assertEqual(mb["isinma_birak"], 1)
        self.assertNotIn("isinma_birak", mt)
        meta = {ad: json.loads((d / "meta.json").read_text(encoding="utf-8")) for ad, d in (("e", e), ("b", b), ("t", t))}
        self.assertEqual([meta[x]["isinma_birak"] for x in "ebt"], [True, True, False])
        self.assertEqual([meta[x]["isinma_tut"] for x in "ebt"], [False, False, True])
        L = {ad: torch.load(d / "preds.pt")["logits_tta"] for ad, d in (("e", e), ("b", b), ("t", t))}
        self.assertTrue(torch.equal(L["e"], L["b"]) and torch.equal(L["e"], L["t"]),
                        "ısınma bırakma/tutma ölçülen koşumun sayısal sonucunu değiştirdi")
        for k in ("adim", "epoch", "flop_tahmini", "val_acc", "val_acc_notta"):
            self.assertEqual(me[k], mb[k], k)
            self.assertEqual(me[k], mt[k], k)
        rd = O.gecici_dizin("cakisma")
        r, _ = _kopru("--betik", "airbench94", "--veri", "cifar100", "--bolum", "val", "--seed", 0, "--cihaz", "cpu",
                      "--cikti", rd, "--isinma-birak", "--isinma-tut")
        self.assertEqual(r.returncode, 2)                                      # çelişkili bayraklar reddedilir

    def test_f14_dogruluk_gizle(self):
        """Hedef-val gizliliği (ON-KAYIT §1): --dogruluk-gizle → metrics/progress/meta/stdout'ta doğruluk/kayıp YOK, preds YOK,
        saglik_ok + dogruluk_gizli var; değerlendirme yine koşar (adım/epoch/FLOP aynı); epoch süreleri stdout'tan ayrıştırılır."""
        import butce_doldurucu as BD
        e, re_ = self._kos("airbench94", veri="tinyimagenet32", seed=2, ekstra=("--isinma", "--isinma-epoch", "0.5"),
                           hyp={**MINI_HYP["legacy"], "opt": {"train_epochs": 3, "batch_size": 64}})
        g, rg = self._kos("airbench94", veri="tinyimagenet32", seed=2,
                          ekstra=("--isinma", "--isinma-epoch", "0.5", "--dogruluk-gizle"),
                          hyp={**MINI_HYP["legacy"], "opt": {"train_epochs": 3, "batch_size": 64}})
        me = json.loads((e / "metrics.json").read_text(encoding="utf-8"))
        mg = json.loads((g / "metrics.json").read_text(encoding="utf-8"))
        yasak = [k for k in mg if k.startswith(("val_", "test_")) or k in ("alt_grup", "acc_preds_yeniden")]
        self.assertEqual(yasak, [])
        self.assertIs(mg["dogruluk_gizli"], True)
        self.assertIsInstance(mg["saglik_ok"], bool)
        self.assertEqual(mg["saglik_ok"], me["val_acc"] > 0.02)                 # aynı seed, aynı koşum → aynı karar
        for k in ("adim", "epoch", "flop_tahmini", "n_egitim", "n_deger", "tta_level"):
            self.assertEqual(me[k], mg[k], k)
        self.assertFalse((g / "preds.pt").exists())
        self.assertTrue((e / "preds.pt").exists())
        pr = json.loads((g / "progress.json").read_text(encoding="utf-8"))
        self.assertEqual(set(pr), {"adim", "epoch", "zaman", "kayip_nan"})
        self.assertEqual(pr["kayip_nan"], 0.0)
        meta = (g / "meta.json").read_text(encoding="utf-8")
        self.assertNotIn("val_acc", meta)
        self.assertTrue(json.loads(meta)["dogruluk_gizli"])
        tablo = [x for x in rg.stdout.splitlines() if x.startswith("|")]
        self.assertTrue(tablo and all("***" in x for x in tablo))               # ısınma + ölçülen + eval satırları maskeli
        self.assertNotRegex(rg.stdout, r"0\.\d{4}  \|  +0\.\d{4}")          # acc/loss sayı çifti basılmadı
        self.assertIn("val_acc=***", rg.stdout)
        self.assertNotIn("dogruluk_gizli", me)
        ep_e, ep_g = BD.epoch_sureleri(re_.stdout), BD.epoch_sureleri(rg.stdout)
        self.assertEqual(len(ep_g), 3)
        self.assertEqual(len(ep_e), len(ep_g))
        self.assertTrue(all(x > 0 for x in ep_g))

    def test_f13_teshis_bayraklari_cpu_yolunda_zararsiz(self):
        """--teshis-cudnn-benchmark meta'ya yazılır; --teshis-bellek-iz CPU yolunda iz dosyası açmaz (yalnız CUDA);
        CPU şemasına GPU bellek alanı sızmaz."""
        rd, _ = self._kos("airbench94", seed=0, ekstra=("--teshis-cudnn-benchmark", "0", "--teshis-bellek-iz"))
        m, _ = self._sema(rd, "val", 100, 120)
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        self.assertFalse(meta["cudnn_benchmark"])
        self.assertEqual(meta["teshis"]["cudnn_benchmark_bayrak"], 0)
        self.assertFalse(meta["teshis"]["bellek_iz"])
        self.assertFalse((rd / "bellek_iz.jsonl").exists())
        self.assertFalse((rd / "donanim_iz.jsonl").exists())
        self.assertFalse([k for k in m if k.startswith("gpu_") or k == "cudnn_benchmark"])


class F2_KonsolMaske(unittest.TestCase):
    setUpClass = classmethod(F_KopruMiniKosum.setUpClass.__func__)   # aynı sentetik veri; F testleri YENİDEN koşmaz
    _kos = F_KopruMiniKosum._kos
    """B2-hedef 'yalnız konsol maskesi' (şef kararı 2026-10-19): doğruluk yalnız metrics.json'da ve ilk 6 anahtarda DEĞİL
    (kosum.py BİTTİ özeti), stdout/progress maskeli, preds yok; değerler maskesiz koşumla aynı."""

    def test_f15_konsol_maske(self):
        hyp = {**MINI_HYP["legacy"], "opt": {"train_epochs": 3, "batch_size": 64}}
        e, re_ = self._kos("airbench94", veri="tinyimagenet32", seed=4, ekstra=("--isinma", "--isinma-epoch", "0.5"), hyp=hyp)
        m, rm = self._kos("airbench94", veri="tinyimagenet32", seed=4,
                          ekstra=("--isinma", "--isinma-epoch", "0.5", "--konsol-maske"), hyp=hyp)
        me = json.loads((e / "metrics.json").read_text(encoding="utf-8"))
        mm = json.loads((m / "metrics.json").read_text(encoding="utf-8"))
        ilk6 = list(mm)[:6]
        self.assertEqual(ilk6[0], "dogruluk_konsol_maskeli")
        self.assertFalse([k for k in ilk6 if "acc" in k or "nll" in k or k.endswith("_ece")], ilk6)
        for k in ("val_acc", "val_acc_notta", "val_nll", "val_ece", "alt_grup"):
            self.assertEqual(me[k], mm[k], k)                                     # değer AYNEN metrics'te
        self.assertEqual(list(me)[0], "val_acc")                                 # maskesiz şema değişmedi
        self.assertFalse((m / "preds.pt").exists())
        self.assertEqual(set(json.loads((m / "progress.json").read_text(encoding="utf-8"))), {"adim", "epoch", "zaman", "kayip_nan"})
        tablo = [x for x in rm.stdout.splitlines() if x.startswith("|")]
        self.assertTrue(tablo and all("***" in x for x in tablo))
        self.assertIn("val_acc=***", rm.stdout)
        self.assertNotIn(f"{me['val_acc']:.4f}", rm.stdout)
        import butce_doldurucu as BD
        self.assertEqual(len(BD.epoch_sureleri(rm.stdout)), 3)
        rd = O.gecici_dizin("maske_cakisma")
        r, _ = _kopru("--betik", "airbench94", "--veri", "cifar100", "--bolum", "val", "--seed", 0, "--cihaz", "cpu",
                      "--cikti", rd, "--konsol-maske", "--dogruluk-gizle")
        self.assertEqual(r.returncode, 2)


class G_Yapisal(unittest.TestCase):
    DEGISEN = {
        "legacy": {"CifarLoader", "make_net", "main"},
        "muon": {"CifarLoader", "ConvGroup", "CifarNet", "main", "hyp"},
        "faster": {"InfiniteCifarLoader", "make_net", "train_proxy", "main"},
    }

    def test_degismeyen_tanimlar_ayni(self):
        for b in BETIKLER:
            with self.subTest(betik=b):
                r = O.ust_duzey_tanimlar(O.rakip_kaynak(b))
                p = O.ust_duzey_tanimlar((O.ORTAK / f"{b}.py").read_text(encoding="utf-8"))
                degisen = self.DEGISEN[_aile(b)]
                for ad, dump in r.items():
                    if ad in degisen or ad == "code":
                        continue
                    self.assertIn(ad, p, f"{ad} portta yok")
                    self.assertEqual(dump, p[ad], f"{b}: '{ad}' rakipten farklı (beklenmeyen değişiklik)")
                fazla = set(p) - set(r) - {"hyp"}
                self.assertEqual(fazla, set(), f"portta fazladan tanım: {fazla}")
                gercek_degisen = {ad for ad in r if ad in p and r[ad] != p[ad]}
                self.assertTrue(gercek_degisen <= degisen, gercek_degisen - degisen)

    def test_portlar_uretici_ciktisiyla_ayni(self):
        sys.path.insert(0, str(O.ORTAK))
        uret = importlib.import_module("_port_uret")
        for port in uret.PORTLAR:
            with self.subTest(port=port):
                cikti, diff = uret.uret(port)
                self.assertEqual((O.ORTAK / port).read_bytes(), cikti.encode("utf-8"))
                self.assertEqual((O.ORTAK / f"{port}.diff").read_bytes(), diff.encode("utf-8"))

    def test_rakip_pin_ve_temiz(self):
        head = (O.RAKIP / ".git" / "HEAD").read_text().strip()
        self.assertEqual(head, "4c1b6d1e3889b037efadcfd5c0ea65b246592362")
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(O.RAKIP), "status", "--porcelain"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "", f"rakip çalışma ağacı kirli (R2): {r.stdout}")


class H_Termal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import termal_denetim as td
        cls.td = td
        cls.d = O.gecici_dizin("termal")
        cls.T0 = datetime(2026, 10, 13, 10, 0, 0).timestamp()
        satir = []
        for i in range(0, 31):  # T0 .. T0+300, 10 sn
            t = cls.T0 + 10 * i
            if 200 <= 10 * i <= 260:
                continue  # boşluk (bekçi ölü)
            durum = "DURAKLATILDI" if 10 * i in (150, 160) else ("PIL" if 10 * i == 290 else "NORMAL")
            satir.append(f"{datetime.fromtimestamp(t).isoformat(timespec='seconds')},60.0,55.0,90.0,50.0,1,80,1,{durum}")
        cls.csv = cls.d / "termal_log.csv"
        cls.csv.write_text(",".join(td.BEKLENEN_BASLIK) + "\n" + "\n".join(satir) + "\n", encoding="utf-8")

    def _d(self, a, b, **kw):
        return self.td.denetle(self.T0 + a, self.T0 + b, self.csv, **kw)

    def test_normal_gecerli(self):
        r = self._d(20, 60)
        self.assertEqual((r["termal_durum"], r["sure_gecerli"]), ("GECERLI", 1))

    def test_aski_icinde_gecersiz(self):
        r = self._d(100, 155)
        self.assertEqual((r["termal_durum"], r["sure_gecerli"]), ("GECERSIZ_ASKI", 0))

    def test_askidan_once_biten_gecerli(self):
        # askı 140'taki yinelemede başladı (satır 150'de görünür); koşum 139'da bitti → etkilenmedi
        self.assertEqual(self._d(125, 139)["termal_durum"], "GECERLI")

    def test_bitis_sonrasi_gorunen_aski_gecersiz(self):
        # koşum 141'de bitti; 140'ta başlayan askı onu dondurmuş olabilir → 150 satırı pencereye girer
        self.assertEqual(self._d(125, 141)["termal_durum"], "GECERSIZ_ASKI")

    def test_pil_gecersiz(self):
        self.assertEqual(self._d(275, 285)["termal_durum"], "GECERSIZ_ASKI")

    def test_bosluk_dogrulanamadi(self):
        self.assertEqual(self._d(210, 230)["termal_durum"], "DOGRULANAMADI")
        self.assertEqual(self._d(185, 280)["termal_durum"], "DOGRULANAMADI")

    def test_log_sonu_ve_dosya_yok(self):
        self.assertEqual(self._d(295, 305)["termal_durum"], "DOGRULANAMADI")
        r = self.td.denetle(self.T0, self.T0 + 5, self.d / "yok.csv")
        self.assertEqual((r["termal_durum"], r["sure_gecerli"]), ("DOGRULANAMADI", 0))

    def test_bozuk_baslik(self):
        y = self.d / "bozuk.csv"
        y.write_text("a,b\n1,2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.td.oku_log(y)

    def test_yeniden_cli(self):
        kok = O.gecici_dizin("yeniden")
        rd = kok / "runs" / "x_s0"
        rd.mkdir(parents=True)
        (rd / "metrics.json").write_text(json.dumps({"cihaz": "cuda:0 / X", "baslangic_epoch": self.T0 + 100,
                                                     "bitis_epoch": self.T0 + 155}), encoding="utf-8")
        r = subprocess.run([PY, str(O.WS / "scripts" / "termal_denetim.py"), "yeniden", "--kok", str(kok), "--csv", str(self.csv)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads((rd / "termal_denetim.json").read_text(encoding="utf-8"))["termal_durum"], "GECERSIZ_ASKI")

    def test_p25_gercek_log_salt_okunur_ayristirma(self):
        yol = self.td.VARSAYILAN_CSV
        if not yol.exists():
            self.skipTest("P25 termal_log.csv yok")
        mt = yol.stat().st_mtime_ns
        satirlar = self.td.oku_log(yol)
        self.assertGreater(len(satirlar), 0)
        self.assertTrue({d for _, d in satirlar} <= {"NORMAL", "DURAKLATILDI", "PIL"})
        self.assertGreaterEqual(yol.stat().st_mtime_ns, mt)  # biz yazmadık (yalnız bekçi ekler)


I_MINI = {"opt": {"train_epochs": 1.5, "batch_size": 64}, "net": {"widths": {"block1": 16, "block2": 16, "block3": 16}}}


def _durum(sd):
    return {k: v.detach().clone() for k, v in sd.items()}


def _ic_kos(mod, seed, override=None):
    """mod.main()'i süreç içinde CPU'da koşturur: hyp = varsayılan ⊕ I_MINI ⊕ override (geçici, sonra geri yüklenir).
    Dönüş: _po.SON kopyası + '_donus' (main'in dönüşü) + '_epochlar' [(epoch, train_loss, val_acc)]."""
    import contextlib
    import io
    eski_hyp, eski_yaz = mod.hyp, mod.print_training_details
    epochlar = []

    def yaz(v, is_final_entry):
        if not is_final_entry:
            epochlar.append((v.get("epoch"), v.get("train_loss"), v.get("val_acc")))

    try:
        mod.hyp = _po.hyp_birlestir(_po.hyp_birlestir(eski_hyp, I_MINI), override or {})
        mod.print_training_details = yaz
        torch.manual_seed(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            donus = mod.main(seed)
    finally:
        mod.hyp, mod.print_training_details = eski_hyp, eski_yaz
    S = dict(_po.SON)
    S.update(_donus=donus, _epochlar=epochlar)
    return S


class I_Varyantlar(unittest.TestCase):
    """K4 varyantları (H05/H06) ve H07 ölçüm akışı — süreç içi, CPU, sentetik CIFAR-100 (480 eğitim / 120 val),
    genişlik 16, batch 64, 1.5 epoch (11 adım: lookahead 5, 10 ve son decay=1.0)."""

    @classmethod
    def setUpClass(cls):
        cls.kok = O.gecici_dizin("varyant")
        cls.s = O.sentetik_veri(cls.kok, "cifar100", K=100, n_train=600, n_test=200, n_val=120)

    def setUp(self):
        _sifirla_ayar(veri="cifar100", bolum="val", veri_kok=str(self.kok), split_yolu=str(self.s["split"]))

    def tearDown(self):
        _sifirla_ayar()

    def _agirlik_esit(self, a, b):
        sa, sb = a.state_dict(), b.state_dict()
        self.assertEqual(list(sa), list(sb))
        return all(torch.equal(sa[k], sb[k]) for k in sa)

    # ---------------- H05 ----------------
    def test_varyant_h05_carpan1_ebeveynle_bit_bit_ayni(self):
        """A-tipi: head_lr_mult=1.0 (varsayılan) → ebeveyn airbench94 ile aynı seed'de her epoch kaybı/val_acc'ı,
        final ağırlıkları ve TTA doğruluğu bit-bit aynı."""
        ebeveyn, var = O.port_modul("airbench94"), _varyant_modul(H05_YOL)
        self.assertEqual(var.hyp["opt"]["head_lr_mult"], 1.0)
        self.assertEqual({k: v for k, v in var.hyp["opt"].items() if k != "head_lr_mult"}, ebeveyn.hyp["opt"])
        a, b = _ic_kos(ebeveyn, 7), _ic_kos(var, 7)
        self.assertGreaterEqual(a["current_steps"], 10, "en az iki lookahead adımı kapsanmalı")
        self.assertEqual(a["current_steps"], b["current_steps"])
        self.assertEqual(a["_epochlar"], b["_epochlar"], "epoch başına train_loss/val_acc farklı")
        self.assertTrue(self._agirlik_esit(a["model"], b["model"]), "final ağırlıklar farklı")
        self.assertEqual(a["_donus"], b["_donus"])
        ga, gb = a["optimizer"].param_groups, b["optimizer"].param_groups
        self.assertEqual((len(ga), len(gb)), (2, 3))
        self.assertEqual(gb[2]["initial_lr"], ga[1]["initial_lr"])
        self.assertEqual(gb[2]["weight_decay"], ga[1]["weight_decay"])

    def test_varyant_h05_head_grubu_lr_dogru(self):
        """m=4: head (model[7].weight) yalnız 3. grupta, initial_lr = m·lr, weight_decay = wd/(m·lr) (adım başına lr·wd
        ebeveynle aynı), diğer gruplar ebeveynle aynı; param kümesi ebeveynle aynı; ağırlıklar ebeveynden farklı."""
        ebeveyn, var = O.port_modul("airbench94"), _varyant_modul(H05_YOL)
        with self.assertRaises(KeyError):  # ebeveyne yanlışlıkla verilen çarpan sessizce yutulmaz
            _po.hyp_birlestir(ebeveyn.hyp, {"opt": {"head_lr_mult": 4.0}})
        m = 4.0
        a, b = _ic_kos(ebeveyn, 7), _ic_kos(var, 7, {"opt": {"head_lr_mult": m}})
        model, g, ge = b["model"], b["optimizer"].param_groups, a["optimizer"].param_groups
        lr, wd = b["lr"], b["wd"]
        self.assertEqual((lr, wd), (a["lr"], a["wd"]))
        self.assertEqual(len(g), 3)
        self.assertEqual(len(g[2]["params"]), 1)
        self.assertIs(g[2]["params"][0], model[7].weight)
        self.assertFalse(any(p is model[7].weight for p in g[0]["params"] + g[1]["params"]))
        self.assertTrue(math.isclose(g[2]["initial_lr"], m * lr, rel_tol=1e-12))
        self.assertTrue(math.isclose(g[2]["weight_decay"] * g[2]["initial_lr"], wd, rel_tol=1e-12))
        for i in (0, 1):
            self.assertEqual((g[i]["initial_lr"], g[i]["weight_decay"]), (ge[i]["initial_lr"], ge[i]["weight_decay"]))
        # LambdaLR çizelgesi bütün gruplarda aynı oran
        self.assertTrue(math.isclose(g[2]["lr"] / g[2]["initial_lr"], g[1]["lr"] / g[1]["initial_lr"], rel_tol=1e-12))
        ad = {id(p): k for k, p in model.named_parameters()}
        ad_e = {id(p): k for k, p in a["model"].named_parameters()}
        self.assertEqual(sorted(ad[id(p)] for p in g[1]["params"] + g[2]["params"]),
                         sorted(ad_e[id(p)] for p in ge[1]["params"]))
        self.assertEqual(sorted(ad[id(p)] for p in g[0]["params"]), sorted(ad_e[id(p)] for p in ge[0]["params"]))
        self.assertFalse(torch.equal(a["model"][7].weight, model[7].weight), "m=4 ebeveynle aynı head — değişiklik devrede değil")

    # ---------------- H06 ----------------
    def test_varyant_h06_cutout0_ve_anahtarsiz_ebeveynle_ayni_batchler(self):
        """cutout=0 ve cutout anahtarı yok → 3 epoch boyunca (çevirme dönüşümlü) her batch ebeveyn yükleyicisiyle bit-bit
        aynı (RNG tüketimi dahil). Not: cutout=None desteklenmez (airbench96 kodu birebir; None > 0 → TypeError)."""
        ebeveyn, var = O.port_modul("airbench94"), _varyant_modul(H06_YOL)
        aug_e = dict(ebeveyn.hyp["aug"])
        self.assertEqual(var.hyp["aug"], {**aug_e, "cutout": 0})

        def batchler(mod, aug):
            torch.manual_seed(5)
            L = mod.CifarLoader("x", train=True, batch_size=64, aug=aug)
            return [(x.clone(), y.clone()) for _ in range(3) for x, y in L]

        ref = batchler(ebeveyn, aug_e)
        for aug in ({**aug_e, "cutout": 0}, dict(aug_e)):
            with self.subTest(aug=aug):
                out = batchler(var, aug)
                self.assertEqual(len(out), len(ref))
                for (x1, y1), (x2, y2) in zip(ref, out):
                    self.assertTrue(torch.equal(x1, x2) and torch.equal(y1, y2))

    def test_varyant_h06_kare_maske_sxs(self):
        """cutout=s → her eğitim görüntüsünde tam s×s bitişik kare, bütün kanallar 0; karenin dışı değişmez; konum rastgele."""
        var = _varyant_modul(H06_YOL)
        for s in (4, 8, 12):
            with self.subTest(s=s):
                L = var.CifarLoader("x", train=True, batch_size=64, aug={"cutout": s}, shuffle=False, drop_last=False)
                L.images = torch.ones_like(L.images)  # normalize sonrası her kanal ≠ 0 → sıfırlar yalnız cutout'tan
                ref = L.normalize(L.images)
                self.assertTrue(bool((ref != 0).all()))
                torch.manual_seed(3)
                out = torch.cat([x for x, _ in L])
                self.assertEqual(out.shape, ref.shape)
                z = out == 0
                zc = z.all(1)
                self.assertTrue(torch.equal(z.any(1), zc), "maske kanallar arasında aynı değil")
                self.assertTrue(bool((zc.sum((1, 2)) == s * s).all()))
                sat, sut = zc.any(2), zc.any(1)
                self.assertTrue(bool((sat.sum(1) == s).all()) and bool((sut.sum(1) == s).all()))
                self.assertTrue(torch.equal(zc, sat[:, :, None] & sut[:, None, :]))
                for v in (sat, sut):  # bitişik: ilk True'dan itibaren s ardışık
                    bas = v.float().argmax(1)
                    self.assertTrue(all(bool(v[i, b:b + s].all()) for i, b in enumerate(bas.tolist())))
                self.assertTrue(torch.equal(out[~z], ref[~z]))
                self.assertGreater(len(set(sat.float().argmax(1).tolist())), 1, "kare konumu rastgele değil")

    def test_varyant_h06_yalniz_egitim_batchleri(self):
        """Gerçek main(): batch_cutout yalnız eğitim yükleyicisinde, epoch başına bir kez, eğitim kümesi boyutunda
        çağrılır; değerlendirme yükleyicisi aug almaz. cutout=0 → ebeveynle bit-bit aynı eğitim; cutout=8 → farklı."""
        ebeveyn, var = O.port_modul("airbench94"), _varyant_modul(H06_YOL)
        orj, cagri = var.batch_cutout, []

        def say(inputs, size):
            cagri.append((inputs.shape[0], size))
            return orj(inputs, size)

        var.batch_cutout = say
        try:
            c = _ic_kos(var, 9, {"aug": {"cutout": 8}})
        finally:
            var.batch_cutout = orj
        n_eg = len(self.s["train_idx"])
        self.assertEqual(cagri, [(n_eg, 8)] * math.ceil(I_MINI["opt"]["train_epochs"]))
        self.assertEqual(c["test_loader"].aug, {})
        self.assertEqual(c["train_loader"].aug["cutout"], 8)
        self.assertEqual(len(c["test_loader"].images), len(self.s["val_idx"]))
        a, b = _ic_kos(ebeveyn, 9), _ic_kos(var, 9)
        self.assertTrue(self._agirlik_esit(a["model"], b["model"]), "cutout=0 eğitimi ebeveynden farklı")
        self.assertEqual(a["_epochlar"], b["_epochlar"])
        self.assertFalse(self._agirlik_esit(a["model"], c["model"]), "cutout=8 ebeveynle aynı — değişiklik devrede değil")

    # ---------------- H07 ----------------
    def test_varyant_h07_notta_final_modelden(self):
        """Köprünün val_acc_notta'sı (= SON['val_acc']) son epoch'un TTA'sız değerlendirmesidir; bu değerlendirme
        lookahead'in tek decay=1.0 kopyasından SONRA, final TTA değerlendirmesiyle AYNI ağırlıklarla yapılır (final model).
        tta_level=0'da köprünün val_acc'ı = val_acc_notta."""
        self.assertIn('acc_notta_rapor = float(S["val_acc"])', O.KOPRU.read_text(encoding="utf-8"))
        ebeveyn = O.port_modul("airbench94")
        orj_ev, orj_up = ebeveyn.evaluate, ebeveyn.LookaheadState.update
        olay = []

        def ev(model, loader, tta_level=0):
            acc = orj_ev(model, loader, tta_level)
            olay.append(("eval", tta_level, _durum(model.state_dict()), acc))
            return acc

        def up(self_, net, decay):
            orj_up(self_, net, decay)
            olay.append(("la", float(decay), _durum(net.state_dict()), _durum(self_.net_ema)))

        ebeveyn.evaluate, ebeveyn.LookaheadState.update = ev, up
        try:
            S = _ic_kos(ebeveyn, 11)
            olay2 = len(olay)
            S0 = _ic_kos(ebeveyn, 11, {"net": {"tta_level": 0}})
        finally:
            ebeveyn.evaluate, ebeveyn.LookaheadState.update = orj_ev, orj_up
        olay = olay[:olay2]
        tam = [i for i, o in enumerate(olay) if o[0] == "la" and o[1] == 1.0]
        self.assertEqual(len(tam), 1, "decay=1.0 tam kopya tam bir kez olmalı")
        i_tam = tam[0]
        self.assertFalse([o for o in olay[i_tam + 1:] if o[0] == "la"], "decay=1.0'dan sonra lookahead olmamalı")
        evler = [i for i, o in enumerate(olay) if o[0] == "eval"]
        i_tta = evler[-1]
        i_notta = evler[-2]
        self.assertEqual(olay[i_tta][1], ebeveyn.hyp["net"]["tta_level"])
        self.assertEqual(olay[i_notta][1], 0)
        self.assertTrue(i_tam < i_notta < i_tta, f"sıra: decay1={i_tam} notta={i_notta} tta={i_tta}")
        self.assertEqual(len(evler), math.ceil(I_MINI["opt"]["train_epochs"]) + 1)
        self.assertEqual(olay[i_notta][3], S["val_acc"], "köprünün okuduğu val_acc son TTA'sız değerlendirme değil")
        self.assertEqual(S["_epochlar"][-1][0], math.ceil(I_MINI["opt"]["train_epochs"]) - 1)
        w_tam, ema = olay[i_tam][2], olay[i_tam][3]
        final = _durum(S["model"].state_dict())
        for k, v in final.items():
            self.assertTrue(torch.equal(olay[i_notta][2][k], v), f"notta değerlendirmesi final ağırlıkla değil: {k}")
            self.assertTrue(torch.equal(olay[i_tta][2][k], v), f"TTA değerlendirmesi final ağırlıkla değil: {k}")
            self.assertTrue(torch.equal(w_tam[k], v), f"decay=1.0 sonrası ağırlık final değil: {k}")
            if v.dtype in (torch.half, torch.float):
                self.assertTrue(torch.equal(ema[k], v), f"final model lookahead kopyası değil: {k}")
        self.assertEqual(orj_ev(S["model"], S["test_loader"], 0), S["val_acc"])
        self.assertEqual(S0["_donus"], S0["val_acc"], "tta_level=0'da val_acc ≠ val_acc_notta")

    # ---------------- yapısal ----------------
    def test_varyant_dosyalari_uretici_ciktisi_ve_yapisal(self):
        """Varyant dosyaları _varyant_uret.py çıktısıyla bayt-bayt aynı; ebeveyn porttan yalnız beklenen tanımlar
        farklı; H06'nın iki fonksiyonu rakip legacy/airbench96.py ile AST-aynı."""
        sys.path.insert(0, str(O.WS / "varyantlar"))
        uret = importlib.import_module("_varyant_uret")
        for hedef in uret.URETIM:
            with self.subTest(hedef=hedef):
                cikti, diff = uret.uret(hedef)
                yol = O.WS / "varyantlar" / hedef
                self.assertEqual(yol.read_bytes(), cikti.encode("utf-8"))
                self.assertEqual(yol.with_name(yol.name + ".diff").read_bytes(), diff.encode("utf-8"))
        e = O.ust_duzey_tanimlar((O.ORTAK / "airbench94.py").read_text(encoding="utf-8"))
        r96 = O.ust_duzey_tanimlar(O.rakip_kaynak("airbench96"))
        beklenen = {H05_YOL: {"hyp", "main"},
                    H06_YOL: {"hyp", "CifarLoader", "make_random_square_masks", "batch_cutout"}}
        for yol, kume in beklenen.items():
            with self.subTest(varyant=yol):
                v = O.ust_duzey_tanimlar((O.WS / yol).read_text(encoding="utf-8"))
                self.assertEqual({k for k in set(e) | set(v) if e.get(k) != v.get(k)}, kume)
        v6 = O.ust_duzey_tanimlar((O.WS / H06_YOL).read_text(encoding="utf-8"))
        for ad in ("make_random_square_masks", "batch_cutout"):
            self.assertEqual(v6[ad], r96[ad], f"{ad} rakip airbench96'dan farklı")


class J_BellekTeshis(unittest.TestCase):
    """K3-KAL-TESHIS ölçüm yardımcıları (saf fonksiyonlar; alt süreç/GPU yok)."""

    def test_typeperf_ayristir(self):
        import rakip_kos
        metin = ('"(PDH-CSV 4.0)","\\\\M\\GPU Process Memory(pid_77_luid_0x0_0xA_phys_0)\\Dedicated Usage",'
                 '"\\\\M\\GPU Process Memory(pid_77_luid_0x0_0xB_phys_0)\\Dedicated Usage",'
                 '"\\\\M\\GPU Process Memory(pid_77_luid_0x0_0xB_phys_0)\\Shared Usage",'
                 '"\\\\M\\GPU Process Memory(pid_770_luid_0x0_0xB_phys_0)\\Shared Usage",'
                 '"\\\\M\\GPU Adapter Memory(luid_0x0_0xB_phys_0)\\Dedicated Usage"\n'
                 f'"10/19/2026 02:13:21.562","0","{3 * 2**20}","{2**20}","{5 * 2**20}","{6 * 2**20}"\n')
        r = rakip_kos.typeperf_ayristir(metin, 77)
        self.assertAlmostEqual(r["surec_ozel_mb"], 3.0)
        self.assertAlmostEqual(r["surec_paylasim_mb"], 1.0)   # pid_770 karışmaz
        self.assertAlmostEqual(r["adaptor"]["luid_0x0_0xB_phys_0"]["ozel_mb"], 6.0)
        self.assertIsNone(rakip_kos.typeperf_ayristir('"(PDH-CSV 4.0)"\n', 77))

    def test_son_isinma_verisini_tutar_birakinca_serbest(self):
        """Köprü P6 (_po.kaydet) main()'in yerellerini SON'da tutar → ısınmanın eğitim verisi (images + proc_images) bir
        sonraki main() boyunca canlı kalır (K3-KAL-TESHIS bellek bulgusu). SON.clear()+gc (= --isinma-birak) sonrası
        başka referans kalmaz → veri tensörleri serbest."""
        import gc
        import weakref
        kok = O.gecici_dizin("birak")
        s = O.sentetik_veri(kok, "cifar100", K=100, n_train=600, n_test=200, n_val=120)
        _sifirla_ayar(veri="cifar100", bolum="val", veri_kok=str(kok), split_yolu=str(s["split"]))
        try:
            S = _ic_kos(O.port_modul("airbench94"), 3)
            refs = [weakref.ref(S["train_loader"].images)] + [weakref.ref(v) for v in S["train_loader"].proc_images.values()]
            refs.append(weakref.ref(S["test_loader"].images))
            self.assertGreaterEqual(len(refs), 5)   # images + norm/flip/pad + test
            del S
            gc.collect()
            self.assertTrue(all(r() is not None for r in refs), "P6 SON yükleyicileri tutmuyor (bulgu varsayımı yanlış)")
            _po.SON.clear()
            gc.collect()
            self.assertTrue(all(r() is None for r in refs), "SON bırakıldıktan sonra ısınma verisi hâlâ canlı")
        finally:
            _sifirla_ayar()

    def test_varsayilan_argumanlar_eski_davranis(self):
        import rakip_kos
        a = rakip_kos.arguman(["--betik", "airbench94", "--veri", "cifar100", "--bolum", "val", "--seed", "0",
                               "--cihaz", "cpu", "--cikti", "x"])
        self.assertTrue(a.isinma_birak)        # şef kararı 2026-10-19 #2: varsayılan AÇIK
        self.assertFalse(a.isinma_tut)
        self.assertFalse(a.dogruluk_gizle)
        self.assertIsNone(a.teshis_cudnn_benchmark)
        self.assertFalse(a.teshis_bellek_iz)
        b = rakip_kos.arguman(["--betik", "airbench94", "--veri", "cifar100", "--bolum", "val", "--seed", "0",
                               "--cihaz", "cpu", "--cikti", "x", "--isinma-birak"])
        self.assertEqual(vars(a), vars(b))     # mevcut kuyruk satırları (açık --isinma-birak) = yeni varsayılan
        t = rakip_kos.arguman(["--betik", "airbench94", "--veri", "cifar100", "--bolum", "val", "--seed", "0",
                               "--cihaz", "cpu", "--cikti", "x", "--isinma-tut"])
        self.assertFalse(t.isinma_birak)

    def test_gizli_degiskenler(self):
        import rakip_kos
        v = {"epoch": 3, "train_loss": 1.2, "train_acc": 0.5, "val_acc": 0.4, "tta_val_acc": None,
             "total_time_seconds": 12.5, "run": None}
        g = rakip_kos.gizli_degiskenler(v, ["run   ", "epoch", "train_loss", "train_acc", "val_acc", "tta_val_acc",
                                            "total_time_seconds"])
        self.assertEqual(g, {**v, "train_loss": "***", "train_acc": "***", "val_acc": "***"})
        self.assertEqual(v["val_acc"], 0.4)    # orijinal yereller değişmez


if __name__ == "__main__":
    unittest.main(verbosity=2)

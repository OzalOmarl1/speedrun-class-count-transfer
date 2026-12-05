# -*- coding: utf-8 -*-
"""
B1 (ResNet-18, uoguelph-mlrg/Cutout@287f934e) GPU'SUZ birim testleri (CPU, sentetik veri, threads=2, BelowNormal,
CUDA_VISIBLE_DEVICES=""). Grup J:
  J1 veri sözleşmesi / split / normalizasyon sızıntısızlığı / GPU-yerleşik augmentation (kırpma, çevirme, Cutout)
  J2 test kilidi reddi (b1_kos CLI, rc=3, veri/torch okunmadan) + kip argüman denetimi
  J3 model: rakip dosyasından doğrudan, parametre sayısı (K=10/100), FLOP
  J4 sabit-saniye adım planı ve bütçe bekçisi (sahte süre ölçerle)
  J5 LR çizelgeleri (uzun = kaynak MultiStep; sabit lineer / oranlı MultiStep)
  J6 köprü mini koşumları (CPU): metrics.json şeması, preds, progress, EĞİTİLDİ (≠ başlangıç), seed determinizmi, sabit kip
  J7 yapısal: rakip pin + temiz ağaç + lisans; kaynak reçete sabitleri train.py'den AST ile = b1_egitim.KAYNAK
Koşturma: python scripts/testler/calistir_b1.py   (SONUC_B1.md yazar)
"""
import ast
import json
import math
import os
import random
import subprocess
import sys
import time
import unittest
import warnings
from datetime import datetime
from pathlib import Path

import ortak as O  # torch'tan önce (CUDA gizle, öncelik, threads)
import torch

_po = O._po
B1DIR = O.WS / "varyantlar" / "b1"
if str(B1DIR) not in sys.path:
    sys.path.insert(0, str(B1DIR))
import b1_egitim as E  # noqa: E402
import b1_model as M  # noqa: E402

PY = sys.executable
KOPRU_B1 = O.WS / "scripts" / "b1_kos.py"
CUTOUT = O.WS / "rakip" / "Cutout"
PIN = "287f934ea5fa00d4345c2cccecf3552e2b1c33e3"
ZORUNLU_SAYISAL = ["egitim_sure_sn", "sure_gecerli", "epoch", "adim", "adim_plan", "ornek_gecis", "flop_tahmini",
                   "flop_egitim", "flop_tta", "flop_ileri_ornek", "param_sayisi", "num_classes", "n_egitim", "n_deger",
                   "seed", "tta_level", "kisaltilmis", "sure_rapor_disi", "baslangic_epoch", "bitis_epoch"]


def _sifirla_ayar(**kw):
    _po.AYAR.update(veri="cifar100", bolum="val", egitim_kumesi=None, veri_kok=None, split_yolu=None,
                    cihaz="cpu", norm="egitim", derle=False, num_classes=None, isinma_rastgele_etiket=False)
    _po.AYAR.update(kw)
    _po._ONBELLEK.clear()
    _po._NORM.clear()


def _kopru(*args, timeout=600):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    t = time.time()
    r = subprocess.run([PY, str(KOPRU_B1), *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=timeout)
    return r, time.time() - t


# ───────────────────────── J1 ─────────────────────────
class J1_VeriSozlesmesi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok = O.gecici_dizin("b1veri")
        cls.s = O.sentetik_veri(cls.kok, "cifar100", K=100, n_train=300, n_test=80, n_val=60, val_parlak=True)

    def _veri(self, bolum="val", egitim_kumesi=None, norm="egitim", cutout=0):
        _sifirla_ayar(bolum=bolum, egitim_kumesi=egitim_kumesi, veri_kok=self.kok, split_yolu=self.s["split"], norm=norm)
        eg, dg, bilgi = _po.alt_kumeler()
        mean, std = _po.norm_istat(torch.tensor(M.KAYNAK_MEAN), torch.tensor(M.KAYNAK_STD))
        return E.GpuVeri(eg, dg, mean, std, "cpu", cutout=cutout), eg, dg, bilgi, mean, std

    def test_val_split_ayrik_ve_etiketler(self):
        v, eg, dg, bilgi, _, _ = self._veri()
        self.assertEqual(v.n, len(self.s["train_idx"]))
        self.assertEqual(v.n_deger, len(self.s["val_idx"]))
        self.assertEqual(eg["idx"].tolist(), self.s["train_idx"])
        self.assertEqual(dg["idx"].tolist(), self.s["val_idx"])
        self.assertFalse(set(eg["idx"].tolist()) & set(dg["idx"].tolist()))
        tr = torch.load(self.kok / "cifar100" / "train.pt")
        self.assertTrue(torch.equal(v.y, tr["labels"][self.s["train_idx"]]))
        self.assertTrue(torch.equal(v.dy, tr["labels"][self.s["val_idx"]]))
        self.assertEqual(bilgi["num_classes"], 100)

    def test_test_tam_ve_split(self):
        v, _, _, _, _, _ = self._veri("test", "tam")
        self.assertEqual((v.n, v.n_deger), (300, 80))
        v, _, _, _, _, _ = self._veri("test", "split")
        self.assertEqual((v.n, v.n_deger), (240, 80))

    def test_norm_egitimden_sizintisiz_ve_kaynak_sabitleri(self):
        _, eg, _, _, mean, std = self._veri()
        x = eg["images"].double().div(255).reshape(-1, 3)
        self.assertTrue(torch.allclose(mean.double(), x.mean(0), atol=1e-6))
        self.assertTrue(torch.allclose(std.double(), x.std(0), atol=1e-6))
        tum = torch.load(self.kok / "cifar100" / "train.pt")["images"].double().div(255).reshape(-1, 3)
        self.assertGreater(float((tum.mean(0) - mean.double()).abs().max()), 0.02, "val istatistiği sızmış olabilir")
        _, _, _, _, mk, sk = self._veri(norm="kaynak")
        # torchvision Normalize da Python listesini görüntünün dtype'ına (float32) çevirir → float32 karşılaştırması
        self.assertTrue(torch.equal(mk, torch.tensor(M.KAYNAK_MEAN, dtype=torch.float32)))
        self.assertTrue(torch.equal(sk, torch.tensor(M.KAYNAK_STD, dtype=torch.float32)))

    def test_dolgu_kirpma_piksel_uzayinda_sifir(self):
        v, eg, _, _, mean, std = self._veri()
        self.assertEqual(tuple(v.x_pad.shape), (240, 3, 40, 40))
        self.assertEqual(v.x_pad.dtype, torch.uint8)
        kenar = torch.ones(40, 40, dtype=torch.bool)
        kenar[4:36, 4:36] = False
        self.assertEqual(int(v.x_pad[:, :, kenar].max()), 0)
        idx = torch.arange(10)
        ham = eg["images"][:10].permute(0, 3, 1, 2)
        self.assertTrue(torch.equal(v.kirp(idx, torch.full((10,), 4), torch.full((10,), 4)), ham))
        oy, ox = torch.randint(0, 9, (10,)), torch.randint(0, 9, (10,))
        k = v.kirp(idx, oy, ox)
        for b in range(10):
            self.assertTrue(torch.equal(k[b], v.x_pad[b, :, oy[b]:oy[b] + 32, ox[b]:ox[b] + 32]))
        # dolgu normalizasyon SONRASI −mean/std olur (torchvision: Pad(0) → ToTensor → Normalize)
        x0 = v._norm(v.kirp(idx[:1], torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)))
        self.assertTrue(torch.allclose(x0[0, :, 0, 0], (-mean / std).float(), atol=1e-6))

    def test_augmentation_dagilimi_ve_cutout(self):
        v, _, _, _, _, _ = self._veri(cutout=8)
        g = torch.Generator().manual_seed(0)
        n = 4000
        idx = torch.randint(0, v.n, (n,), generator=torch.Generator().manual_seed(1))
        # kırpma ofsetleri {0..8}
        g2 = torch.Generator().manual_seed(5)
        oy = torch.randint(0, 2 * v.pad + 1, (n,), generator=g2)
        self.assertEqual(sorted(set(oy.tolist())), list(range(9)))
        # Cutout maskesi: kutu ≤ 8×8, iç bölgede tam 8×8, değer 0
        m = v.cutout_maske(n, g)
        sifir = (m[:, 0] == 0).sum((1, 2))
        self.assertLessEqual(int(sifir.max()), 64)
        self.assertEqual(int(sifir.max()), 64)
        self.assertGreater(int(sifir.min()), 0)  # merkez her zaman görüntü içinde → en az 4×4
        self.assertTrue(set(m.unique().tolist()) <= {0.0, 1.0})
        # eğitim batch'i: maskelenen pikseller normalize uzayda tam 0; çevirme oranı ≈ 0.5
        x, y = v.egitim_batch(idx[:512], torch.Generator().manual_seed(3))
        self.assertEqual(tuple(x.shape), (512, 3, 32, 32))
        self.assertTrue(x.is_contiguous(memory_format=torch.channels_last))
        sifir_piksel = (x == 0).all(1).sum((1, 2))
        self.assertTrue(bool((sifir_piksel >= 16).all()))
        v0, _, _, _, _, _ = self._veri(cutout=0)
        gA, gB = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
        xa, _ = v0.egitim_batch(idx[:2000], gA)
        oy = torch.randint(0, 9, (2000,), generator=gB); ox = torch.randint(0, 9, (2000,), generator=gB)
        duz = v0._norm(v0.kirp(idx[:2000], oy, ox))
        cev = torch.rand(2000, generator=gB) < 0.5
        self.assertTrue(torch.allclose(xa, torch.where(cev[:, None, None, None], duz.flip(3), duz)))
        self.assertTrue(0.45 < float(cev.float().mean()) < 0.55)
        self.assertEqual(int((xa == 0).all(1).sum()), 0, "cutout=0 iken sıfır kutu olmamalı")

    def test_degerlendirme_augmentasyonsuz(self):
        v, _, dg, _, mean, std = self._veri(cutout=8)
        x = v.deger_batch(0, v.n_deger)
        ref = (dg["images"].permute(0, 3, 1, 2).float() / 255 - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
        self.assertTrue(torch.allclose(x, ref, atol=1e-6))


# ───────────────────────── J2 ─────────────────────────
class J2_TestKilidi(unittest.TestCase):
    def test_kilitli_veriler_reddedilir(self):
        if (O.WS / "sonuclar" / "TEST_KILIDI_ACIK").exists():
            self.skipTest("TEST_KILIDI_ACIK mevcut — kilit açık, red sınanamaz")
        for kip in ("uzun", "sabit"):
            for veri in ("cifar100", "tinyimagenet32", "imagenet32_100"):
                with self.subTest(kip=kip, veri=veri):
                    rd = O.gecici_dizin("b1kilit")
                    ek = ("--sure-butcesi-sn", 30) if kip == "sabit" else ()
                    r, sure = _kopru("--kip", kip, "--veri", veri, "--bolum", "test", "--seed", 0, "--cihaz", "cpu",
                                     "--cikti", rd, "--egitim-kumesi", "split", "--veri-kok", O.gecici_dizin("bos"), *ek)
                    self.assertEqual(r.returncode, 3, r.stderr[-500:])
                    self.assertIn("TEST KİLİDİ", r.stderr)
                    self.assertFalse((rd / "metrics.json").exists())
                    self.assertLess(sure, 20, "kilit torch/veri okunmadan çalışmalı")

    def test_kip_arguman_denetimi(self):
        rd = O.gecici_dizin("b1arg")
        r, _ = _kopru("--kip", "sabit", "--veri", "cifar100", "--bolum", "val", "--seed", 0, "--cihaz", "cpu", "--cikti", rd)
        self.assertEqual(r.returncode, 2); self.assertIn("--sure-butcesi-sn", r.stderr)
        r, _ = _kopru("--kip", "uzun", "--veri", "cifar100", "--bolum", "val", "--seed", 0, "--cihaz", "cpu", "--cikti", rd,
                      "--sure-butcesi-sn", 10)
        self.assertEqual(r.returncode, 2)
        r, _ = _kopru("--kip", "sabit", "--veri", "cifar100", "--bolum", "val", "--seed", 0, "--cihaz", "cpu", "--cikti", rd,
                      "--sure-butcesi-sn", 10, "--epoch-sayisi", 3)
        self.assertEqual(r.returncode, 2)
        r, _ = _kopru("--veri", "cifar100", "--bolum", "val", "--seed", 0, "--cikti", rd)
        self.assertNotEqual(r.returncode, 0); self.assertIn("--kip", r.stderr)


# ───────────────────────── J3 ─────────────────────────
class J3_Model(unittest.TestCase):
    def test_rakip_dosyasindan_ve_parametre_sayisi(self):
        mod = M.rakip_resnet_modul()
        self.assertEqual(Path(mod.__file__).resolve(), (CUTOUT / "model" / "resnet.py").resolve())
        p100 = sum(p.numel() for p in M.resnet18(100).parameters())
        p10 = sum(p.numel() for p in M.resnet18(10).parameters())
        self.assertEqual(p10, 11_173_962)                 # CIFAR ResNet-18 (K=10), bilinen değer
        self.assertEqual(p100 - p10, 90 * 512 + 90)       # yalnız çıkış katmanı farkı
        self.assertEqual(p100, 11_220_132)                # ≈ 11.2 M (K3-PLAN §3)
        self.assertFalse((CUTOUT / "model" / "__pycache__").exists(), "rakip dizinine __pycache__ yazıldı")

    def test_ileri_cikis_channels_last(self):
        torch.manual_seed(0)
        m = M.resnet18(100).to(memory_format=torch.channels_last).eval()
        x = torch.randn(3, 3, 32, 32).to(memory_format=torch.channels_last)
        with torch.no_grad():
            y = m(x)
            y2 = m(x.contiguous())
        self.assertEqual(tuple(y.shape), (3, 100))
        self.assertTrue(torch.allclose(y, y2, atol=1e-4))

    def test_flop(self):
        f_i, f_ig = M.flop_say(100)
        self.assertTrue(1.0e9 < f_i < 1.25e9, f_i)       # K3-PLAN: 1.11 GFLOP/örnek ileri
        self.assertTrue(2.5 < f_ig / f_i < 3.5, f_ig / f_i)


# ───────────────────────── J4 ─────────────────────────
class _SahteSaat:
    """Sanal saat: adım fonksiyonu `t` ms ilerletir; anlik_ms senkronizasyon gerektirmez."""

    def __init__(self):
        self.ms = 0.0
        self.okuma = 0

    def anlik_ms(self):
        self.okuma += 1
        return self.ms


def _sahte_adim(saat, maliyet_ms, kayit):
    def adim(idx, lr):
        saat.ms += maliyet_ms
        kayit.append((int(idx.shape[0]), lr))
        return torch.tensor(1.0)
    return adim


class J4_SabitSaniyePlan(unittest.TestCase):
    def test_planla_adim(self):
        self.assertEqual(E.planla_adim(60.0, 2.0, 0.03125), 1856)        # (60−2)/2⁻⁵ tam
        self.assertEqual(E.planla_adim(10.0, 1.0, 0.25), 36)
        self.assertEqual(E.planla_adim(10.0, 1.0, 0.26), 34)              # ⌊34.6⌋
        for T, te, ta in ((5.0, 5.0, 0.1), (5.0, 6.0, 0.1), (5.0, 1.0, 0.0), (5.0, 1.0, -1.0),
                          (float("nan"), 1.0, 0.1), (5.0, 1.0, float("inf")), (1.0, 0.95, 0.1)):
            with self.subTest(T=T, te=te, ta=ta), self.assertRaises(ValueError):
                E.planla_adim(T, te, ta)

    def test_planla_adim_ortak_doldurucu_ile_ayni(self):
        """Süre tanımı birliği (B1 ↔ Φ_T, butce_doldurucu.py "ORTAK SÜRE TANIMI"): planla_adim ortak çekirdeği
        (adim_doldur) ÇAĞIRIR ve N≥1 bölgesinde ona eşittir; aynı (T, t_sabit, t_adim) için airbench yolunun
        (epoch_doldur → rakip ⌈ape·E⌉) adım sayısı B1'inkinden en çok 1 fazla; beklenen süreler T'nin iki yanında
        bir adım içinde (airbench [T, T+t̂), B1 (T−t̂, T])."""
        from unittest import mock
        import butce_doldurucu as BD
        self.assertIs(E._BD, BD)
        with mock.patch.object(BD, "adim_doldur", wraps=BD.adim_doldur) as m:
            self.assertEqual(E.planla_adim(60.0, 2.0, 0.03125), 1856)
        m.assert_called_once_with(60.0, 2.0, 0.03125)
        rng = random.Random(20261013)
        n_karsilastirma, farklar = 0, set()
        for _ in range(3000):
            T, ta = rng.uniform(2.0, 400.0), rng.choice([rng.uniform(1e-3, 0.5), 2.0 ** -rng.randint(3, 9)])
            te = rng.choice([0.0, rng.uniform(0.0, 0.6 * T)])
            n = BD.adim_doldur(T, te, ta)
            if n < 1:
                continue
            self.assertEqual(E.planla_adim(T, te, ta), n)
            tb = BD.KalibrasyonTablosu({"sema_surumu": 1, "durum": "OLCULMUS",
                                        "adim": [{"genislik_carpani": 1.0, "batch_size": 1024, "t_adim_sn": ta}],
                                        "sabit": [{"genislik_carpani": 1.0, "tta_level": 2, "n_deger": 5000, "t_sabit_sn": te}]})
            r = BD.epoch_doldur(T, tb, 1.0, 1024, 2, 45000, 5000)
            fark = r["adim_toplam"] - n
            self.assertIn(fark, (0, 1), (T, te, ta))
            farklar.add(fark)
            tol = 1e-9 * T
            self.assertTrue(T - ta - tol < te + ta * n <= T + tol, (T, te, ta, n))
            self.assertTrue(T - tol <= r["beklenen_sure_sn"] < T + ta + tol, (T, te, ta, r))
            n_karsilastirma += 1
        self.assertGreater(n_karsilastirma, 2500)
        self.assertTrue(farklar <= {0, 1} and 1 in farklar, farklar)  # tavan−taban: tam bölünmede 0, değilse 1

    def test_kalibrasyon_dogru_ise_N_adim_tamamlanir(self):
        saat, kayit = _SahteSaat(), []
        T, t_eval, c = 10.0, 1.0, 25.0  # ms/adım
        N = E.planla_adim(T, t_eval, c / 1e3)
        self.assertEqual(N, 360)
        r = E.dongu(n=100, batch=32, N=N, lr_fn=lambda s, ep: E.lr_lineer(s, N), adim_fn=_sahte_adim(saat, c, kayit),
                    gen=torch.Generator().manual_seed(0), cihaz="cpu", saat=saat, limit_ms=(T - t_eval) * 1e3, kontrol_her=10)
        self.assertEqual(r["adim"], N)
        self.assertFalse(r["kesildi"])
        self.assertEqual(len(kayit), N)
        # epoch = ⌈100/32⌉ = 4 adım (32,32,32,4) — drop_last YOK
        self.assertEqual([b for b, _ in kayit[:8]], [32, 32, 32, 4] * 2)
        self.assertEqual(r["ornek_gecis"], sum(b for b, _ in kayit))
        lr = [l for _, l in kayit]
        self.assertAlmostEqual(lr[0], 0.1); self.assertAlmostEqual(lr[-1], 0.1 / N)
        self.assertTrue(all(a > b for a, b in zip(lr, lr[1:])))
        self.assertLessEqual(saat.ms, (T - t_eval) * 1e3)

    def test_yavas_adimda_butce_bekcisi_keser(self):
        saat, kayit = _SahteSaat(), []
        T, t_eval, c_kal, c_ger = 10.0, 1.0, 25.0, 37.5  # gerçek adım kalibrasyondan %50 yavaş
        N = E.planla_adim(T, t_eval, c_kal / 1e3)
        limit = (T - t_eval) * 1e3
        r = E.dongu(n=100, batch=32, N=N, lr_fn=lambda s, ep: E.lr_lineer(s, N), adim_fn=_sahte_adim(saat, c_ger, kayit),
                    gen=torch.Generator().manual_seed(0), cihaz="cpu", saat=saat, limit_ms=limit, kontrol_her=10)
        s = r["adim"]
        self.assertTrue(r["kesildi"])
        self.assertLess(s, N)
        self.assertEqual(s % 10, 0)
        self.assertGreaterEqual(s * c_ger, limit)
        self.assertLess((s - 10) * c_ger, limit)
        self.assertEqual(s, 240)  # ⌈9000/37.5 / 10⌉·10
        self.assertAlmostEqual(kayit[-1][1], E.lr_lineer(s - 1, N))  # çizelge N'e göre; kesme yalnız kuyruğu atar

    def test_hizli_adimda_N_ile_sinirli_ve_epoch_kancasi(self):
        saat, kayit, ep = _SahteSaat(), [], []
        N = 10
        r = E.dongu(n=100, batch=32, N=N, lr_fn=lambda s, e: 0.1, adim_fn=_sahte_adim(saat, 1.0, kayit),
                    gen=torch.Generator().manual_seed(0), cihaz="cpu", saat=saat, limit_ms=1e9, kontrol_her=10,
                    kanca_epoch=lambda e, s, k: ep.append((e, s)))
        self.assertEqual(r["adim"], 10); self.assertFalse(r["kesildi"])
        self.assertEqual(ep, [(0, 4), (1, 8)])  # 3. epoch yarım → kanca yok
        self.assertEqual(r["ornek_gecis"], 2 * 100 + 64)

    def test_shuffle_her_epoch_permutasyon(self):
        gorulen = []
        E.dongu(n=50, batch=16, N=8, lr_fn=lambda s, e: 0.1, adim_fn=lambda idx, lr: gorulen.append(idx.clone()),
                gen=torch.Generator().manual_seed(0), cihaz="cpu")
        e0, e1 = torch.cat(gorulen[:4]), torch.cat(gorulen[4:8])
        self.assertEqual(sorted(e0.tolist()), list(range(50)))
        self.assertEqual(sorted(e1.tolist()), list(range(50)))
        self.assertFalse(torch.equal(e0, e1))


# ───────────────────────── J5 ─────────────────────────
class J5_LrCizelgesi(unittest.TestCase):
    def _kaynak_dongu(self, eski_api):
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([p], lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
        sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[60, 120, 160], gamma=0.2)
        lr = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for epoch in range(200):
                lr.append(opt.param_groups[0]["lr"])
                opt.step()
                sch.step(epoch) if eski_api else sch.step()
        return lr

    def test_uzun_kaynak_multistep_ile_ayni(self):
        ref = self._kaynak_dongu(eski_api=False)  # yazarın "PyTorch >=1.4" satırı
        for e in range(200):
            self.assertAlmostEqual(E.lr_uzun(e), ref[e], places=12, msg=f"epoch {e}")
        self.assertEqual([round(E.lr_uzun(e), 10) for e in (0, 59, 60, 119, 120, 159, 160, 199)],
                         [0.1, 0.1, 0.02, 0.02, 0.004, 0.004, 0.0008, 0.0008])
        eski = self._kaynak_dongu(eski_api=True)  # yazar dönemi step(epoch): yalnız 60/120/160'ta 1 epoch gecikme
        fark = [e for e in range(200) if abs(eski[e] - ref[e]) > 1e-12]
        self.assertEqual(fark, [60, 120, 160])

    def test_lineer(self):
        N = 1234
        lr = [E.lr_lineer(s, N) for s in range(N)]
        self.assertAlmostEqual(lr[0], 0.1); self.assertAlmostEqual(lr[-1], 0.1 / N)
        self.assertTrue(all(a > b > 0 for a, b in zip(lr, lr[1:])))
        self.assertAlmostEqual(sum(lr) / N, 0.05, places=4)

    def test_multistep_adim_olcekli(self):
        N = 1000
        for s, ref in zip((0, 299, 300, 599, 600, 799, 800, 999),
                          (0.1, 0.1, 0.02, 0.02, 0.004, 0.004, 0.0008, 0.0008)):
            self.assertAlmostEqual(E.lr_multistep_adim(s, N), ref, places=12, msg=f"s={s}")
        spe = 352  # 45000 / 128 → 352 adım/epoch
        N = 200 * spe
        for s in range(0, N, 7):
            self.assertAlmostEqual(E.lr_multistep_adim(s, N), E.lr_uzun(s // spe), places=12)

    def test_kisaltilmis_epoch_taslari(self):
        self.assertEqual(E.kilometre_taslari(200), (60, 120, 160))
        self.assertEqual(E.kilometre_taslari(10), (3, 6, 8))
        self.assertEqual(E.kilometre_taslari(2), (1, 1, 2))


# ───────────────────────── J6 ─────────────────────────
class J6_KopruMiniKosum(unittest.TestCase):
    """Gerçek eğitim döngüsü (b1_egitim) + rakip ResNet-18 CPU'da; sentetik K=100, batch 16, 2 epoch (kısaltılmış)."""
    sureler = {}

    @classmethod
    def setUpClass(cls):
        cls.kok = O.gecici_dizin("b1mini")
        cls.s = O.sentetik_veri(cls.kok, "cifar100", K=100, n_train=160, n_test=40, n_val=32)
        cls.kosumlar = {}

    def _kos(self, ad, kip="uzun", seed=0, ekstra=(), beklenen_rc=0):
        rd = O.gecici_dizin(f"b1run_{ad}")
        ek = ("--epoch-sayisi", 2) if kip == "uzun" else ()
        r, sure = _kopru("--kip", kip, "--veri", "cifar100", "--bolum", "val", "--seed", seed, "--cihaz", "cpu",
                         "--cikti", rd, "--veri-kok", self.kok, "--split-json", self.s["split"], "--batch", 16,
                         "--isinma", "--isinma-adim", 2, *ek, *ekstra)
        self.sureler[ad] = round(sure, 1)
        self.assertEqual(r.returncode, beklenen_rc, f"rc={r.returncode}\nSTDOUT:{r.stdout[-1500:]}\nSTDERR:{r.stderr[-3000:]}")
        return rd

    def _uzun(self, seed, tekrar=""):
        anahtar = (seed, tekrar)
        if anahtar not in self.kosumlar:
            self.kosumlar[anahtar] = self._kos(f"uzun_s{seed}{tekrar}", seed=seed)
        return self.kosumlar[anahtar]

    def _sema(self, rd, K=100, n_deger=32):
        m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        for k in ["val_acc", "val_acc_notta", "val_nll", "val_ece"] + ZORUNLU_SAYISAL:
            self.assertIn(k, m)
            self.assertIsInstance(m[k], (int, float), k)
            self.assertTrue(math.isfinite(m[k]), k)
        self.assertTrue(0 <= m["val_acc"] <= 1)
        self.assertEqual(m["val_acc"], m["val_acc_notta"])
        self.assertEqual(m["sure_gecerli"], 0)
        self.assertTrue(m["cihaz"].startswith("cpu")); self.assertIn("threads=2", m["cihaz"])
        self.assertEqual((m["num_classes"], m["n_deger"], m["n_egitim"]), (K, n_deger, 128))
        self.assertEqual(m["param_sayisi"], 11_220_132)
        self.assertEqual(m["kisaltilmis"], 1)  # batch 16 ≠ 128 → tam koşum olarak sunulamaz
        self.assertEqual(m["amp"], 0)
        self.assertAlmostEqual(m["epoch"], m["ornek_gecis"] / m["n_egitim"], places=9)
        self.assertLess(m["baslangic_epoch"], m["bitis_epoch"])
        datetime.fromisoformat(m["baslangic_iso"]); datetime.fromisoformat(m["bitis_iso"])
        self.assertFalse([k for k in m if k.startswith("test_")], "test_ anahtarı val koşumunda")
        for k, v in m.items():
            if k != "alt_grup":
                self.assertNotIsInstance(v, (dict, list), k)
        self.assertTrue(0 < len(m["alt_grup"]) <= K)
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        self.assertFalse(meta["cuda_baslatildi"])
        self.assertEqual(meta["rakip_commit"], PIN)
        self.assertEqual(len(meta["rakip_sha256"]), 64)
        pr = torch.load(rd / "preds.pt")
        self.assertEqual(tuple(pr["logits_tta"].shape), (n_deger, K))
        self.assertEqual(pr["idx"].tolist(), self.s["val_idx"])
        acc = float((pr["logits_tta"].float().argmax(1) == pr["labels"]).float().mean())
        self.assertAlmostEqual(acc, m["val_acc"], delta=1.0 / n_deger + 1e-9)  # half yuvarlaması tek örnek çevirebilir
        return m, meta, pr

    def test_j6a_uzun_sema_progress_ve_model_egitildi(self):
        rd = self._uzun(0)
        m, meta, pr = self._sema(rd)
        self.assertEqual((m["adim"], m["adim_plan"]), (16, 16))  # 2 epoch × ⌈128/16⌉
        self.assertEqual(m["epoch"], 2.0)
        self.assertEqual(m["sure_rapor_disi"], 1)
        self.assertEqual(m["kip"], "uzun")
        self.assertTrue(m["cizelge"].startswith("multistep_epoch[1, 1, 2]"))
        prg = json.loads((rd / "progress.json").read_text(encoding="utf-8"))
        self.assertEqual(prg["adim"], 16); self.assertIn("val_acc", prg); self.assertTrue(math.isfinite(prg["loss"]))
        # EĞİTİLDİ: değerlendirilen model, aynı seed'le kurulan başlangıç modelinden farklı
        self.assertGreater(meta["agirlik_fark_l2"], 1e-3)
        random.seed(0); torch.manual_seed(0)
        m0 = M.resnet18(100).to(memory_format=torch.channels_last).eval()
        _sifirla_ayar(veri_kok=self.kok, split_yolu=self.s["split"])
        eg, dg, _ = _po.alt_kumeler()
        v = E.GpuVeri(eg, dg, torch.tensor(meta["norm_mean"]), torch.tensor(meta["norm_std"]), "cpu")
        with torch.no_grad():
            l0 = m0(v.deger_batch(0, v.n_deger)).float()
        self.assertFalse(torch.allclose(l0.half().float(), pr["logits_tta"].float(), atol=1e-2),
                         "preds başlangıç ağırlıklarının çıktısıyla aynı — eğitilmemiş model değerlendirilmiş")
        self.assertGreater(float((l0 - pr["logits_tta"].float()).abs().mean()), 1e-2)

    def test_j6b_seed_determinizmi(self):
        a, b, c = self._uzun(0), self._uzun(0, "_tekrar"), self._uzun(1)
        la, lb, lc = (torch.load(x / "preds.pt")["logits_tta"] for x in (a, b, c))
        self.assertTrue(torch.equal(la, lb), "aynı seed CPU'da bit-bit aynı olmalı")
        ma, mb = (json.loads((x / "metrics.json").read_text(encoding="utf-8")) for x in (a, b))
        for k in ("val_acc", "val_nll", "val_ece", "adim", "ornek_gecis"):
            self.assertEqual(ma[k], mb[k], k)
        self.assertFalse(torch.equal(la, lc), "R5: farklı seed aynı logit — seed bağlı değil")

    def test_j6c_sabit_kip_plan_ve_sema(self):
        rd = self._kos("sabit_s0", kip="sabit", ekstra=("--sure-butcesi-sn", 12, "--kalibrasyon-adim", 4,
                                                        "--kontrol-her", 2))
        m, meta, _ = self._sema(rd)
        self.assertEqual(m["kip"], "sabit"); self.assertEqual(m["sure_rapor_disi"], 0)
        self.assertTrue(m["cizelge"].startswith("lineer"))
        self.assertEqual(m["sure_butcesi_sn"], 12.0)
        N = E.planla_adim(12.0, m["kalibrasyon_t_eval_sn"], m["kalibrasyon_t_adim_sn"])
        self.assertEqual(m["adim_plan"], N)
        self.assertLessEqual(m["adim"], N)
        self.assertGreaterEqual(m["adim"], 1)
        if m["butce_kesildi"]:
            self.assertEqual(m["adim"] % 2, 0)
        else:
            self.assertEqual(m["adim"], N)
        self.assertGreater(meta["agirlik_fark_l2"], 1e-3)
        self.assertEqual(meta["kalibrasyon_adim"], 4)

    def test_j6d_amp_cpu_reddi(self):
        self._kos("amp_cpu", ekstra=("--amp", 1), beklenen_rc=2)


# ───────────────────────── J7 ─────────────────────────
class J7_Yapisal(unittest.TestCase):
    def test_cutout_pin_temiz_lisans(self):
        self.assertEqual((CUTOUT / ".git" / "HEAD").read_text().strip(), PIN)
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(CUTOUT), "status", "--porcelain"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "", f"rakip çalışma ağacı kirli (R2): {r.stdout}")
        self.assertTrue((CUTOUT / "LICENSE.md").read_text(encoding="utf-8").startswith(
            "Educational Community License, Version 2.0 (ECL-2.0)"))

    def test_kaynak_recete_train_py_ile_ayni(self):
        agac = ast.parse((CUTOUT / "train.py").read_text(encoding="utf-8"))
        varsayilan, cagri = {}, {}
        for n in ast.walk(agac):
            if isinstance(n, ast.Call):
                ad = ast.unparse(n.func)
                kw = {k.arg: k.value for k in n.keywords}
                if ad == "parser.add_argument" and "default" in kw:
                    varsayilan[n.args[0].value] = ast.literal_eval(kw["default"])
                elif ad == "torch.optim.SGD":
                    cagri["SGD"] = {k: ast.literal_eval(v) for k, v in kw.items() if k != "lr"}
                    cagri["SGD_lr"] = ast.unparse(kw["lr"])
                elif ad == "MultiStepLR":
                    cagri.setdefault("MultiStepLR", []).append({k: ast.literal_eval(v) for k, v in kw.items()})
                elif ad == "transforms.RandomCrop":
                    cagri["RandomCrop"] = (ast.literal_eval(n.args[0]), ast.literal_eval(kw["padding"]))
                elif ad == "transforms.Normalize" and "125.3" in ast.unparse(n):
                    cagri["Normalize"] = [[float(c.value) for c in kw[k].generators[0].iter.elts] for k in ("mean", "std")]
                elif ad == "torch.utils.data.DataLoader":
                    cagri.setdefault("DataLoader", []).append(ast.unparse(n))
        K = E.KAYNAK
        self.assertEqual(varsayilan["--batch_size"], K["batch"])
        self.assertEqual(varsayilan["--epochs"], K["epoch"])
        self.assertEqual(varsayilan["--learning_rate"], K["lr"])
        self.assertEqual(cagri["SGD_lr"], "args.learning_rate")
        self.assertEqual(cagri["SGD"], {"momentum": K["momentum"], "nesterov": K["nesterov"], "weight_decay": K["weight_decay"]})
        self.assertIn({"milestones": list(K["milestones"]), "gamma": K["gamma"]}, cagri["MultiStepLR"])
        self.assertEqual(cagri["RandomCrop"], (32, K["pad"]))
        mean, std = cagri["Normalize"]
        self.assertEqual(tuple(x / 255.0 for x in mean), M.KAYNAK_MEAN)
        self.assertEqual(tuple(x / 255.0 for x in std), M.KAYNAK_STD)
        self.assertFalse(any("drop_last" in d for d in cagri["DataLoader"]), "kaynakta drop_last yok → bizde de yok")
        self.assertTrue(all("shuffle=True" in d for d in cagri["DataLoader"][:1]))
        # README: CIFAR-100 cutout uzunluğu 8
        self.assertIn("--dataset cifar100 --model resnet18 --data_augmentation --cutout --length 8",
                      (CUTOUT / "README.md").read_text(encoding="utf-8"))

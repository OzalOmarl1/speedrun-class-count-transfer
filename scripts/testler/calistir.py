# -*- coding: utf-8 -*-
"""Testleri CPU'da (BelowNormal, 2 iş parçacığı, CUDA gizli) koşturur ve SONUC.md yazar.
   python scripts/testler/calistir.py [-k desen]"""
import io
import json
import math
import os
import platform
import sys
import time
import traceback
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak as O  # noqa: E402  (önce: CUDA gizle, öncelik, threads)
import torch  # noqa: E402

import test_port  # noqa: E402


class Sonuc(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.kayit = []
        self._t = {}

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
            durum = "KALDI" if issubclass(err[0], test.failureException) else "HATA"
            self.kayit.append((subtest.id(), durum, 0.0, self._exc_info_to_string(err, test)))


def bellek_flop_tahmini():
    """Varsayılan hyp + K=100 ile model başına: parametre, örnek başına FLOP (FlopCounterMode, CPU float32) ve
    eğitimde saklanan aktivasyon baytı (saved_tensors_hooks, CPU fp16, batch=2) → 6 GB için KABA GPU bellek tahmini."""
    from torch.utils.flop_counter import FlopCounterMode
    _po = O._po
    _po.AYAR.update(cihaz="cpu", num_classes=100)
    satir = []
    for b in O.RAKIP_DOSYA:
        mod = O.port_modul(b)
        h = mod.hyp

        def kur(alt="net"):
            if b.endswith("muon"):
                m = mod.CifarNet(); m.reset(); return m
            if b == "airbench96_faster":
                return mod.make_net(h[alt])
            return mod.make_net()

        m = kur().train()
        param = sum(p.numel() for p in m.parameters())

        def saklanan_bayt(n):
            x = torch.randn(n, 3, 32, 32).half().to(memory_format=torch.channels_last)
            saklanan = {}

            def pack(t):
                saklanan[(t.data_ptr(), t.numel(), t.dtype)] = t.numel() * t.element_size()
                return t

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                y = m(x)
            y.float().sum().backward()
            m.zero_grad(set_to_none=True)
            return sum(saklanan.values())

        # iki batch arası eğim: ağırlık gibi batch'ten bağımsız saklananlar düşer
        akt_ornek = (saklanan_bayt(6) - saklanan_bayt(2)) / 4
        mf = kur().float().train()
        xf = torch.randn(2, 3, 32, 32).to(memory_format=torch.channels_last)
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                mf(xf)
        f_ileri = fc.get_total_flops() / 2
        B = h["opt"]["batch_size"]
        Bg = h["opt"].get("batch_size_masked", B)
        epoch = h["opt"]["train_epochs"]
        adim = math.ceil(45000 // B * epoch) if b != "airbench96_faster" else math.ceil(45000 // B * epoch)
        pad = h["aug"].get("translate", 0)
        kopya = 4 + ((32 + 2 * pad) ** 2) / 1024 + (1 if h["aug"].get("cutout") else 0)  # images, norm, flip, crop+flip, pad
        veri_gb = 45000 * 3 * 1024 * 2 * kopya / 2**30
        akt_gb = akt_ornek * Bg / 2**30
        opt_gb = param * 2 * 4 / 2**30  # fp16: ağırlık + grad + momentum + lookahead kopyası
        satir.append({"betik": b, "param_M": param / 1e6, "gflop_ileri_ornek": f_ileri / 1e9,
                      "egitim_pflop_45k": adim * Bg * 3 * f_ileri / 1e15, "akt_mb_ornek": akt_ornek / 2**20,
                      "B_geri": Bg, "akt_gb": akt_gb, "veri_gb": veri_gb, "opt_gb": opt_gb,
                      "toplam_gb": akt_gb + veri_gb + opt_gb})
    _po.AYAR.update(num_classes=None)
    return satir


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # python -I PYTHONIOENCODING'i yok sayar (cp1254 konsol)
    desen =sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else None
    yukleyici = unittest.TestLoader()
    if desen:
        yukleyici.testNamePatterns = [f"*{desen}*"]
    suite = yukleyici.loadTestsFromModule(test_port)
    akis = io.StringIO()
    t0 = time.time()
    kosucu = unittest.TextTestRunner(stream=akis, verbosity=2, resultclass=Sonuc)
    sonuc = kosucu.run(suite)
    sure = time.time() - t0
    print(akis.getvalue())
    sayac = {}
    for _, d, _, _ in sonuc.kayit:
        sayac[d] = sayac.get(d, 0) + 1
    try:
        tahmin = bellek_flop_tahmini()
    except Exception:
        tahmin = None
        print(traceback.format_exc())
    cuda_init = torch.cuda.is_initialized()

    L = [f"# GPU'suz birim testleri — SONUÇ ({datetime.now().isoformat(timespec='seconds')})", "",
         "Koşturma: `CUDA_VISIBLE_DEVICES=\"\" $PY scripts/testler/calistir.py` (Git Bash, env.sh yüklü). "
         "Süreç kendini BelowNormal önceliğe alır; `torch.set_num_threads(2)`; köprü alt süreçleri `--cihaz cpu`, sırayla.", "",
         "| Ortam | Değer |", "|---|---|",
         f"| python | {sys.version.split()[0]} ({sys.executable}) |",
         f"| torch | {torch.__version__} |",
         f"| torch.get_num_threads() | {torch.get_num_threads()} |",
         f"| CUDA_VISIBLE_DEVICES | `{os.environ.get('CUDA_VISIBLE_DEVICES')!r}` |",
         f"| torch.cuda.is_initialized() (son) | **{cuda_init}** (False olmalı — GPU'ya dokunulmadı) |",
         f"| makine | {platform.node()} / {platform.processor()} |",
         f"| toplam süre | {sure:.1f} sn |", "",
         f"**Özet:** " + ", ".join(f"{k}={v}" for k, v in sorted(sayac.items())) +
         f" (toplam {len(sonuc.kayit)} kayıt; unittest: testsRun={sonuc.testsRun}, "
         f"failures={len(sonuc.failures)}, errors={len(sonuc.errors)}, skipped={len(sonuc.skipped)})", "",
         "| Test | Durum | Süre (sn) |", "|---|---|---|"]
    for tid, d, s, _ in sonuc.kayit:
        L.append(f"| `{tid.replace('test_port.', '')}` | {d} | {s:.1f} |")
    hatalar = [(t, d, m) for t, d, _, m in sonuc.kayit if d in ("KALDI", "HATA", "ATLANDI")]
    if hatalar:
        L += ["", "## Kalan / hatalı / atlanan ayrıntı", ""]
        for t, d, m in hatalar:
            L += [f"### {t} — {d}", "```", m.strip()[-3000:], "```"]
    sureler = getattr(test_port.F_KopruMiniKosum, "sureler", {})
    if sureler:
        L += ["", "## Köprü mini koşumları (alt süreç duvar süresi, CPU, torch importu dahil)", "",
              "| Koşum | sn |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sureler.items()]
    if tahmin:
        L += ["", "## Bilgi: ölçek ve 6 GB bellek KABA tahmini (varsayılan hyp, K=100, 45k eğitim)", "",
              "Aktivasyon: autograd'ın sakladığı tensörler (CPU fp16; batch 6 ile 2 arasındaki eğim → örnek başına, ağırlıklar hariç) × geri-yayılım batch'i. "
              "Veri: airbench yükleyicisinin GPU'da tuttuğu fp16 kopyalar (ham, norm, flip, pad, epoch kırpması [+cutout]). "
              "Opt: ağırlık+grad+momentum+lookahead (fp16). cuDNN çalışma alanı, TTA değerlendirme tepe değeri ve "
              "ayırıcı parçalanması DAHİL DEĞİL (+0.5–1.5 GB pay bırakın). FLOP: FlopCounterMode (matmul/conv).", "",
              "| Betik | Param (M) | GFLOP/örnek ileri | Eğitim PFLOP (≈3×ileri) | Akt. MB/örnek | B (geri) | Akt. GB | Veri GB | Opt GB | Toplam GB |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in tahmin:
            L.append(f"| {r['betik']} | {r['param_M']:.2f} | {r['gflop_ileri_ornek']:.3f} | {r['egitim_pflop_45k']:.3f} | "
                     f"{r['akt_mb_ornek']:.2f} | {r['B_geri']} | {r['akt_gb']:.2f} | {r['veri_gb']:.2f} | {r['opt_gb']:.3f} | "
                     f"**{r['toplam_gb']:.2f}** |")
    (O.TESTLER / "SONUC.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-20:]))
    return 0 if sonuc.wasSuccessful() and not cuda_init else 1


if __name__ == "__main__":
    sys.exit(main())

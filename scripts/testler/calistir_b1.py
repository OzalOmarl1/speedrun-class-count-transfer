# -*- coding: utf-8 -*-
"""B1 testlerini (test_b1.py, grup J) CPU'da (BelowNormal, 2 iş parçacığı, CUDA gizli) koşturur ve SONUC_B1.md yazar.
   python scripts/testler/calistir_b1.py [-k desen]
calistir.py / test_port.py / SONUC.md'ye dokunmaz (airbench testleri ayrı)."""
import io
import os
import platform
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak as O  # noqa: E402  (önce: CUDA gizle, öncelik, threads)
import torch  # noqa: E402

import test_b1  # noqa: E402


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
    suite = yk.loadTestsFromModule(test_b1)
    akis = io.StringIO()
    t0 = time.time()
    sonuc = unittest.TextTestRunner(stream=akis, verbosity=2, resultclass=Sonuc).run(suite)
    sure = time.time() - t0
    print(akis.getvalue())
    sayac = {}
    for _, d, _, _ in sonuc.kayit:
        sayac[d] = sayac.get(d, 0) + 1
    cuda_init = torch.cuda.is_initialized()
    L = [f"# B1 GPU'suz birim testleri — SONUÇ ({datetime.now().isoformat(timespec='seconds')})", "",
         "Koşturma: `scripts/bn_kos.ps1` ile BelowNormal, `CUDA_VISIBLE_DEVICES=\"\"`, `torch.set_num_threads(2)`; "
         "köprü alt süreçleri `--cihaz cpu`, sırayla." + (f" Desen: `-k {desen}`." if desen else ""), "",
         "| Ortam | Değer |", "|---|---|",
         f"| python | {sys.version.split()[0]} ({sys.executable}) |",
         f"| torch | {torch.__version__} |",
         f"| torch.get_num_threads() | {torch.get_num_threads()} |",
         f"| CUDA_VISIBLE_DEVICES | `{os.environ.get('CUDA_VISIBLE_DEVICES')!r}` |",
         f"| torch.cuda.is_initialized() (son) | **{cuda_init}** (False olmalı) |",
         f"| makine | {platform.node()} / {platform.processor()} |",
         f"| toplam süre | {sure:.1f} sn |", "",
         "**Özet:** " + ", ".join(f"{k}={v}" for k, v in sorted(sayac.items())) +
         f" (unittest: testsRun={sonuc.testsRun}, failures={len(sonuc.failures)}, errors={len(sonuc.errors)}, "
         f"skipped={len(sonuc.skipped)})", "", "| Test | Durum | Süre (sn) |", "|---|---|---|"]
    for tid, d, s, _ in sonuc.kayit:
        L.append(f"| `{tid.replace('test_b1.', '')}` | {d} | {s:.1f} |")
    hatalar = [(t, d, m) for t, d, _, m in sonuc.kayit if d in ("KALDI", "HATA", "ATLANDI")]
    if hatalar:
        L += ["", "## Kalan / hatalı / atlanan ayrıntı", ""]
        for t, d, m in hatalar:
            L += [f"### {t} — {d}", "```", m.strip()[-3000:], "```"]
    if test_b1.J6_KopruMiniKosum.sureler:
        L += ["", "## Köprü mini koşumları (alt süreç duvar süresi, CPU, torch importu dahil)", "", "| Koşum | sn |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in test_b1.J6_KopruMiniKosum.sureler.items()]
    (O.TESTLER / "SONUC_B1.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-25:]))
    return 0 if sonuc.wasSuccessful() and not cuda_init else 1


if __name__ == "__main__":
    sys.exit(main())

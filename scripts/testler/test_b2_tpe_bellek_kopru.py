# -*- coding: utf-8 -*-
"""test_b2_tpe_bellek_kopru.py — b2_tpe_bellek_kopru (bütçe dışı + ayrılan ≥ 0.92·kart → PRUNED) GPU'suz SAHTE testleri.
Koşturma (Git Bash, env.sh):  CUDA_VISIBLE_DEVICES="" "$PY" scripts/testler/test_b2_tpe_bellek_kopru.py
"""
import json
import shutil
import sys
import unittest
from pathlib import Path

TESTLER = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTLER))
sys.path.insert(0, str(TESTLER.parent))

import test_b2_istat as T  # noqa: E402  (yardımcılar: gecici, kos, tamamlananlar; CUDA gizli, düşük öncelik)
import b2_tpe_bellek_kopru as K  # noqa: E402  (b2_tpe yamaları burada etkinleşir)
from optuna.trial import TrialState  # noqa: E402

B = K.M


class BellekliSahteKosucu(B.SahteKosucu):
    """SahteKosucu + metrics'e bellek alanları: varyantında `alt` geçen koşumlar `oran`·kart ayırır."""

    def __init__(self, runs_kok, bellek=None, **kw):
        super().__init__(runs_kok, **kw)
        self.bellek = bellek or {}

    def kos(self, istek):
        r = super().kos(istek)
        oran = next((o for a, o in self.bellek.items() if a in istek["varyant"]), 0.70)
        r["metrics"]["gpu_toplam_mb"] = 6140.5
        r["metrics"]["gpu_bellek_ayrilan_tepe_mb"] = round(oran * 6140.5, 1)
        (Path(r["run_dir"]) / "metrics.json").write_text(json.dumps(r["metrics"]), encoding="utf-8")
        return r


class BellekKopru(unittest.TestCase):
    def setUp(self):
        self.kok = T.gecici()
        self.runs = self.kok / "ws" / "runs"

    def tearDown(self):
        shutil.rmtree(self.kok, ignore_errors=True)

    def test_1_butce_disi_ve_bellek_esik_ustu_prune_arama_surer(self):
        k = BellekliSahteKosucu(self.runs, bellek={"_a0003_": 0.943}, sure_carpani={"_a0003_": 1.13})
        self.assertEqual(T.kos(self.kok, n_b2=70, kosucu=k), 0)
        st, tr = T.tamamlananlar(self.kok)
        self.assertEqual(len(tr), 10)
        p = [t for t in st.get_trials() if t.state == TrialState.PRUNED]
        self.assertEqual(len(p), 1)
        self.assertIn("bellek_uygunsuz", p[0].user_attrs["neden"])
        self.assertEqual(p[0].user_attrs["k"], 3)
        self.assertEqual(len(p[0].user_attrs["duvar_sn"]), 2)
        self.assertFalse([t for t in st.get_trials() if t.state == TrialState.FAIL])
        self.assertIn("B2-BELLEK-UYGUNSUZ", (self.runs / "BILDIRIM.log").read_text(encoding="utf-8"))

    def test_2_butce_disi_bellek_esik_alti_rc4_aynen(self):
        k = BellekliSahteKosucu(self.runs, bellek={"_a0003_": 0.90}, sure_carpani={"_a0003_": 1.13})
        self.assertEqual(T.kos(self.kok, n_b2=70, kosucu=k), 4)
        st, _ = T.tamamlananlar(self.kok)
        f = [t for t in st.get_trials() if t.state == TrialState.FAIL]
        self.assertEqual(len(f), 1)
        self.assertIn("butce_disi", f[0].user_attrs["neden"])
        self.assertFalse([t for t in st.get_trials() if t.state == TrialState.PRUNED])

    def test_3_bant_ici_bellek_esik_ustu_dokunulmaz(self):
        k = BellekliSahteKosucu(self.runs, bellek={"_a0003_": 0.95})
        self.assertEqual(T.kos(self.kok, n_b2=70, kosucu=k), 0)
        st, tr = T.tamamlananlar(self.kok)
        self.assertEqual(len(tr), 10)
        self.assertIn(3, [t.user_attrs["k"] for t in tr])
        self.assertFalse([t for t in st.get_trials() if t.state in (TrialState.PRUNED, TrialState.FAIL)])

    def test_4_aktif_sifirlanir(self):
        self.assertIsNone(K.AKTIF)
        g = K.gecerlilik([200.0, 200.0], 100.0)
        self.assertFalse(g["gecerli"])   # AKTIF yokken asıl davranış (istisna yok)


if __name__ == "__main__":
    unittest.main(verbosity=2)

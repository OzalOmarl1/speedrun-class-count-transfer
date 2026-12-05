# EK tahlil — ImageNet32 K ∈ {50, 100, 200} @ n_c 500 (TEK Holm ailesi, 6 test; EK-ONKAYIT §5)

| Id | karşılaştırma | n | ort. fark (pp) | %95 GA (pp) | p_t | p_Holm | karar | GA ⊂ ±δ (betimsel) |
|---|---|---|---|---|---|---|---|---|
| H_E1 | R − B0 (imagenet32_200, test, T_94^in32_200) | 40 | +5.995 | [+5.887, +6.105] | 8.14e-50 | 4.88e-49 | DOGRULANDI | hayır |
| H_E2 | R − B2_akt (imagenet32_200, test, T_94^in32_200) | 40 | +0.517 | [+0.386, +0.652] | 3.97e-09 | 1.19e-08 | DOGRULANDI | hayır |
| H_E3 | R − B0 (imagenet32_50, test, T_94^in32_50) | 40 | +2.263 | [+2.066, +2.464] | 1.11e-23 | 4.45e-23 | DOGRULANDI | hayır |
| H_E4 | R − B2_akt (imagenet32_50, test, T_94^in32_50) | 40 | +0.658 | [+0.429, +0.885] | 1.96e-06 | 3.92e-06 | DOGRULANDI | hayır |
| H_E5 | R − B0 (imagenet32_100_n500, test, T_94^in32_100n500) | 40 | +2.618 | [+2.442, +2.789] | 9.28e-28 | 4.64e-27 | DOGRULANDI | hayır |
| H_E6 | R − B2_akt (imagenet32_100_n500, test, T_94^in32_100n500) | 40 | -0.039 | [-0.196, +0.110] | 0.623 | 0.623 | DESTEKLENMEDI | evet |

## Betimsel (Holm dışı, post-hoc betimsel)

```
{
 "K_tablosu": {
  "in32_50": {
   "K": 50,
   "n_c": 500,
   "R-B0_pp": 2.263000011444092,
   "R-B2_akt_pp": 0.6579998135566711
  },
  "in32_100n500": {
   "K": 100,
   "n_c": 500,
   "R-B0_pp": 2.6180002093315125,
   "R-B2_akt_pp": -0.03949955105781555
  },
  "in32_200": {
   "K": 200,
   "n_c": 500,
   "R-B0_pp": 5.995499491691589,
   "R-B2_akt_pp": 0.5174998939037323
  }
 },
 "K_egilimi": {
  "R-B0": {
   "egim_pp_log_K": 2.692429245136853,
   "nokta": 3,
   "not": "betimsel; 3 nokta, GA yok, Holm dışı"
  },
  "R-B2_akt": {
   "egim_pp_log_K": -0.1013492686642962,
   "nokta": 3,
   "not": "betimsel; 3 nokta, GA yok, Holm dışı"
  }
 },
 "n_c_etkisi": {
  "R-B0": {
   "n_c_500_pp": 2.6180002093315125,
   "n_c_1217_pp_K5": 0.8379997313022614,
   "not": "aynı 100 sınıf, aynı 5 000 test görüntüsü; ayrı koşumlar (eşleşmemiş), betimsel"
  },
  "R-B2_akt": {
   "n_c_500_pp": -0.03949955105781555,
   "n_c_1217_pp_K5": -0.09550005197525024,
   "not": "aynı 100 sınıf, aynı 5 000 test görüntüsü; ayrı koşumlar (eşleşmemiş), betimsel"
  }
 },
 "tiny_disi": {
  "in32_50": {
   "tiny_ortak_sinif_n": 11,
   "kollar": {
    "R": {
     "n": 40,
     "ort": 0.6984999999999999
    },
    "B0": {
     "n": 40,
     "ort": 0.6787948717948717
    },
    "B2_akt": {
     "n": 40,
     "ort": 0.6907564102564102
    }
   }
  },
  "in32_100n500": {
   "tiny_ortak_sinif_n": 14,
   "kollar": {
    "R": {
     "n": 40,
     "ort": 0.5749418604651162
    },
    "B0": {
     "n": 40,
     "ort": 0.5532267441860466
    },
    "B2_akt": {
     "n": 40,
     "ort": 0.5755872093023257
    }
   }
  },
  "in32_200": {
   "tiny_ortak_sinif_n": 45,
   "kollar": {
    "R": {
     "n": 40,
     "ort": 0.513358064516129
    },
    "B0": {
     "n": 40,
     "ort": 0.4545967741935484
    },
    "B2_akt": {
     "n": 40,
     "ort": 0.5080903225806452
    }
   }
  }
 }
}
```

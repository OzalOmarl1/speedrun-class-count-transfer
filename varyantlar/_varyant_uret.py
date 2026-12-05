# -*- coding: utf-8 -*-
"""
_varyant_uret.py — K4 varyant portlarını EBEVEYN PORTTAN (varyantlar/ortak/*.py) TEKRARLANABİLİR biçimde üretir.

`varyantlar/ortak/_port_uret.py` deseni: her değişiklik (eski → yeni) tam dize eşleşmesidir, beklenen eşleşme sayısı
denetlenir; ebeveyn port değişirse betik hata verir. Ebeveyn portlar ve rakip dizini DEĞİŞTİRİLMEZ (yalnız okunur).
Çıktılar:
  varyantlar/<dizin>/<ad>.py        (satır sonu ebeveyn portla aynı)
  varyantlar/<dizin>/<ad>.py.diff   (ebeveyn porta karşı unified diff; LF normalize)
Gerekçeler: varyantlar/<dizin>/README.md.
B2_birlesik/airbench94_b2.py = H05 + H06 değişiklikleri tek dosyada (b2_tpe.py VARSAYILAN_VARYANT; rakip/B2-KURULUM.md §6-1).

Kullanım:  python varyantlar/_varyant_uret.py [--denetle]   (--denetle: yazmaz; mevcut dosyalar yeniden üretilenle
           bayt-bayt aynı mı bakar; farklıysa rc=1)
"""
import ast
import difflib
import sys
from pathlib import Path

VARYANTLAR = Path(__file__).resolve().parent
WS = VARYANTLAR.parent
ORTAK = VARYANTLAR / "ortak"
RAKIP = WS / "rakip" / "cifar10-airbench"
PIN = "4c1b6d1e3889b037efadcfd5c0ea65b246592362"


def baslik(h, ebeveyn, belge, etiket=None):
    etiket = etiket or f"'VARYANT({h})'"
    return (f"# [2.6 VARYANT {h}] Ebeveyn: varyantlar/ortak/{ebeveyn} (port; rakip@{PIN[:8]}, MIT, (c) 2024 Keller Jordan).\n"
            f"# Uretici: varyantlar/_varyant_uret.py; degisiklikler {etiket} etiketli; belge {belge}.\n")


def rakip_fonksiyonlar(kaynak, adlar):
    """Rakip dosyadan ardışık üst düzey fonksiyonların kaynak metni (ilk adın başından son adın sonuna, birebir)."""
    metin = (RAKIP / kaynak).read_bytes().decode("utf-8").replace("\r\n", "\n")
    dugum = {n.name: n for n in ast.parse(metin).body if isinstance(n, ast.FunctionDef)}
    satir = metin.split("\n")
    bas, son = dugum[adlar[0]].lineno, dugum[adlar[-1]].end_lineno
    return "\n".join(satir[bas - 1:son]) + "\n"


# ---------------- H05: head (son Linear) ayrı param grubu, lr_head = m * lr ----------------
H05 = [
    ("        'whiten_bias_epochs': 3,    # how many epochs to train the whitening layer bias before freezing\n    },\n",
     "        'whiten_bias_epochs': 3,    # how many epochs to train the whitening layer bias before freezing\n"
     "        'head_lr_mult': 1.0,        # VARYANT(H05): head (son nn.Linear, net[7]) lr carpani m; 1.0 = ebeveyn\n    },\n", 1),
    ("    other_params = [p for k, p in model.named_parameters() if 'norm' not in k and p.requires_grad]\n"
     "    param_configs = [dict(params=norm_biases, lr=lr_biases, weight_decay=wd/lr_biases),\n"
     "                     dict(params=other_params, lr=lr, weight_decay=wd/lr)]\n",
     "    # VARYANT(H05): head agirligi (model[7] = son nn.Linear) ayri param grubunda: lr_head = m*lr,\n"
     "    # weight_decay_head = wd/(m*lr) -> adim basina ayrik bozunum lr*wd ebeveynle ayni. m = hyp['opt']['head_lr_mult'].\n"
     "    assert isinstance(model[7], nn.Linear) and model[7].bias is None and hyp['opt']['head_lr_mult'] > 0\n"
     "    head_params = [model[7].weight]\n"
     "    other_params = [p for k, p in model.named_parameters() if 'norm' not in k and p.requires_grad and k != '7.weight']\n"
     "    lr_head = lr * hyp['opt']['head_lr_mult']\n"
     "    param_configs = [dict(params=norm_biases, lr=lr_biases, weight_decay=wd/lr_biases),\n"
     "                     dict(params=other_params, lr=lr, weight_decay=wd/lr),\n"
     "                     dict(params=head_params, lr=lr_head, weight_decay=wd/lr_head)]\n", 1),
]


# ---------------- H06: airbench96 kare cutout (birebir), varsayılan 0 = yok ----------------
def h06():
    fonk = rakip_fonksiyonlar("legacy/airbench96.py", ["make_random_square_masks", "batch_cutout"])
    return [
        ("        'translate': 2,\n    },\n",
         "        'translate': 2,\n"
         "        'cutout': 0,                # VARYANT(H06): kare cutout kenari (piksel); 0 = yok = ebeveyn\n    },\n", 1),
        ("    return images_out\n\nclass CifarLoader:\n",
         "    return images_out\n\n"
         "# VARYANT(H06): asagidaki iki fonksiyon rakip legacy/airbench96.py'den birebir (MIT, (c) 2024 Keller Jordan).\n"
         + fonk + "\nclass CifarLoader:\n", 1),
        ("            assert k in ['flip', 'translate'], 'Unrecognized key: %s' % k\n",
         "            assert k in ['flip', 'translate', 'cutout'], 'Unrecognized key: %s' % k  # VARYANT(H06)\n", 1),
        ("                images = images.flip(-1)\n\n        self.epoch += 1\n",
         "                images = images.flip(-1)\n"
         "        # VARYANT(H06): airbench96 CifarLoader.__iter__ ile ayni dal (yalniz egitim yukleyicisi aug alir)\n"
         "        if self.aug.get('cutout', 0) > 0:\n"
         "            images = batch_cutout(images, self.aug['cutout'])\n\n        self.epoch += 1\n", 1),
    ]


# ---------------- B2: H05 + H06 BİRLEŞİK (b2_tpe.py arama uzayı: head_lr_mult + aug.cutout tek portta) ----------------
def b2():
    """H05 ve H06 değişiklikleri AYNI ebeveyne sırayla, AYNEN (metin birleşimi; yeni mantık yok). İki değişiklik kümesi
    ayrık bölgelere dokunur (hyp.opt/main param grupları ↔ hyp.aug/CifarLoader/iki yeni fonksiyon); her eşleşme sayısı
    sırayla yeniden denetlenir. m=1.0 ve cutout=0 iken ebeveynle aynı davranış (test_b2_varyant.py)."""
    return H05 + h06()


# hedef (varyantlar/ altına göre) → (H, ebeveyn port, değişiklikler (liste ya da fonksiyon)[, başlık etiketi])
URETIM = {
    "H05_headlr/airbench94_headlr.py": ("H05", "airbench94.py", H05),
    "H06_cutout/airbench94_cutout.py": ("H06", "airbench94.py", h06),
    "B2_birlesik/airbench94_b2.py": ("B2 = H05+H06", "airbench94.py", b2, "'VARYANT(H05)' ve 'VARYANT(H06)'"),
}


def uret(hedef):
    h, ebeveyn, degisiklikler, *etiket = URETIM[hedef]
    if callable(degisiklikler):
        degisiklikler = degisiklikler()
    ham = (ORTAK / ebeveyn).read_bytes().decode("utf-8")
    crlf = "\r\n" in ham
    metin = ham.replace("\r\n", "\n")
    yeni = metin
    for eski, yen, n in degisiklikler:
        bulunan = yeni.count(eski)
        if bulunan != n:
            raise SystemExit(f"[{hedef}] beklenen {n} eşleşme, bulunan {bulunan}:\n{eski!r}")
        yeni = yeni.replace(eski, yen)
    yeni = baslik(h, ebeveyn, f"varyantlar/{Path(hedef).parent.as_posix()}/README.md", *etiket) + yeni
    eklenen = [s for s in yeni.splitlines() if not s.isascii() and s not in metin.splitlines()]
    if eklenen:
        raise SystemExit(f"[{hedef}] eklenen satirlar ASCII olmali: {eklenen[:3]}")
    diff = "".join(difflib.unified_diff(metin.splitlines(True), yeni.splitlines(True),
                                        fromfile=f"a/varyantlar/ortak/{ebeveyn}",
                                        tofile=f"b/varyantlar/{hedef}", n=2))
    cikti = yeni.replace("\n", "\r\n") if crlf else yeni
    return cikti, diff


def main():
    denetle = "--denetle" in sys.argv
    hata = 0
    for hedef in URETIM:
        cikti, diff = uret(hedef)
        yol = VARYANTLAR / hedef
        dyol = yol.with_name(yol.name + ".diff")
        if denetle:
            ayni = (yol.exists() and yol.read_bytes() == cikti.encode("utf-8")
                    and dyol.exists() and dyol.read_bytes() == diff.encode("utf-8"))
            print(f"{hedef}: {'AYNI' if ayni else 'FARKLI'}")
            hata |= not ayni
            continue
        yol.parent.mkdir(parents=True, exist_ok=True)
        yol.write_bytes(cikti.encode("utf-8"))
        dyol.write_bytes(diff.encode("utf-8"))
        eklenen = sum(1 for s in diff.splitlines() if s.startswith("+") and not s.startswith("+++"))
        silinen = sum(1 for s in diff.splitlines() if s.startswith("-") and not s.startswith("---"))
        print(f"{hedef:<34} <- ortak/{URETIM[hedef][1]:<14} +{eklenen} -{silinen}")
    return 1 if hata else 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""
_port_uret.py — airbench CIFAR-K portlarını rakip dosyalardan TEKRARLANABİLİR biçimde üretir.

Her değişiklik (eski → yeni) tam dize eşleşmesidir ve beklenen eşleşme sayısı denetlenir; rakip dosya
değişirse (pin bozulursa) betik hata verir. Çıktılar:
  varyantlar/ortak/<port>.py        (satır sonu rakip çalışma kopyasıyla aynı)
  varyantlar/ortak/<port>.py.diff   (rakip dosyasına karşı unified diff; LF normalize)
Gerekçeler: varyantlar/ortak/YAMALAR.md (P0–P8). Rakip dizinine YAZMAZ (R2).

Kullanım:  python varyantlar/ortak/_port_uret.py [--denetle]   (--denetle: dosyaları yazmaz, mevcut portlar
           yeniden üretilenle aynı mı diye bakar; farklıysa rc=1)
"""
import difflib
import sys
from pathlib import Path

ORTAK = Path(__file__).resolve().parent
WS = ORTAK.parents[1]
RAKIP = WS / "rakip" / "cifar10-airbench"
PIN = "4c1b6d1e3889b037efadcfd5c0ea65b246592362"


def baslik(kaynak):
    return (f"# [2.6 PORT] Kaynak: rakip/cifar10-airbench@{PIN[:8]}:{kaynak} (MIT, (c) 2024 Keller Jordan).\n"
            f"# Degisiklikler 'PORT(Pn)' etiketli; gerekceler varyantlar/ortak/YAMALAR.md. Model/optimizasyon mantigi ayni.\n")


IMPORT = ("import torchvision.transforms as T\n",
          "import torchvision.transforms as T\n\n"
          "import port_ortak as _po  # PORT(P0): paylasilan port calisma zamani (varyantlar/ortak/port_ortak.py)\n")

P1_YENI = ("        # PORT(P1): veri WS sozlesmesinden (data/hazir/<veri>/{train,test}.pt + data/splits/<veri>_val.json);\n"
           "        # train=False -> degerlendirme kumesi (AYAR['bolum']: 'val' | 'test'). torchvision indirmesi yok.\n"
           "        data = _po.veri_al(train)\n")


def p1_eski(q, harita):
    return (f"        data_path = os.path.join(path, {q}train.pt{q} if train else {q}test.pt{q})\n"
            f"        if not os.path.exists(data_path):\n"
            f"            dset = torchvision.datasets.CIFAR10(path, download=True, train=train)\n"
            f"            images = torch.tensor(dset.data)\n"
            f"            labels = torch.tensor(dset.targets)\n"
            f"            torch.save({{{q}images{q}: images, {q}labels{q}: labels, {q}classes{q}: dset.classes}}, data_path)\n"
            f"\n"
            f"        data = torch.load(data_path, map_location={harita})\n")


P2 = ("self.normalize = T.Normalize(CIFAR_MEAN, CIFAR_STD)\n",
      "self.normalize = T.Normalize(*_po.norm_istat(CIFAR_MEAN, CIFAR_STD))  # PORT(P2)\n")
P3_RANDINT = ("train_loader.labels = torch.randint(0, 10, size=(len(train_loader.labels),), device=train_loader.labels.device)\n",
              "train_loader.labels = torch.randint(0, _po.num_classes(), size=(len(train_loader.labels),), device=train_loader.labels.device)  # PORT(P3)\n")
P3_LINEAR = ("nn.Linear(widths['block3'], 10, bias=False),\n",
             "nn.Linear(widths['block3'], _po.num_classes(), bias=False),  # PORT(P3)\n")
P4_NET = ("net = net.half().cuda()\n", "net = net.half().to(_po.cihaz())  # PORT(P4)\n")
P5_EV = ("    starter = torch.cuda.Event(enable_timing=True)\n    ender = torch.cuda.Event(enable_timing=True)\n",
         "    starter = _po.Olay(enable_timing=True)  # PORT(P5)\n    ender = _po.Olay(enable_timing=True)  # PORT(P5)\n")
P5_SYNC = ("torch.cuda.synchronize()\n", "_po.senkron()  # PORT(P5)\n")
P6 = ("    return tta_val_acc\n",
      "    _po.kaydet(locals())  # PORT(P6): yereller kopruye (donus degeri ayni)\n    return tta_val_acc\n")

# (eski, yeni, beklenen_sayi)
LEGACY = [
    (*IMPORT, 1),
    (p1_eski("'", "torch.device(gpu)"), P1_YENI, 1),
    (*P2, 1),
    (*P3_LINEAR, 1),
    (*P4_NET, 1),
    (*P3_RANDINT, 1),
    (*P5_EV, 1),
    (*P5_SYNC, 3),
    (*P6, 1),
]

MUON_HYP = """torch.backends.cudnn.benchmark = True

# PORT(P8): rakipte main()/CifarNet/BatchNorm icinde sabit yazili hiperparametreler tek sozluge tasindi (override icin).
# Degerler rakiple birebir aynidir (scripts/testler/test_port.py::E rakibin kaynagindan AST ile dogrular).
hyp = {
    'opt': {
        'train_epochs': 8,          # rakip: total_train_steps = ceil(8 * len(train_loader))
        'batch_size': 2000,
        'bias_lr': 0.053,
        'head_lr': 0.67,
        'weight_decay': 2e-6,       # rakip: wd = 2e-6 * batch_size (ornek basina)
        'sgd_momentum': 0.85,       # SGD (Nesterov, fused): whitening bias + BN bias + head
        'muon_lr': 0.24,
        'muon_momentum': 0.6,
        'label_smoothing': 0.2,
        'whiten_bias_epochs': 3,    # rakip: whiten_bias_train_steps = ceil(3 * len(train_loader))
    },
    'aug': {
        'flip': True,
        'translate': 2,
    },
    'net': {
        'widths': {
            'block1': 64,
            'block2': 256,
            'block3': 256,
        },
        'batchnorm_momentum': 0.6,
        'tta_level': 2,
    },
}
"""

MUON = [
    (*IMPORT, 1),
    ("torch.backends.cudnn.benchmark = True\n", MUON_HYP, 1),
    ("@torch.compile\ndef zeropower_via_newtonschulz5",
     "@_po.derle_gec  # PORT(P7): rakipte @torch.compile; derleme AYAR['derle']'ye bagli\ndef zeropower_via_newtonschulz5", 1),
    (p1_eski('"', 'torch.device("cuda")'), P1_YENI, 1),
    (*P2, 1),
    ("        self.norm1 = BatchNorm(channels_out)\n",
     "        self.norm1 = BatchNorm(channels_out, hyp['net']['batchnorm_momentum'])  # PORT(P8)\n", 1),
    ("        self.norm2 = BatchNorm(channels_out)\n",
     "        self.norm2 = BatchNorm(channels_out, hyp['net']['batchnorm_momentum'])  # PORT(P8)\n", 1),
    ("        widths = dict(block1=64, block2=256, block3=256)\n",
     "        widths = hyp['net']['widths']  # PORT(P8)\n", 1),
    ('        self.head = nn.Linear(widths["block3"], 10, bias=False)\n',
     '        self.head = nn.Linear(widths["block3"], _po.num_classes(), bias=False)  # PORT(P3)\n', 1),
    ("    batch_size = 2000\n    bias_lr = 0.053\n    head_lr = 0.67\n    wd = 2e-6 * batch_size\n",
     "    # PORT(P8): sabitler hyp'ten (degerler ayni)\n"
     "    batch_size = hyp['opt']['batch_size']\n    bias_lr = hyp['opt']['bias_lr']\n"
     "    head_lr = hyp['opt']['head_lr']\n    wd = hyp['opt']['weight_decay'] * batch_size\n", 1),
    ('aug=dict(flip=True, translate=2))\n', "aug=hyp['aug'])  # PORT(P8)\n", 1),
    (*P3_RANDINT, 1),
    ("    total_train_steps = ceil(8 * len(train_loader))\n    whiten_bias_train_steps = ceil(3 * len(train_loader))\n",
     "    total_train_steps = ceil(hyp['opt']['train_epochs'] * len(train_loader))  # PORT(P8)\n"
     "    whiten_bias_train_steps = ceil(hyp['opt']['whiten_bias_epochs'] * len(train_loader))  # PORT(P8)\n", 1),
    ("    optimizer1 = torch.optim.SGD(param_configs, momentum=0.85, nesterov=True, fused=True)\n"
     "    optimizer2 = Muon(filter_params, lr=0.24, momentum=0.6, nesterov=True)\n",
     "    optimizer1 = torch.optim.SGD(param_configs, momentum=hyp['opt']['sgd_momentum'], nesterov=True, fused=True)  # PORT(P8)\n"
     "    optimizer2 = Muon(filter_params, lr=hyp['opt']['muon_lr'], momentum=hyp['opt']['muon_momentum'], nesterov=True)  # PORT(P8)\n", 1),
    (*P5_EV, 1),
    (*P5_SYNC, 1),
    ('F.cross_entropy(outputs, labels, label_smoothing=0.2, reduction="sum").backward()\n',
     "F.cross_entropy(outputs, labels, label_smoothing=hyp['opt']['label_smoothing'], reduction=\"sum\").backward()  # PORT(P8)\n", 1),
    ("    tta_val_acc = evaluate(model, test_loader, tta_level=2)\n",
     "    tta_val_acc = evaluate(model, test_loader, tta_level=hyp['net']['tta_level'])  # PORT(P8)\n", 1),
    (*P6, 1),
    ('    model = CifarNet().cuda().to(memory_format=torch.channels_last)\n    model.compile(mode="max-autotune")\n',
     '    model = CifarNet().to(_po.cihaz()).to(memory_format=torch.channels_last)  # PORT(P4)\n'
     '    if _po.AYAR["derle"]:  # PORT(P7)\n        model.compile(mode="max-autotune")\n', 1),
]

FASTER = [
    (*IMPORT, 1),
    (p1_eski("'", "'cuda'"), P1_YENI, 1),
    (*P2, 1),
    ("torch.tensor([True]*len(self.images)).cuda()\n",
     "torch.tensor([True]*len(self.images)).to(_po.cihaz())  # PORT(P4)\n", 1),
    (*P3_LINEAR, 1),
    (*P4_NET, 1),
    ("    init_whitening_conv(model._orig_mod[0], train_images)\n",
     "    init_whitening_conv(_po.ham(model)[0], train_images)  # PORT(P7)\n", 1),
    ("mask = torch.zeros(len(inputs)).cuda().bool()\n",
     "mask = torch.zeros(len(inputs)).to(_po.cihaz()).bool()  # PORT(P4)\n", 2),
    (*P5_EV, 1),
    (*P5_SYNC, 4),
    ("    init_whitening_conv(model_trainbias._orig_mod[0], train_images)\n",
     "    init_whitening_conv(_po.ham(model_trainbias)[0], train_images)  # PORT(P7)\n", 1),
    (*P6, 1),
    ("    model_proxy = torch.compile(model_proxy, mode='max-autotune')\n"
     "    model_trainbias = torch.compile(model_trainbias, mode='max-autotune')\n"
     "    model_freezebias = torch.compile(model_freezebias, mode='max-autotune')\n",
     "    if _po.AYAR['derle']:  # PORT(P7)\n"
     "        model_proxy = torch.compile(model_proxy, mode='max-autotune')\n"
     "        model_trainbias = torch.compile(model_trainbias, mode='max-autotune')\n"
     "        model_freezebias = torch.compile(model_freezebias, mode='max-autotune')\n", 1),
]

PORTLAR = {
    "airbench94.py": ("legacy/airbench94.py", LEGACY),
    "airbench95.py": ("legacy/airbench95.py", LEGACY),
    "airbench96.py": ("legacy/airbench96.py", LEGACY),
    "airbench94_muon.py": ("airbench94_muon.py", MUON),
    "airbench96_faster.py": ("airbench96_faster.py", FASTER),
}


def uret(port):
    kaynak, degisiklikler = PORTLAR[port]
    ham = (RAKIP / kaynak).read_bytes().decode("utf-8")
    crlf = "\r\n" in ham
    metin = ham.replace("\r\n", "\n")
    yeni = metin
    for eski, yen, n in degisiklikler:
        bulunan = yeni.count(eski)
        if bulunan != n:
            raise SystemExit(f"[{port}] beklenen {n} eşleşme, bulunan {bulunan}:\n{eski!r}")
        yeni = yeni.replace(eski, yen)
    yeni = baslik(kaynak) + yeni
    eklenen = [s for s in yeni.splitlines() if not s.isascii() and s not in metin.splitlines()]
    if eklenen:  # rakip airbench94_muon modul duzeyinde open(sys.argv[0]) yerel kodlamayla okur
        raise SystemExit(f"[{port}] eklenen satirlar ASCII olmali: {eklenen[:3]}")
    diff = "".join(difflib.unified_diff(metin.splitlines(True), yeni.splitlines(True),
                                        fromfile=f"a/rakip/cifar10-airbench/{kaynak}",
                                        tofile=f"b/varyantlar/ortak/{port}", n=2))
    cikti = yeni.replace("\n", "\r\n") if crlf else yeni
    return cikti, diff


def main():
    denetle = "--denetle" in sys.argv
    hata = 0
    for port in PORTLAR:
        cikti, diff = uret(port)
        hedef, dhedef = ORTAK / port, ORTAK / (port + ".diff")
        if denetle:
            ayni = hedef.exists() and hedef.read_bytes() == cikti.encode("utf-8")
            print(f"{port}: {'AYNI' if ayni else 'FARKLI'}")
            hata |= not ayni
            continue
        hedef.write_bytes(cikti.encode("utf-8"))
        dhedef.write_bytes(diff.encode("utf-8"))
        eklenen = sum(1 for s in diff.splitlines() if s.startswith("+") and not s.startswith("+++"))
        silinen = sum(1 for s in diff.splitlines() if s.startswith("-") and not s.startswith("---"))
        print(f"{port:<22} <- {PORTLAR[port][0]:<22} +{eklenen} -{silinen}")
    return 1 if hata else 0


if __name__ == "__main__":
    sys.exit(main())

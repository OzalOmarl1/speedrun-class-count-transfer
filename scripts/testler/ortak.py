# -*- coding: utf-8 -*-
"""Test yardımcıları — YALNIZ CPU. Bu modül torch'tan ÖNCE içe aktarılmalı (CUDA gizlenir, öncelik düşürülür)."""
import ast
import copy
import importlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # GPU YASAK (hafif mod)
if platform.system() == "Windows":
    import ctypes
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL

import torch  # noqa: E402

torch.set_num_threads(2)

TESTLER = Path(__file__).resolve().parent
WS = TESTLER.parents[1]
ORTAK = WS / "varyantlar" / "ortak"
RAKIP = WS / "rakip" / "cifar10-airbench"
KOPRU = WS / "scripts" / "rakip_kos.py"
for p in (str(ORTAK), str(WS / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import port_ortak as _po  # noqa: E402

_po.AYAR["cihaz"] = "cpu"

RAKIP_DOSYA = {
    "airbench94": "legacy/airbench94.py",
    "airbench95": "legacy/airbench95.py",
    "airbench96": "legacy/airbench96.py",
    "airbench94_muon": "airbench94_muon.py",
    "airbench96_faster": "airbench96_faster.py",
}
TUTULAN_ATAMALAR = {"hyp", "CIFAR_MEAN", "CIFAR_STD", "logging_columns_list"}


class _CudaKaldir(ast.NodeTransformer):
    """x.cuda() → x.to(__CIHAZ__); @torch.compile dekoratörü kaldırılır. Rakip DOSYASI değişmez; yalnız bellekteki AST."""

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "cuda" and not node.args and not node.keywords:
            return ast.copy_location(ast.Call(func=ast.Attribute(value=f.value, attr="to", ctx=ast.Load()),
                                              args=[ast.Name(id="__CIHAZ__", ctx=ast.Load())], keywords=[]), node)
        return node

    def visit_FunctionDef(self, node):
        node.decorator_list = [d for d in node.decorator_list if ast.unparse(d) != "torch.compile"]
        self.generic_visit(node)
        return node


def rakip_kaynak(betik):
    return (RAKIP / RAKIP_DOSYA[betik]).read_text(encoding="utf-8")


def rakip_ad_alani(betik):
    """Rakip betiğin yalnız import/sınıf/fonksiyon/hyp tanımlarını CPU'da exec eder (modül düzeyi yan etkisiz:
    `with open(sys.argv[0])`, cudnn bayrağı ve __main__ atlanır)."""
    agac = ast.parse(rakip_kaynak(betik))
    govde = []
    for n in agac.body:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            govde.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in TUTULAN_ATAMALAR for t in n.targets):
            govde.append(n)
    mod = ast.Module(body=govde, type_ignores=[])
    mod = ast.fix_missing_locations(_CudaKaldir().visit(mod))
    ns = {"__name__": f"rakip_{betik}", "__CIHAZ__": torch.device("cpu")}
    exec(compile(mod, f"<rakip:{RAKIP_DOSYA[betik]}>", "exec"), ns)
    return ns


def port_modul(betik):
    argv0, sys.argv[0] = sys.argv[0], str(ORTAK / f"{betik}.py")  # muon: open(sys.argv[0]) (bkz. rakip_kos.py)
    try:
        return importlib.import_module(betik)
    finally:
        sys.argv[0] = argv0


def ust_duzey_tanimlar(kaynak):
    """{ad: ast.dump(düğüm)} — sınıf/fonksiyon (dekoratörsüz) ve hyp ataması."""
    out = {}
    for n in ast.parse(kaynak).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            n2 = copy.deepcopy(n)
            n2.decorator_list = []
            out[n.name] = ast.dump(n2)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = ast.dump(n)
    return out


def gecici_dizin(ad):
    kok = Path(os.environ.get("TEMP") or tempfile.gettempdir())
    kok.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"t26_{ad}_", dir=kok))


def sentetik_veri(kok, veri, K, n_train=600, n_test=200, n_val=120, seed=0, val_parlak=False):
    """Sözleşme biçiminde sentetik veri yazar: kok/<veri>/{train,test}.pt, kok/splits/<veri>_val.json."""
    g = torch.Generator().manual_seed(seed)
    d = Path(kok) / veri
    d.mkdir(parents=True, exist_ok=True)
    tr_lab = (torch.arange(n_train) % K)[torch.randperm(n_train, generator=g)].to(torch.int64)
    te_lab = (torch.arange(n_test) % K)[torch.randperm(n_test, generator=g)].to(torch.int64)
    tr_im = torch.randint(0, 256, (n_train, 32, 32, 3), generator=g, dtype=torch.uint8)
    te_im = torch.randint(0, 256, (n_test, 32, 32, 3), generator=g, dtype=torch.uint8)
    perm = torch.randperm(n_train, generator=g)
    val_idx = sorted(perm[:n_val].tolist())
    train_idx = sorted(perm[n_val:].tolist())
    if val_parlak:  # val görüntüleri farklı dağılımdan → istatistik sızıntısı ölçülebilir olsun
        tr_im[val_idx] = torch.randint(200, 256, (n_val, 32, 32, 3), generator=g, dtype=torch.uint8)
    classes = [f"s{i}" for i in range(K)]
    torch.save({"images": tr_im, "labels": tr_lab, "classes": classes}, d / "train.pt")
    torch.save({"images": te_im, "labels": te_lab, "classes": classes}, d / "test.pt")
    sp = Path(kok) / "splits"
    sp.mkdir(parents=True, exist_ok=True)
    yol = sp / f"{veri}_val.json"
    yol.write_text(json.dumps({"seed": seed, "n_val": n_val, "train_idx": train_idx, "val_idx": val_idx}), encoding="utf-8")
    return {"train_idx": train_idx, "val_idx": val_idx, "split": yol, "veri_kok": Path(kok)}

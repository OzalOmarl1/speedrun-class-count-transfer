# -*- coding: utf-8 -*-
"""Kalibrasyon split'i: mevcut bir <veri>_val.json'un val_idx'ini AYNEN koruyup train_idx'ten katmanlı alt küme seçer.

  python -I scripts/veri_split_alt.py --veri cifar10 --n-sinif-basi 450 --ad cifar10_n450_val
Yöntem: rng = np.random.Generator(np.random.PCG64(20261012)); c = 0..K-1: idx_c = (ana train_idx ∩ etiket c), artan;
        secilen_c = rng.permutation(idx_c)[:n]; train_idx = sort(∪ secilen_c). val_idx = ana dosyanınki (değişmez).
Okuyucu: rakip_kos.py --split-json data/splits/<ad>.json (veri_sozlesmesi.yukle_split alanları).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veri_ortak as V  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--n-sinif-basi", type=int, required=True)
    ap.add_argument("--ad", required=True)
    a = ap.parse_args()
    ana_yol = V.SPLITS / f"{a.veri}_val.json"
    ana = json.loads(ana_yol.read_text(encoding="utf-8"))
    tr_pt = V.HAZIR / a.veri / "train.pt"
    lab = torch.load(tr_pt, map_location="cpu", weights_only=False)["labels"].numpy()
    K = int(lab.max()) + 1
    tri = np.asarray(ana["train_idx"])
    rng = np.random.Generator(np.random.PCG64(V.SEED))
    sec = []
    for c in range(K):
        idx_c = np.sort(tri[lab[tri] == c])
        sec.append(rng.permutation(idx_c)[:a.n_sinif_basi])
    yeni_tr = np.sort(np.concatenate(sec)).tolist()
    va = ana["val_idx"]
    assert set(yeni_tr) <= set(tri.tolist()) and set(yeni_tr).isdisjoint(va)
    tc = np.bincount(lab[yeni_tr], minlength=K)
    vc = np.bincount(lab[va], minlength=K)
    j = {"veri": a.veri, "seed": V.SEED, "n_val": len(va), "n_val_sinif_basi": int(vc.min()) if vc.min() == vc.max() else None,
         "n_train_split": len(yeni_tr), "n_train_sinif_basi": a.n_sinif_basi, "n_train_resmi": int(len(lab)), "K": K,
         "katmanli": True, "amac": f"kalibrasyon (K={K}, n_c={a.n_sinif_basi}; yalnız seçim tarafı — test için kullanılmaz)",
         "ana_split": str(ana_yol.relative_to(V.WS)).replace("\\", "/"), "ana_split_sha256": V.sha256_dosya(ana_yol),
         "val_idx_kaynak": "ana split'in val_idx'i AYNEN",
         "yontem": ("np.random.Generator(np.random.PCG64(seed)); c=0..K-1: idx_c = sort(ana train_idx ∩ {etiket=c}); "
                    "secilen_c = rng.permutation(idx_c)[:n]; train_idx = sort(∪ secilen_c). Kod: scripts/veri_split_alt.py"),
         "indis_tabani": "resmî train.pt sırası (0-tabanlı), artan",
         "train_pt": str(tr_pt.relative_to(V.WS)).replace("\\", "/"), "train_pt_sha256": V.sha256_dosya(tr_pt),
         "olusturan": "scripts/veri_split_alt.py", "tarih": V.simdi(), "train_idx": yeni_tr, "val_idx": va}
    yol = V.SPLITS / f"{a.ad}.json"
    yol.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    print({"dosya": str(yol), "sha256": V.sha256_dosya(yol), "n_train": len(yeni_tr), "n_val": len(va),
           "train_sinif_min_max": [int(tc.min()), int(tc.max())], "val_sinif_min_max": [int(vc.min()), int(vc.max())]})


if __name__ == "__main__":
    main()

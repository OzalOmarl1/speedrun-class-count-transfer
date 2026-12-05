# -*- coding: utf-8 -*-
"""
veri_sozlesmesi.py — WS ortak veri sözleşmesinin OKUYAN tarafı (üreten taraf: veri-hazirlayici).

Sözleşme (2.6, rakip-kurucu ↔ veri-hazirlayici):
  WS/data/hazir/<veri>/{train,test}.pt  = torch.save(dict(
        images  = uint8 tensör N×32×32×3 (NHWC; airbench'in kendi cifar10/{train,test}.pt biçimiyle aynı),
        labels  = int64 tensör N,
        classes = list[str]))
  WS/data/splits/<veri>_val.json = {"seed": int, "oran" | "n_val": ..., "train_idx": [...], "val_idx": [...]}
        (indisler RESMÎ train.pt sırasına göre)
  <veri> ∈ VERI_K.

Bölüm semantiği (bolum, egitim_kumesi):
  bolum='val'                       → eğitim = train.pt[train_idx], değerlendirme = train.pt[val_idx]
  bolum='test', egitim_kumesi='tam' → eğitim = train.pt (tümü),      değerlendirme = test.pt
  bolum='test', egitim_kumesi='split' → eğitim = train.pt[train_idx], değerlendirme = test.pt
İndisler artan sıraya dizilir (alt küme = resmî sıranın kısıtı) → airbench'in whitening başlangıcındaki
"ilk 5000 eğitim görüntüsü" val'den hiçbir örnek içermez.
"""
import hashlib
import json
from pathlib import Path

import torch

VERI_K = {"cifar10": 10, "cifar100": 100, "tinyimagenet32": 200, "imagenet32_100": 100}
WS = Path(__file__).resolve().parents[2]
VARSAYILAN_VERI_KOK = WS / "data" / "hazir"
VARSAYILAN_SPLIT_KOK = WS / "data" / "splits"


class SozlesmeHatasi(ValueError):
    pass


def sha256_dosya(yol, blok=1 << 20):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(blok), b""):
            h.update(b)
    return h.hexdigest()


def yukle_pt(yol):
    """{train,test}.pt'yi CPU'ya okur ve sözleşmeyi denetler."""
    yol = Path(yol)
    if not yol.exists():
        raise FileNotFoundError(f"veri dosyası yok: {yol} (veri-hazirlayici üretmeli)")
    d = torch.load(yol, map_location="cpu", weights_only=False)
    for k in ("images", "labels", "classes"):
        if k not in d:
            raise SozlesmeHatasi(f"{yol}: '{k}' anahtarı yok")
    im, lb, cl = d["images"], d["labels"], d["classes"]
    if not (isinstance(im, torch.Tensor) and im.dtype == torch.uint8 and im.dim() == 4 and tuple(im.shape[1:]) == (32, 32, 3)):
        raise SozlesmeHatasi(f"{yol}: images uint8 N×32×32×3 (NHWC) olmalı; gelen {getattr(im, 'dtype', type(im))} {tuple(getattr(im, 'shape', ()))}")
    if not (isinstance(lb, torch.Tensor) and lb.dtype == torch.int64 and lb.dim() == 1 and len(lb) == len(im)):
        raise SozlesmeHatasi(f"{yol}: labels int64 N olmalı; gelen {getattr(lb, 'dtype', type(lb))} {tuple(getattr(lb, 'shape', ()))}")
    if not (isinstance(cl, (list, tuple)) and all(isinstance(c, str) for c in cl)):
        raise SozlesmeHatasi(f"{yol}: classes list[str] olmalı")
    if len(lb) and (int(lb.min()) < 0 or int(lb.max()) >= len(cl)):
        raise SozlesmeHatasi(f"{yol}: etiket aralığı [0,{len(cl)}) dışında ({int(lb.min())}..{int(lb.max())})")
    return {"images": im, "labels": lb, "classes": list(cl)}


def yukle_split(yol, n_train):
    """split json'u okur; ayrıklık, aralık ve yineleme denetimi yapar. İndisleri artan sırada döndürür."""
    yol = Path(yol)
    if not yol.exists():
        raise FileNotFoundError(f"split dosyası yok: {yol} (veri-hazirlayici üretmeli)")
    j = json.loads(yol.read_text(encoding="utf-8"))
    for k in ("seed", "train_idx", "val_idx"):
        if k not in j:
            raise SozlesmeHatasi(f"{yol}: '{k}' anahtarı yok")
    if "oran" not in j and "n_val" not in j:
        raise SozlesmeHatasi(f"{yol}: 'oran' ya da 'n_val' yazılmalı (V3)")
    tr = torch.tensor(sorted(int(i) for i in j["train_idx"]), dtype=torch.int64)
    va = torch.tensor(sorted(int(i) for i in j["val_idx"]), dtype=torch.int64)
    for ad, t in (("train_idx", tr), ("val_idx", va)):
        if len(t) == 0:
            raise SozlesmeHatasi(f"{yol}: {ad} boş")
        if int(t.min()) < 0 or int(t.max()) >= n_train:
            raise SozlesmeHatasi(f"{yol}: {ad} [0,{n_train}) dışında")
        if len(torch.unique(t)) != len(t):
            raise SozlesmeHatasi(f"{yol}: {ad} yinelenen indis içeriyor")
    kesisim = set(tr.tolist()) & set(va.tolist())
    if kesisim:
        raise SozlesmeHatasi(f"{yol}: train_idx ∩ val_idx = {len(kesisim)} örnek (SIZINTI)")
    if "n_val" in j and int(j["n_val"]) != len(va):
        raise SozlesmeHatasi(f"{yol}: n_val={j['n_val']} ama len(val_idx)={len(va)}")
    return {"seed": j["seed"], "train_idx": tr, "val_idx": va, "ham": {k: v for k, v in j.items() if k not in ("train_idx", "val_idx")}}


def alt_kumeler(veri, bolum, egitim_kumesi=None, veri_kok=None, split_yolu=None):
    """(egitim, degerlendirme, bilgi) döndürür; her biri {'images','labels','classes','idx'} (CPU).
    idx: değerlendirme/eğitim örneklerinin kaynak dosyadaki indisleri (preds dosyası için)."""
    if veri not in VERI_K:
        raise SozlesmeHatasi(f"bilinmeyen veri '{veri}'; seçenekler {sorted(VERI_K)}")
    if bolum not in ("val", "test"):
        raise SozlesmeHatasi(f"bolum 'val' | 'test' olmalı; gelen {bolum}")
    veri_kok = Path(veri_kok) if veri_kok else VARSAYILAN_VERI_KOK
    split_yolu = Path(split_yolu) if split_yolu else VARSAYILAN_SPLIT_KOK / f"{veri}_val.json"
    if egitim_kumesi is None:
        egitim_kumesi = "split" if bolum == "val" else "tam"
    if bolum == "val" and egitim_kumesi != "split":
        raise SozlesmeHatasi("bolum='val' iken eğitim yalnız train_idx olabilir (egitim_kumesi='split')")
    if egitim_kumesi not in ("split", "tam"):
        raise SozlesmeHatasi(f"egitim_kumesi 'split' | 'tam' olmalı; gelen {egitim_kumesi}")

    tr_yol = veri_kok / veri / "train.pt"
    tr = yukle_pt(tr_yol)
    bilgi = {"veri": veri, "bolum": bolum, "egitim_kumesi": egitim_kumesi, "train_pt": str(tr_yol)}
    sp = None
    if bolum == "val" or egitim_kumesi == "split":
        sp = yukle_split(split_yolu, len(tr["labels"]))
        bilgi.update(split_json=str(split_yolu), split_seed=sp["seed"], split_sha256=sha256_dosya(split_yolu))

    def sec(d, idx):
        return {"images": d["images"][idx], "labels": d["labels"][idx], "classes": d["classes"], "idx": idx}

    tum = torch.arange(len(tr["labels"]))
    egitim = sec(tr, sp["train_idx"]) if egitim_kumesi == "split" else sec(tr, tum)
    if bolum == "val":
        deger = sec(tr, sp["val_idx"])
    else:
        te_yol = veri_kok / veri / "test.pt"
        te = yukle_pt(te_yol)
        if te["classes"] != tr["classes"]:
            raise SozlesmeHatasi("train.pt ve test.pt sınıf listeleri farklı")
        deger = sec(te, torch.arange(len(te["labels"])))
        bilgi["test_pt"] = str(te_yol)
    K = len(tr["classes"])
    if K != VERI_K[veri]:
        raise SozlesmeHatasi(f"{veri}: beklenen K={VERI_K[veri]}, dosyada {K} sınıf")
    if bolum == "val":
        assert not (set(egitim["idx"].tolist()) & set(deger["idx"].tolist())), "val ∩ train ≠ ∅"
    bilgi.update(n_egitim=len(egitim["labels"]), n_deger=len(deger["labels"]), num_classes=K)
    return egitim, deger, bilgi

# -*- coding: utf-8 -*-
"""veri_ortak.py — K2 veri hazırlama betiklerinin ortak yardımcıları (ÜRETEN taraf; okuyan taraf
varyantlar/ortak/veri_sozlesmesi.py). YALNIZ CPU: bu modül torch'tan ÖNCE içe aktarılır.

- GPU gizlenir (CUDA_VISIBLE_DEVICES=""), süreç BelowNormal önceliğe alınır (bn_kos.ps1 de alır), 2 iş parçacığı.
- Katmanlı split: seed=20261012, sınıf başına eşit n; indisler RESMÎ train sırasına göre ve artan.
- Görüntü başına sha256 (bayt-özdeş sızıntı), dHash-64 (yakın-kopya; Hamming eşiği).
"""
import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
if platform.system() == "Windows":
    import ctypes
    _k = ctypes.windll.kernel32
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)

WS = Path(__file__).resolve().parents[1]
DATA = WS / "data"
RAW = DATA / "raw"
HAZIR = DATA / "hazir"
SPLITS = DATA / "splits"
SEED = 20261012
DHASH_ESIKLER = (0, 2, 4, 6, 8, 10)
DHASH_BIRINCIL_ESIK = 4  # ön-sabit (sonuçlar görülmeden): Hamming ≤ 4 / 64 bit


def simdi():
    return datetime.now().isoformat(timespec="seconds")


def sha256_dosya(yol, blok=1 << 20):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(blok), b""):
            h.update(b)
    return h.hexdigest()


def md5_dosya(yol, blok=1 << 20):
    h = hashlib.md5()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(blok), b""):
            h.update(b)
    return h.hexdigest()


def katmanli_split(labels, n_sinif_basi, seed=SEED, K=None):
    """Sınıf başına n_sinif_basi örnek val'e. Yöntem (json'a da yazılır):
    rng = np.random.Generator(np.random.PCG64(seed)); c = 0..K-1 sırasıyla:
    idx_c = flatnonzero(labels == c) (artan); val_c = rng.permutation(idx_c)[:n]. val = sort(∪ val_c), train = geri kalan (artan)."""
    labels = np.asarray(labels)
    K = int(labels.max()) + 1 if K is None else K
    rng = np.random.Generator(np.random.PCG64(seed))
    val = []
    for c in range(K):
        idx_c = np.flatnonzero(labels == c)
        if len(idx_c) < n_sinif_basi:
            raise ValueError(f"sınıf {c}: {len(idx_c)} < {n_sinif_basi}")
        val.append(rng.permutation(idx_c)[:n_sinif_basi])
    val = np.sort(np.concatenate(val))
    maske = np.ones(len(labels), dtype=bool)
    maske[val] = False
    train = np.flatnonzero(maske)
    return train.tolist(), val.tolist()


SPLIT_YONTEM = ("np.random.Generator(np.random.PCG64(seed)); her sınıf c=0..K-1 sırasıyla: "
                "idx_c = flatnonzero(labels==c) (resmî train sırası, artan); val_c = rng.permutation(idx_c)[:n_val_sinif_basi]; "
                "val_idx = sort(∪ val_c); train_idx = kalan (artan). Kod: scripts/veri_ortak.py:katmanli_split")


def split_yaz(veri, labels, n_sinif_basi, train_pt, ek=None):
    labels = np.asarray(labels)
    K = int(labels.max()) + 1
    tr, va = katmanli_split(labels, n_sinif_basi, SEED, K)
    SPLITS.mkdir(parents=True, exist_ok=True)
    yol = SPLITS / f"{veri}_val.json"
    j = {"veri": veri, "seed": SEED, "n_val": len(va), "n_val_sinif_basi": n_sinif_basi,
         "n_train_split": len(tr), "n_train_resmi": int(len(labels)), "oran": len(va) / len(labels),
         "katmanli": True, "K": K, "yontem": SPLIT_YONTEM,
         "indis_tabani": "resmî train.pt sırası (0-tabanlı), artan",
         "train_pt": str(Path(train_pt).relative_to(WS)).replace("\\", "/"),
         "train_pt_sha256": sha256_dosya(train_pt), "olusturan": "scripts/veri_ortak.py:split_yaz", "tarih": simdi()}
    if ek:
        j.update(ek)
    j["train_idx"] = tr
    j["val_idx"] = va
    yol.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    # denetim
    vc = np.bincount(labels[va], minlength=K)
    tc = np.bincount(labels[tr], minlength=K)
    assert set(tr).isdisjoint(va) and len(tr) + len(va) == len(labels)
    return yol, {"split_json": str(yol.relative_to(WS)).replace("\\", "/"), "split_sha256": sha256_dosya(yol),
                 "n_train_split": len(tr), "n_val": len(va), "val_sinif_basi_min_max": [int(vc.min()), int(vc.max())],
                 "train_split_sinif_basi_min_max": [int(tc.min()), int(tc.max())], "train_idx_ilk5": tr[:5], "val_idx_ilk5": va[:5]}


def goruntu_sha256(images):
    """images: uint8 numpy N×H×W×C → list[hex] (C-sıralı bayt)."""
    images = np.ascontiguousarray(images)
    return [hashlib.sha256(images[i].tobytes()).hexdigest() for i in range(len(images))]


def bayt_ozdes(train_h, test_h):
    """train∩test bayt-özdeş: kaç test örneğinin baytları bir train örneğiyle aynı + iç yinelemeler."""
    trs = set(train_h)
    test_kesisim = [i for i, h in enumerate(test_h) if h in trs]
    return {"test_ornegi_train_ile_ozdes": len(test_kesisim),
            "farkli_hash_kesisimi": len(trs & set(test_h)),
            "train_ic_yineleme (N - benzersiz)": len(train_h) - len(trs),
            "test_ic_yineleme (N - benzersiz)": len(test_h) - len(set(test_h)),
            "_test_idx": test_kesisim}


def dhash64(images):
    """dHash-64: gri ton (PIL 'L'), PIL BILINEAR ile 9×8'e küçült, yatay komşu farkı (sol > sağ) → 64 bit.
    images: uint8 N×H×W×3 → uint64 N."""
    from PIL import Image
    out = np.empty(len(images), dtype=np.uint64)
    agirlik = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    for i in range(len(images)):
        g = np.asarray(Image.fromarray(images[i]).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
        bit = (g[:, :-1] > g[:, 1:]).reshape(-1).astype(np.uint64)
        out[i] = np.bitwise_or.reduce(bit * agirlik)
    return out


def hamming_en_yakin(sorgu, havuz, parca=256):
    """Her sorgu için havuzdaki en küçük Hamming uzaklığı ve o uzaklıktaki ilk havuz indisi."""
    dmin = np.empty(len(sorgu), dtype=np.int16)
    amin = np.empty(len(sorgu), dtype=np.int64)
    for s in range(0, len(sorgu), parca):
        x = np.bitwise_xor(sorgu[s:s + parca, None], havuz[None, :])
        d = np.bitwise_count(x)
        amin[s:s + parca] = d.argmin(1)
        dmin[s:s + parca] = d.min(1)
    return dmin, amin


def esik_sayimlari(dmin, esikler=DHASH_ESIKLER):
    return {f"<= {t}": int((dmin <= t).sum()) for t in esikler}


def json_yaz(yol, obj):
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    Path(yol).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def sinif_ozet(labels, K):
    c = np.bincount(np.asarray(labels), minlength=K)
    return {"K": K, "n_c_min": int(c.min()), "n_c_medyan": float(np.median(c)), "n_c_max": int(c.max()),
            "dengesizlik_orani_max_min": float(c.max() / max(c.min(), 1)), "bos_sinif": int((c == 0).sum())}


def pt_kaydet(yol, images, labels, classes):
    """Sözleşme biçimi: images uint8 N×32×32×3 NHWC, labels int64 N, classes list[str]."""
    images = np.ascontiguousarray(images, dtype=np.uint8)
    assert images.ndim == 4 and images.shape[1:] == (32, 32, 3), images.shape
    d = {"images": torch.from_numpy(images), "labels": torch.as_tensor(np.asarray(labels), dtype=torch.int64),
         "classes": [str(c) for c in classes]}
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, yol)
    return {"dosya": str(Path(yol).relative_to(WS)).replace("\\", "/"), "boyut_B": Path(yol).stat().st_size,
            "sha256": sha256_dosya(yol), "N": int(images.shape[0])}

# -*- coding: utf-8 -*-
"""ImageNet32 (Chrabaszcz, Loshchilov & Hutter 2017; box filtresi; resmî image-net.org npz) → CMC ImageNet-100
alt kümesi (`imagenet32_100`) sözleşme biçimi. Zip'ler AÇILMAZ: npz üyeleri bellekte okunur, np.load(allow_pickle=False).

  python -I scripts/veri_hazirla_imagenet32.py               # tam: train + val → train.pt, test.pt, split
  python -I scripts/veri_hazirla_imagenet32.py --yalniz-val  # yalnız val zip'i ile format/etiket eşlemesi denetimi (dosya yazmaz)
Girdi:  data/raw/imagenet32/Imagenet32_{train,val}_npz.zip
        data/raw/imagenet32_meta/imagenet100.txt (HobbitLong/CMC@7b227be0), map_clsloc.txt (PatrykChrabaszcz/Imagenet32_Scripts@108b1209)
Çıktı:  data/hazir/imagenet32_100/{train,test}.pt, kaynak_idx.pt, hazirlama.json; data/splits/imagenet32_100_val.json
  train.pt = resmî ImageNet32 train'in 100 sınıfının TÜMÜ (batch 1..10 sırası, batch içi satır sırası)
  test.pt  = resmî ImageNet32 val'in (ILSVRC2012 val) aynı 100 sınıfı (50/sınıf = 5 000) = KİLİTLİ TEST
Etiket: npz 'labels' 1-tabanlı, map_clsloc.txt sırası (ImageNet devkit) → bizim etiket = sorted(CMC wnid) içindeki sıra.
"""
import argparse
import hashlib
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veri_ortak as V  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

VERI = "imagenet32_100"
RAWD = V.RAW / "imagenet32"
META = V.RAW / "imagenet32_meta"
URL = "https://image-net.org/data/downsample/"
# Referans: sunucu Content-Length (2026-10-12) + TFDS checksums.tsv (tensorflow/datasets@530e2ebd, imagenet_resized) sha256
REF = {"Imagenet32_train_npz.zip": (3580435279, "94226337ecc1b0309d9fcd0167127aaadc931587035fbcb53925235edbaec4fc"),
       "Imagenet32_val_npz.zip": (139697668, "013990e6dec1237dcd1f9beadbab81ead6604cc119af5cacbfb59ae28148377a")}
CMC_SHA = "79f3f1552ccc478ce24bd934b4573625db584ddc1f4643ae23c994a94cb11397"
MAP_SHA = "1dd44b44b70cbdb05781d3b49851bfa25a82486f47b2957a29eac1f98da4441d"


def zip_dogrula(ad, rapor):
    yol = RAWD / ad
    boyut, sha_ref = REF[ad]
    sha = V.sha256_dosya(yol)
    r = {"dosya": str(yol.relative_to(V.WS)).replace("\\", "/"), "url": URL + ad, "boyut_B": yol.stat().st_size,
         "boyut_ref_B": boyut, "sha256": sha, "sha256_ref_tfds": sha_ref, "eslesti": sha == sha_ref and yol.stat().st_size == boyut}
    rapor.setdefault("arsivler", {})[ad] = r
    with open(V.RAW / "indirme.log", "a", encoding="utf-8") as f:
        f.write(f"{V.simdi().replace('T', ' ')} {ad} {r['boyut_B']} B sha256={sha} (TFDS ref: {'ESLESTI' if r['eslesti'] else 'ESLESMEDI'})\n")
    if not r["eslesti"]:
        raise SystemExit(f"{ad}: sha256/boyut referansla uyuşmadı: {r}")
    return yol


def npz_uyeleri(zyol):
    """zip içindeki .npz üyelerini (ad, dict) olarak sırayla verir; batch numarasına göre sıralı."""
    with zipfile.ZipFile(zyol) as z:
        adlar = [a for a in z.namelist() if a.endswith(".npz")]

        def anahtar(a):
            kok = Path(a).stem
            son = kok.rsplit("_", 1)[-1]
            return (int(son) if son.isdigit() else 0, a)

        for a in sorted(adlar, key=anahtar):
            b = z.read(a)
            with np.load(io.BytesIO(b), allow_pickle=False) as npz:
                yield a, hashlib.sha256(b).hexdigest(), {k: npz[k] for k in npz.files if k in ("data", "labels")}, list(npz.files)


def siniflar():
    cmc_yol, map_yol = META / "imagenet100.txt", META / "map_clsloc.txt"
    s_cmc, s_map = V.sha256_dosya(cmc_yol), V.sha256_dosya(map_yol)
    if s_cmc != CMC_SHA or s_map != MAP_SHA:
        raise SystemExit(f"meta sha256 değişmiş: cmc {s_cmc} map {s_map}")
    cmc = sorted(set(cmc_yol.read_text(encoding="utf-8").split()))
    assert len(cmc) == 100, len(cmc)
    harita = {}
    for satir in map_yol.read_text(encoding="utf-8").splitlines():
        t = satir.split()
        if len(t) >= 3:
            harita[t[0]] = (int(t[1]), t[2])
    eksik = [w for w in cmc if w not in harita]
    assert not eksik, eksik
    orj_to_yeni = np.full(1001, -1, dtype=np.int64)
    for i, w in enumerate(cmc):
        orj_to_yeni[harita[w][0]] = i
    return cmc, [harita[w][1] for w in cmc], orj_to_yeni, {"imagenet100_txt_sha256": s_cmc, "map_clsloc_txt_sha256": s_map,
                                                          "orj_etiket_1taban": [harita[w][0] for w in cmc]}


def sec(zyol, orj_to_yeni, bilgi_ad, rapor):
    ims, lbs, kaynak = [], [], []
    uye_bilgi = []
    for bno, (ad, sha, d, anahtarlar) in enumerate(npz_uyeleri(zyol)):
        lab = np.asarray(d["labels"]).astype(np.int64).reshape(-1)
        data = np.asarray(d["data"])
        assert data.dtype == np.uint8 and data.shape == (len(lab), 3072), (data.dtype, data.shape)
        assert lab.min() >= 1 and lab.max() <= 1000, (lab.min(), lab.max())
        yeni = orj_to_yeni[lab]
        m = np.flatnonzero(yeni >= 0)
        ims.append(data[m].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        lbs.append(yeni[m])
        kaynak.append(np.stack([np.full(len(m), bno), m], 1))
        uye_bilgi.append({"uye": ad, "sha256": sha, "anahtarlar": anahtarlar, "N": int(len(lab)), "secilen": int(len(m)),
                          "etiket_min_max": [int(lab.min()), int(lab.max())]})
    rapor[bilgi_ad] = {"uyeler": uye_bilgi, "N_toplam_kaynak": int(sum(u["N"] for u in uye_bilgi))}
    return np.ascontiguousarray(np.concatenate(ims)), np.concatenate(lbs), np.concatenate(kaynak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yalniz-val", action="store_true")
    a = ap.parse_args()
    rapor = {"veri": VERI, "baslangic": V.simdi(), "kaynak": "ImageNet32x32 (Chrabaszcz ve ark. 2017, arXiv:1707.08819), resmî "
             "image-net.org/data/downsample npz sürümü (box filtresi; etiket 1-tabanlı map_clsloc.txt sırası)",
             "sinif_listesi": "CMC ImageNet-100 (Tian, Krishnan & Isola 2020, arXiv:1906.05849) — "
             "https://raw.githubusercontent.com/HobbitLong/CMC/7b227be0b10ef4e526c72af07664f5079ed9ee09/imagenet100.txt",
             "etiket_haritasi": "https://raw.githubusercontent.com/PatrykChrabaszcz/Imagenet32_Scripts/108b12098cdd7129de0e3b1dbacab2a483b0e729/map_clsloc.txt",
             "sinif_sirasi": "sorted(CMC wnid listesi)"}
    wnids, classes, orj_to_yeni, sb = siniflar()
    rapor.update(sb)
    K = len(classes)
    te_im, te_lb, te_kay = sec(zip_dogrula("Imagenet32_val_npz.zip", rapor), orj_to_yeni, "val_kaynak", rapor)
    te_c = np.bincount(te_lb, minlength=K)
    rapor["test_N"] = int(len(te_lb))
    rapor["test_sinif_basi_hep_50"] = bool((te_c == 50).all())  # bütünlük (beklenen yapı); dağılım raporu değil
    if a.yalniz_val:
        rapor["mod"] = "yalniz-val (dosya yazılmadı)"
        rapor["bitis"] = V.simdi()
        V.json_yaz(V.DATA / "loglar" / "imagenet32_yalniz_val_denetim.json", rapor)
        print({k: rapor[k] for k in ("test_N", "test_sinif_basi_hep_50")}, rapor["val_kaynak"], rapor["arsivler"])
        return
    tr_im, tr_lb, tr_kay = sec(zip_dogrula("Imagenet32_train_npz.zip", rapor), orj_to_yeni, "train_kaynak", rapor)
    out = V.HAZIR / VERI
    rapor["train_pt"] = V.pt_kaydet(out / "train.pt", tr_im, tr_lb, classes)
    rapor["test_pt"] = V.pt_kaydet(out / "test.pt", te_im, te_lb, classes)
    torch.save({"train_kaynak_batch_satir": torch.from_numpy(tr_kay), "test_kaynak_satir": torch.from_numpy(te_kay[:, 1]),
                "wnids": wnids, "not": "train: (npz batch sırası 0..9, batch içi satır); test: val_data.npz satırı"}, out / "kaynak_idx.pt")
    rapor["kaynak_idx_pt_sha256"] = V.sha256_dosya(out / "kaynak_idx.pt")
    V.json_yaz(out / "wnids.json", {"wnids": wnids, "classes": classes})
    rapor["K"] = K
    rapor["train_sinif"] = V.sinif_ozet(tr_lb, K)
    yol, sp = V.split_yaz(VERI, tr_lb, 50, out / "train.pt",
                          ek={"kullanim": "ImageNet32-100 seçim kümesi (train'den 50/sınıf); resmî val (100 sınıf) = test.pt (KİLİTLİ)"})
    rapor["split"] = sp
    rapor["bitis"] = V.simdi()
    V.json_yaz(out / "hazirlama.json", rapor)
    print({k: rapor[k] for k in ("K", "train_sinif", "test_N", "test_sinif_basi_hep_50")})
    print(rapor["train_pt"], rapor["test_pt"], sp)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""CIFAR-10/100 python arşivini (md5 doğrulanmış) sözleşme biçimine dönüştürür. Arşiv diske AÇILMAZ:
tar.gz üyeleri bellekte okunur (kısıtlı unpickler: yalnız numpy dizi yeniden kurucuları).

  python -I scripts/veri_hazirla_cifar.py --veri cifar100|cifar10
Çıktı: data/hazir/<veri>/{train,test}.pt [, coarse.pt], data/splits/<veri>_val.json, data/hazir/<veri>/hazirlama.json
"""
import argparse
import io
import pickle
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veri_ortak as V  # noqa: E402  (önce: CUDA gizle, BelowNormal, 2 thread)
import numpy as np  # noqa: E402
import torch  # noqa: E402

RESMI = {  # torchvision.datasets.CIFAR10/100 içindeki resmî md5 (arşiv)
    "cifar100": {"arsiv": "cifar-100-python.tar.gz", "md5": "eb9058c3a382ffc7106e4002c42a8d85",
                 "url": "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz", "kok": "cifar-100-python",
                 "train": ["train"], "test": ["test"], "meta": "meta", "etiket": "fine_labels", "adlar": "fine_label_names",
                 "val_sinif_basi": 50},
    "cifar10": {"arsiv": "cifar-10-python.tar.gz", "md5": "c58f30108f718f92721af3b95e74349a",
                "url": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", "kok": "cifar-10-batches-py",
                "train": [f"data_batch_{i}" for i in range(1, 6)], "test": ["test_batch"], "meta": "batches.meta",
                "etiket": "labels", "adlar": "label_names", "val_sinif_basi": 500},
}
# torchvision'ın batch başına md5'leri (arşiv içi üyeler) — ikinci bütünlük katmanı
UYE_MD5 = {
    "cifar100": {"train": "16019d7e3df5f24257cddd939b257f8d", "test": "f0ef6b0ae62326f3e7ffdfab6717acfc",
                 "meta": "7973b15100ade9c7d40fb424638fde48"},
    "cifar10": {"data_batch_1": "c99cafc152244af753f735de768cd75f", "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
                "data_batch_3": "54ebc095f3ab1f0389bbae665268c751", "data_batch_4": "634d18415352ddfa80567beed471001a",
                "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb", "test_batch": "40351d587109b95175f43aff81a1287e",
                "batches.meta": "5ff9c542aee3614f3951f8cda6e48888"},
}


class KisitliUnpickler(pickle.Unpickler):
    IZINLI = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
              ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
              ("numpy._core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) in self.IZINLI:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"izinsiz sınıf: {module}.{name}")


def oku(tf, ad, md5_beklenen):
    import hashlib
    b = tf.extractfile(ad).read()
    md5 = hashlib.md5(b).hexdigest()
    d = KisitliUnpickler(io.BytesIO(b), encoding="latin1").load()
    return d, md5, md5 == md5_beklenen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, choices=list(RESMI))
    a = ap.parse_args()
    R = RESMI[a.veri]
    arsiv = V.RAW / R["arsiv"]
    rapor = {"veri": a.veri, "baslangic": V.simdi(), "kaynak_url": R["url"], "arsiv": str(arsiv.relative_to(V.WS)).replace("\\", "/"),
             "arsiv_boyut_B": arsiv.stat().st_size}
    md5 = V.md5_dosya(arsiv)
    rapor.update(arsiv_md5=md5, arsiv_md5_resmi=R["md5"], arsiv_md5_eslesti=md5 == R["md5"], arsiv_sha256=V.sha256_dosya(arsiv))
    if md5 != R["md5"]:
        raise SystemExit(f"MD5 UYUŞMADI: {md5} != {R['md5']}")
    uye_md5 = {}
    with tarfile.open(arsiv, "r:gz") as tf:
        rapor["arsiv_uye_sayisi"] = len(tf.getmembers())
        rapor["arsiv_uyeleri"] = sorted(m.name for m in tf.getmembers())

        def parca(adlar):
            ims, lbs, coarse = [], [], []
            for ad in adlar:
                d, m, ok = oku(tf, f"{R['kok']}/{ad}", UYE_MD5[a.veri][ad])
                uye_md5[ad] = {"md5": m, "eslesti": ok}
                ims.append(np.asarray(d["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
                lbs.append(np.asarray(d[R["etiket"]], dtype=np.int64))
                if "coarse_labels" in d:
                    coarse.append(np.asarray(d["coarse_labels"], dtype=np.int64))
            return (np.concatenate(ims), np.concatenate(lbs), np.concatenate(coarse) if coarse else None)

        tr_im, tr_lb, tr_co = parca(R["train"])
        te_im, te_lb, te_co = parca(R["test"])
        meta, m, ok = oku(tf, f"{R['kok']}/{R['meta']}", UYE_MD5[a.veri][R["meta"]])
        uye_md5[R["meta"]] = {"md5": m, "eslesti": ok}
    rapor["uye_md5"] = uye_md5
    if not all(v["eslesti"] for v in uye_md5.values()):
        raise SystemExit(f"üye md5 uyuşmadı: {uye_md5}")
    classes = list(meta[R["adlar"]])
    K = len(classes)
    out = V.HAZIR / a.veri
    rapor["train_pt"] = V.pt_kaydet(out / "train.pt", tr_im, tr_lb, classes)
    rapor["test_pt"] = V.pt_kaydet(out / "test.pt", te_im, te_lb, classes)
    rapor["classes_ilk5"] = classes[:5]
    rapor["K"] = K
    rapor["train_sinif"] = V.sinif_ozet(tr_lb, K)
    # test: yalnız N ve K bütünlüğü (dağılım istatistiği raporlanmaz — test kilidi ruhu)
    rapor["test_N"] = int(len(te_lb))
    rapor["test_etiket_araligi_gecerli"] = bool(te_lb.min() >= 0 and te_lb.max() < K)
    if tr_co is not None:
        cc = list(meta["coarse_label_names"])
        f2c = np.full(K, -1, dtype=np.int64)
        for f, c in zip(tr_lb, tr_co):
            if f2c[f] == -1:
                f2c[f] = c
            elif f2c[f] != c:
                raise SystemExit("fine→coarse eşlemesi tutarsız (train)")
        test_tutarli = bool((f2c[te_lb] == te_co).all())
        torch.save({"train_coarse": torch.from_numpy(tr_co), "test_coarse": torch.from_numpy(te_co),
                    "coarse_classes": cc, "fine_to_coarse": torch.from_numpy(f2c),
                    "not": "yalnız hata analizi (K3.5/K5); test_coarse = fine_to_coarse[test.labels] (aynı bilgi)"},
                   out / "coarse.pt")
        rapor["coarse_pt"] = {"dosya": "data/hazir/cifar100/coarse.pt", "sha256": V.sha256_dosya(out / "coarse.pt"),
                              "coarse_K": len(cc), "fine_per_coarse_min_max": [int(np.bincount(f2c).min()), int(np.bincount(f2c).max())],
                              "test_eslemesi_tutarli": test_tutarli}
    yol, sp = V.split_yaz(a.veri, tr_lb, R["val_sinif_basi"], out / "train.pt",
                          ek={"kullanim": ("CIFAR-10 REPLİKASYONUNDA KULLANILMAZ (replikasyon = tam 50k train → resmî test, "
                                           "literatür protokolü); yalnız sözleşme tutarlılığı / olası val tanılaması için")
                              if a.veri == "cifar10" else "CIFAR-100 seçim/arama kümesi (§5.3): bütün seçim val'de"})
    rapor["split"] = sp
    rapor["bitis"] = V.simdi()
    V.json_yaz(out / "hazirlama.json", rapor)
    print({k: rapor[k] for k in ("veri", "arsiv_md5_eslesti", "K", "train_sinif", "test_N")})
    print(rapor["train_pt"], rapor["test_pt"], sp["n_train_split"], sp["n_val"], sp["val_sinif_basi_min_max"])


if __name__ == "__main__":
    main()

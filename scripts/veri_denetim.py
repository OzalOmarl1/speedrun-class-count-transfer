# -*- coding: utf-8 -*-
"""K2 doğrulama: GERÇEK sözleşme dosyalarını OKUYAN tarafın koduyla (varyantlar/ortak/veri_sozlesmesi.py,
port_ortak.py) yükler ve denetler. YALNIZ CPU, BelowNormal, 2 thread. Test dosyaları yalnız bütünlük için okunur
(şekil/dtype/etiket aralığı/sınıf listesi/N); test etiket dağılımı raporlanmaz, model değerlendirmesi YOK.

  python -I scripts/veri_denetim.py
Çıktı: data/loglar/veri_denetim.json (+ stdout özet). Çıkış kodu: 0 = hepsi GEÇTİ.
Denetimler (veri başına; dosya yoksa 'YOK'):
  pt   : vs.yukle_pt(train/test) → uint8 N×32×32×3 NHWC, int64 N, classes list[str], etiket ∈ [0,K)
  K    : len(classes) = VERI_K[veri]; train.classes == test.classes; N beklenen
  split: vs.yukle_split → ayrık, aralıkta, yinelemesiz; train∪val = tam train; sınıf başına val/train_split sayıları;
         split json'daki train_pt_sha256 == gerçek train.pt sha256
  alt  : vs.alt_kumeler(veri,'val') ve ('test','split'/'tam') → n_egitim/n_deger beklenen
  port : port_ortak.veri_al (cihaz=cpu) val koşulunda eğitim/değerlendirme etiketleri = split indisleri
  kilit: rakip_kos.py --bolum test (cifar10 dışı) GERÇEK veri kökü ile rc=3 (TEST KİLİDİ) — veri okunmadan
  kalibrasyon: cifar10_n450_val.json (val_idx = cifar10_val val_idx; 450/sınıf)
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veri_ortak as V  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(V.WS / "varyantlar" / "ortak"))
import veri_sozlesmesi as vs  # noqa: E402
import port_ortak as po  # noqa: E402

BEKLENEN = {  # veri: (N_train, N_test, K, val/sınıf)  — imagenet32_100 N_train değişken (None)
    "cifar10": (50000, 10000, 10, 500),
    "cifar100": (50000, 10000, 100, 50),
    "tinyimagenet32": (100000, 10000, 200, 50),
    "imagenet32_100": (None, 5000, 100, 50),
}
SONUC = {"tarih": V.simdi(), "torch": torch.__version__, "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "veriler": {}}
HATALAR = []


def kontrol(veri, ad, kosul, ayrinti=""):
    SONUC["veriler"].setdefault(veri, {}).setdefault("kontroller", {})[ad] = "GEÇTİ" if kosul else f"KALDI {ayrinti}"
    if not kosul:
        HATALAR.append(f"{veri}:{ad} {ayrinti}")


def denetle(veri):
    Ntr, Nte, K, nv = BEKLENEN[veri]
    d = V.HAZIR / veri
    if not (d / "train.pt").exists():
        SONUC["veriler"][veri] = {"durum": "YOK (henüz üretilmedi)"}
        return
    r = SONUC["veriler"].setdefault(veri, {})
    tr = vs.yukle_pt(d / "train.pt")
    te = vs.yukle_pt(d / "test.pt")
    kontrol(veri, "pt_sozlesme_train_test", True)
    r["sha256"] = {"train.pt": vs.sha256_dosya(d / "train.pt"), "test.pt": vs.sha256_dosya(d / "test.pt")}
    kontrol(veri, "K", len(tr["classes"]) == K == vs.VERI_K[veri], f"{len(tr['classes'])}")
    kontrol(veri, "classes_train_eq_test", tr["classes"] == te["classes"])
    kontrol(veri, "classes_benzersiz", len(set(tr["classes"])) == K)
    kontrol(veri, "N_train", Ntr is None or len(tr["labels"]) == Ntr, f"{len(tr['labels'])}")
    kontrol(veri, "N_test", len(te["labels"]) == Nte, f"{len(te['labels'])}")
    kontrol(veri, "contiguous_NHWC", tr["images"].is_contiguous() and te["images"].is_contiguous())
    trl = tr["labels"].numpy()
    c = np.bincount(trl, minlength=K)
    r["train_n_c"] = {"min": int(c.min()), "medyan": float(np.median(c)), "max": int(c.max()), "toplam": int(c.sum())}
    kontrol(veri, "train_bos_sinif_yok", (c > 0).all())
    sp_yol = V.SPLITS / f"{veri}_val.json"
    sp = vs.yukle_split(sp_yol, len(trl))
    j = json.loads(sp_yol.read_text(encoding="utf-8"))
    ti, vi = sp["train_idx"].numpy(), sp["val_idx"].numpy()
    kontrol(veri, "split_seed", j["seed"] == V.SEED, str(j["seed"]))
    kontrol(veri, "split_ayrik_ve_tam", len(set(ti) & set(vi)) == 0 and len(ti) + len(vi) == len(trl))
    kontrol(veri, "split_artan_sirali", list(j["train_idx"]) == sorted(j["train_idx"]) and list(j["val_idx"]) == sorted(j["val_idx"]))
    vc, tc = np.bincount(trl[vi], minlength=K), np.bincount(trl[ti], minlength=K)
    kontrol(veri, "val_sinif_basi", (vc == nv).all(), f"{vc.min()}..{vc.max()}")
    kontrol(veri, "train_split_sinif_basi", ((c - nv) == tc).all())
    kontrol(veri, "split_train_pt_sha_eslesir", j.get("train_pt_sha256") == r["sha256"]["train.pt"])
    r["split"] = {"dosya": str(sp_yol.relative_to(V.WS)).replace("\\", "/"), "sha256": vs.sha256_dosya(sp_yol),
                  "n_train_split": int(len(ti)), "n_val": int(len(vi)), "val_sinif_basi": [int(vc.min()), int(vc.max())],
                  "train_split_n_c": {"min": int(tc.min()), "medyan": float(np.median(tc)), "max": int(tc.max())}}
    eg, de, b = vs.alt_kumeler(veri, "val")
    kontrol(veri, "alt_kumeler_val", (b["n_egitim"], b["n_deger"]) == (len(ti), len(vi)))
    _, _, b2 = vs.alt_kumeler(veri, "test", "split")
    _, _, b3 = vs.alt_kumeler(veri, "test", "tam")
    kontrol(veri, "alt_kumeler_test_split_tam", (b2["n_egitim"], b2["n_deger"], b3["n_egitim"]) == (len(ti), Nte, len(trl)))
    # port yükleyici (cpu) — val koşulunda
    po.AYAR.update(veri=veri, bolum="val", egitim_kumesi=None, veri_kok=None, split_yolu=None, cihaz="cpu",
                   isinma_rastgele_etiket=False)
    po._ONBELLEK.clear()
    tre, dee = po.veri_al(True), po.veri_al(False)
    kontrol(veri, "port_veri_al_val", torch.equal(tre["labels"], tr["labels"][sp["train_idx"]]) and
            torch.equal(dee["labels"], tr["labels"][sp["val_idx"]]) and tre["images"].device.type == "cpu")
    kontrol(veri, "port_num_classes", po.num_classes() == K)
    po._ONBELLEK.clear()


def kalibrasyon():
    y = V.SPLITS / "cifar10_n450_val.json"
    if not y.exists():
        SONUC["kalibrasyon_cifar10_n450"] = "YOK"
        return
    lab = torch.load(V.HAZIR / "cifar10" / "train.pt", weights_only=False)["labels"].numpy()
    sp = vs.yukle_split(y, len(lab))
    ana = json.loads((V.SPLITS / "cifar10_val.json").read_text(encoding="utf-8"))
    ti, vi = sp["train_idx"].numpy(), sp["val_idx"].numpy()
    kontrol("cifar10_n450", "val_idx_ana_ile_ayni", vi.tolist() == sorted(ana["val_idx"]))
    kontrol("cifar10_n450", "train_idx_ana_train_alt_kumesi", set(ti.tolist()) <= set(ana["train_idx"]))
    kontrol("cifar10_n450", "train_450_sinif_basi", (np.bincount(lab[ti], minlength=10) == 450).all())
    kontrol("cifar10_n450", "seed", sp["seed"] == V.SEED)
    eg, de, b = vs.alt_kumeler("cifar10", "val", None, None, y)
    kontrol("cifar10_n450", "alt_kumeler_val", (b["n_egitim"], b["n_deger"]) == (4500, 5000))
    SONUC["veriler"]["cifar10_n450"]["split"] = {"dosya": "data/splits/cifar10_n450_val.json", "sha256": vs.sha256_dosya(y),
                                                 "n_train": int(len(ti)), "n_val": int(len(vi))}


def kilit():
    kilit_dosya = V.WS / "sonuclar" / "TEST_KILIDI_ACIK"
    SONUC["test_kilidi_dosyasi_var"] = kilit_dosya.exists()
    for veri in ("cifar100", "tinyimagenet32", "imagenet32_100"):
        rd = Path(tempfile.mkdtemp(prefix="t26_kilit_", dir=os.environ.get("TEMP")))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8")
        p = subprocess.run([sys.executable, str(V.WS / "scripts" / "rakip_kos.py"), "--betik", "airbench94", "--veri", veri,
                            "--bolum", "test", "--seed", "0", "--cihaz", "cpu", "--cikti", str(rd), "--egitim-kumesi", "split"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120)
        kontrol("test_kilidi", veri, p.returncode == 3 and "TEST KİLİDİ" in p.stderr and not (rd / "metrics.json").exists(),
                f"rc={p.returncode}")


def main():
    for veri in BEKLENEN:
        denetle(veri)
    kalibrasyon()
    kilit()
    SONUC["cuda_baslatildi_mi"] = torch.cuda.is_initialized()
    kontrol("genel", "cuda_baslatilmadi", not torch.cuda.is_initialized())
    SONUC["ozet"] = {"hata": HATALAR, "durum": "GEÇTİ" if not HATALAR else "KALDI",
                     "kontrol_sayisi": sum(len(v.get("kontroller", {})) for v in SONUC["veriler"].values())}
    V.json_yaz(V.DATA / "loglar" / "veri_denetim.json", SONUC)
    print(json.dumps(SONUC, ensure_ascii=False, indent=1))
    return 0 if not HATALAR else 1


if __name__ == "__main__":
    sys.exit(main())

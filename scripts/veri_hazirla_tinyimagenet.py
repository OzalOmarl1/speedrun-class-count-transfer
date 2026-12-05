# -*- coding: utf-8 -*-
"""Tiny-ImageNet-200 (cs231n zip) → 32×32 sözleşme biçimi. Zip AÇILMAZ (exFAT'te 120k küçük dosya yavaş):
JPEG'ler zip içinden okunur (zipfile CRC denetimiyle), PIL ile RGB'ye çevrilir, 64×64 → 32×32 **Image.BOX**
(Chrabaszcz, Loshchilov & Hutter 2017 ImageNet32 ile aynı yöntem).

  python -I scripts/veri_hazirla_tinyimagenet.py
Çıktı: data/hazir/tinyimagenet32/{train,test}.pt, data/splits/tinyimagenet32_val.json, data/hazir/tinyimagenet32/hazirlama.json
  train.pt = resmî train 100 000 (500/sınıf); test.pt = resmî VAL 10 000 (50/sınıf, etiketli) = KİLİTLİ TEST.
  Resmî test/ (10 000, etiketsiz) KULLANILMAZ. Sınıf sırası: sorted(wnids.txt); ad: words.txt.
"""
import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veri_ortak as V  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import PIL  # noqa: E402

ZIP = V.RAW / "tinyimagenet" / "tiny-imagenet-200.zip"
URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"  # http:// → 301 → https://
MD5_REF = "90528d7ca1a48142e341f4ef8d21d0de"  # SJTU aynası + pytorch-ood yükleyicisi (aynı URL); Stanford'un kendi yayımladığı hash yok
BOYUT_REF = 248100043  # sunucu Content-Length (2026-10-12)
VERI = "tinyimagenet32"


def main():
    rapor = {"veri": VERI, "baslangic": V.simdi(), "kaynak_url": URL, "arsiv": str(ZIP.relative_to(V.WS)).replace("\\", "/"),
             "arsiv_boyut_B": ZIP.stat().st_size, "arsiv_boyut_ref_B": BOYUT_REF, "pillow": PIL.__version__}
    md5, sha = V.md5_dosya(ZIP), V.sha256_dosya(ZIP)
    rapor.update(arsiv_md5=md5, arsiv_md5_ref=MD5_REF, arsiv_md5_eslesti=md5 == MD5_REF, arsiv_sha256=sha,
                 arsiv_boyut_eslesti=ZIP.stat().st_size == BOYUT_REF)
    with open(V.RAW / "indirme.log", "a", encoding="utf-8") as f:
        f.write(f"{V.simdi().replace('T', ' ')} tiny-imagenet-200.zip {ZIP.stat().st_size} B md5={md5} "
                f"(ref {MD5_REF}: {'ESLESTI' if md5 == MD5_REF else 'ESLESMEDI'}) sha256={sha}\n")
    if md5 != MD5_REF:
        raise SystemExit(f"MD5 uyuşmadı: {md5}")
    kok = "tiny-imagenet-200/"
    with zipfile.ZipFile(ZIP) as z:
        adlar = z.namelist()
        rapor["zip_uye_sayisi"] = len(adlar)
        jpeg = [a for a in adlar if a.endswith(".JPEG")]
        rapor["zip_jpeg_sayisi"] = {"train": sum(a.startswith(kok + "train/") for a in jpeg),
                                    "val": sum(a.startswith(kok + "val/") for a in jpeg),
                                    "test (etiketsiz, kullanılmaz)": sum(a.startswith(kok + "test/") for a in jpeg)}
        wnids_dosya = z.read(kok + "wnids.txt").decode("utf-8").split()
        wnids = sorted(wnids_dosya)
        rapor["wnids_txt_sirali_mi"] = wnids == wnids_dosya
        words = {}
        for satir in z.read(kok + "words.txt").decode("utf-8").splitlines():
            if "\t" in satir:
                w, ad = satir.split("\t", 1)
                words[w] = ad.strip()
        classes = [words[w] for w in wnids]
        cidx = {w: i for i, w in enumerate(wnids)}
        # train listesi: sınıf (sorted wnid) → dosya no (sayısal)
        desen = re.compile(r"^tiny-imagenet-200/train/(n\d+)/images/\1_(\d+)\.JPEG$")
        tr_list = []
        for a in jpeg:
            m = desen.match(a)
            if m:
                tr_list.append((cidx[m.group(1)], int(m.group(2)), a))
        tr_list.sort()
        ann = {}
        for satir in z.read(kok + "val/val_annotations.txt").decode("utf-8").splitlines():
            t = satir.split("\t")
            if len(t) >= 2:
                ann[t[0]] = t[1]
        va_list = sorted(((int(re.match(r"val_(\d+)\.JPEG", f).group(1)), f, cidx[w]) for f, w in ann.items()))

        def isle(uye_adlari):
            n = len(uye_adlari)
            im32 = np.empty((n, 32, 32, 3), dtype=np.uint8)
            h_dosya, h_piksel64 = [], []
            dh64 = np.empty(n, dtype=np.uint64)
            mod_say, boyut_hata = {}, 0
            for i, a in enumerate(uye_adlari):
                b = z.read(a)  # CRC denetimli
                h_dosya.append(hashlib.sha256(b).hexdigest())
                img = Image.open(io.BytesIO(b))
                mod_say[img.mode] = mod_say.get(img.mode, 0) + 1
                img = img.convert("RGB")
                if img.size != (64, 64):
                    boyut_hata += 1
                a64 = np.asarray(img, dtype=np.uint8)
                h_piksel64.append(hashlib.sha256(a64.tobytes()).hexdigest())
                dh64[i] = V.dhash64(a64[None])[0]
                im32[i] = np.asarray(img.resize((32, 32), Image.BOX), dtype=np.uint8)
            return im32, h_dosya, h_piksel64, dh64, {"mod_sayimi": mod_say, "64x64_olmayan": boyut_hata}

        tr_im, tr_hd, tr_hp, tr_dh, tr_bilgi = isle([a for _, _, a in tr_list])
        tr_lb = np.array([c for c, _, _ in tr_list], dtype=np.int64)
        te_im, te_hd, te_hp, te_dh, te_bilgi = isle([kok + "val/images/" + f for _, f, _ in va_list])
        te_lb = np.array([c for _, _, c in va_list], dtype=np.int64)
    K = len(classes)
    out = V.HAZIR / VERI
    rapor["yeniden_boyut"] = "PIL Image.open → convert('RGB') → resize((32,32), Image.BOX) (Chrabaszcz ve ark. 2017 ile aynı)"
    rapor["sinif_sirasi"] = "sorted(wnids.txt) (wnids.txt dosya sırası farklı olabilir; bkz. wnids_txt_sirali_mi)"
    rapor["siralar"] = {"train": "sınıf (sorted wnid) → dosya numarası <wnid>_<k>.JPEG (k sayısal artan)",
                        "test": "resmî val/images/val_<k>.JPEG, k sayısal artan; etiket val_annotations.txt"}
    rapor["train_kaynak_bilgi"], rapor["test_kaynak_bilgi"] = tr_bilgi, te_bilgi
    rapor["train_pt"] = V.pt_kaydet(out / "train.pt", tr_im, tr_lb, classes)
    rapor["test_pt"] = V.pt_kaydet(out / "test.pt", te_im, te_lb, classes)
    rapor["K"] = K
    rapor["wnids_ilk5"] = wnids[:5]
    rapor["classes_ilk5"] = classes[:5]
    V.json_yaz(out / "wnids.json", {"wnids": wnids, "classes": classes})
    rapor["train_sinif"] = V.sinif_ozet(tr_lb, K)
    rapor["test_N"] = int(len(te_lb))
    rapor["test_etiket_araligi_gecerli"] = bool(te_lb.min() >= 0 and te_lb.max() < K)
    # 64×64 ham düzeyde sızıntı (dosya baytı ve çözülmüş piksel)
    def kes(a, b):
        sa = set(a)
        return {"test_ornegi_train_ile_ozdes": sum(h in sa for h in b), "train_ic_yineleme": len(a) - len(sa),
                "test_ic_yineleme": len(b) - len(set(b))}
    dmin, _ = V.hamming_en_yakin(te_dh, tr_dh)
    rapor["sizinti_64x64"] = {"jpeg_dosya_sha256": kes(tr_hd, te_hd), "piksel64_sha256": kes(tr_hp, te_hp),
                              "dhash64_test_to_train_esik_sayimi": V.esik_sayimlari(dmin)}
    yol, sp = V.split_yaz(VERI, tr_lb, 50, out / "train.pt",
                          ek={"kullanim": "Tiny-ImageNet-32 seçim kümesi (train'den 50/sınıf); resmî val = test.pt (KİLİTLİ)"})
    rapor["split"] = sp
    rapor["bitis"] = V.simdi()
    V.json_yaz(out / "hazirlama.json", rapor)
    print({k: rapor[k] for k in ("arsiv_md5_eslesti", "arsiv_boyut_eslesti", "zip_jpeg_sayisi", "K", "train_sinif", "test_N",
                                 "train_kaynak_bilgi", "test_kaynak_bilgi", "sizinti_64x64", "wnids_txt_sirali_mi")})
    print(rapor["train_pt"], rapor["test_pt"], sp)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""V5 sızıntı denetimi (sözleşme dosyaları üzerinde; test kümesine YALNIZ hash/sayım düzeyinde dokunulur —
test etiket dağılımı ya da model değerlendirmesi YOK).

  python -I scripts/veri_sizinti.py --veri cifar100|cifar10|tinyimagenet32|imagenet32_100
Çıktı: data/hazir/<veri>/sizinti.json  (+ cifar*: data/hazir/<veri>/cifair_dup_idx.json)

Ölçülenler:
  1) bayt-özdeş (görüntü başına sha256, 32×32×3 uint8): train∩test, val∩train_split, iç yinelemeler
  2) indis: train_idx ∩ val_idx (= ∅ olmalı)
  3) dHash-64 yakın-kopya (gri, PIL BILINEAR 9×8, yatay fark): test→train ve val→train_split en küçük Hamming;
     eşik sayımları {0,2,4,6,8,10}; birincil eşik ≤4 (önceden sabit)
  4) cifar100/cifar10: ciFAIR (Barz & Denzler 2020) yinelenen listesi (cvjena/cifair@70917827 meta/*.csv) →
     test indisleri; dHash ölçümünün ciFAIR'e göre kalibrasyonu (yalnız indis kümeleri karşılaştırılır)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veri_ortak as V  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

CIFAIR_COMMIT = "70917827fcd2bbd52997c0f797fd686d23e66a05"
CIFAIR_DOSYA = {"cifar100": ("duplicates_cifar100.csv", "duplicates_cifar100_test.csv"),
                "cifar10": ("duplicates_cifar10.csv", "duplicates_cifar10_test.csv")}
JUDG = {0: "exact", 1: "near", 2: "very_similar"}


def csv_oku(yol):
    with open(yol, encoding="utf-8") as f:
        return [(int(r["TestID"]), int(r["TrainID"]), float(r["Distance"]), int(r["Judgment"])) for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    a = ap.parse_args()
    d = V.HAZIR / a.veri
    tr = torch.load(d / "train.pt", map_location="cpu", weights_only=False)
    te = torch.load(d / "test.pt", map_location="cpu", weights_only=False)
    sp = json.loads((V.SPLITS / f"{a.veri}_val.json").read_text(encoding="utf-8"))
    tri, vai = np.asarray(sp["train_idx"]), np.asarray(sp["val_idx"])
    tr_im, te_im = tr["images"].numpy(), te["images"].numpy()
    rapor = {"veri": a.veri, "baslangic": V.simdi(), "N_train": len(tr_im), "N_test": len(te_im),
             "N_train_split": len(tri), "N_val": len(vai)}

    # 2) indis ayrıklığı
    rapor["indis_train_split_kesisim_val"] = len(set(tri.tolist()) & set(vai.tolist()))
    rapor["indis_birlesim_tam_kapsar"] = (len(set(tri.tolist()) | set(vai.tolist())) == len(tr_im))

    # 1) bayt-özdeş
    h_tr, h_te = V.goruntu_sha256(tr_im), V.goruntu_sha256(te_im)
    b = V.bayt_ozdes(h_tr, h_te)
    test_ozdes_idx = b.pop("_test_idx")
    rapor["bayt_ozdes_train_test"] = b
    h_trs = [h_tr[i] for i in tri]
    h_va = [h_tr[i] for i in vai]
    bv = V.bayt_ozdes(h_trs, h_va)
    bv.pop("_test_idx")
    rapor["bayt_ozdes_trainsplit_val"] = {"val_ornegi_trainsplit_ile_ozdes": bv["test_ornegi_train_ile_ozdes"]}

    # 3) dHash
    dh_tr, dh_te = V.dhash64(tr_im), V.dhash64(te_im)
    dmin, amin = V.hamming_en_yakin(dh_te, dh_tr)
    dmin_v, _ = V.hamming_en_yakin(dh_tr[vai], dh_tr[tri])
    rapor["dhash"] = {"tanim": "dHash-64: PIL 'L' gri → resize(9,8, BILINEAR) → g[:, :-1] > g[:, 1:] (64 bit); uzaklık = Hamming",
                      "birincil_esik": V.DHASH_BIRINCIL_ESIK,
                      "test_to_train_en_yakin_esik_sayimi": V.esik_sayimlari(dmin),
                      "val_to_trainsplit_en_yakin_esik_sayimi": V.esik_sayimlari(dmin_v),
                      "test_to_train_birincil_oran": float((dmin <= V.DHASH_BIRINCIL_ESIK).mean()),
                      "dHash_sabit_goruntu_sayisi_train (hash=0)": int((dh_tr == 0).sum()),
                      "dHash_sabit_goruntu_sayisi_test (hash=0)": int((dh_te == 0).sum())}
    dhash_idx = np.flatnonzero(dmin <= V.DHASH_BIRINCIL_ESIK).tolist()
    V.json_yaz(d / "dhash_dup_idx.json", {
        "veri": a.veri, "aciklama": f"test görüntüsü indisleri (test.pt sırası): train'de dHash Hamming ≤ {V.DHASH_BIRINCIL_ESIK} komşusu var. "
        "Yalnız betimsel duyarlılık analizi (K5 sonrası) içindir; seçimde kullanılmaz.",
        "esik": V.DHASH_BIRINCIL_ESIK, "n": len(dhash_idx), "test_idx": dhash_idx,
        "bayt_ozdes_test_idx": test_ozdes_idx, "olusturan": "scripts/veri_sizinti.py", "tarih": V.simdi()})
    rapor["dhash_dup_idx_json"] = {"dosya": f"data/hazir/{a.veri}/dhash_dup_idx.json", "sha256": V.sha256_dosya(d / "dhash_dup_idx.json")}

    # 4) ciFAIR
    if a.veri in CIFAIR_DOSYA:
        f_tt, f_te = (V.RAW / "cifair_meta" / f for f in CIFAIR_DOSYA[a.veri])
        satir = csv_oku(f_tt)
        satir_te = csv_oku(f_te)
        test_idx = sorted({t for t, _, _, _ in satir})
        by_j = {JUDG[j]: sorted({t for t, _, _, jj in satir if jj == j}) for j in JUDG}
        te_te = sorted({t for t, _, _, _ in satir_te} | {u for _, u, _, _ in satir_te})
        cif = {"veri": a.veri, "kaynak": f"https://github.com/cvjena/cifair/tree/{CIFAIR_COMMIT}/meta",
               "dosyalar": {f.name: V.sha256_dosya(f) for f in (f_tt, f_te)},
               "atif": "Barz & Denzler 2020, J. Imaging 6(6):41, doi:10.3390/jimaging6060041 (arXiv:1902.00423)",
               "aciklama": "test.pt sırasına göre (resmî CIFAR test sırası, 0-tabanlı) TEST indisleri. 'train_yakin_kopya_test_idx': "
                           "train'de yakın-kopyası olan test görüntüleri (Judgment 0 exact, 1 near-duplicate, 2 very similar; ciFAIR bunların "
                           "yerine yeni görüntü koydu). Yalnız betimsel duyarlılık analizi için (K5 sonrası: bu indisler çıkarıldığında doğruluk); "
                           "seçimde KULLANILMAZ. Görüntülere bakılmadı; yalnız indis listesi.",
               "n_satir_train_test": len(satir), "train_yakin_kopya_test_idx": test_idx, "n": len(test_idx),
               "judgment_bazinda": {k: {"n": len(v), "test_idx": v} for k, v in by_j.items()},
               "test_ici_yinelenen_cift_sayisi": len(satir_te), "test_ici_yinelenen_test_idx": te_te,
               "olusturan": "scripts/veri_sizinti.py", "tarih": V.simdi()}
        V.json_yaz(d / "cifair_dup_idx.json", cif)
        ts = set(test_idx)
        dset = set(dhash_idx)
        kal = {f"<= {t}": {"cifair_test_idx_icinde_dhash_eslesen": int(sum(dmin[i] <= t for i in test_idx)),
                           "dhash_eslesen_toplam": int((dmin <= t).sum()),
                           "dhash_eslesen_cifair_listesinde": int(sum(1 for i in np.flatnonzero(dmin <= t) if i in ts))}
               for t in V.DHASH_ESIKLER}
        rapor["cifair"] = {"dosya": f"data/hazir/{a.veri}/cifair_dup_idx.json", "sha256": V.sha256_dosya(d / "cifair_dup_idx.json"),
                           "n_test_train_yakin_kopya": len(test_idx), "judgment_bazinda_n": {k: len(v) for k, v in by_j.items()},
                           "test_ici_cift": len(satir_te), "test_ici_ilgili_test_idx": len(te_te),
                           "bayt_ozdes_test_idx_cifair_listesinde": int(sum(1 for i in test_ozdes_idx if i in ts)),
                           "dhash_kalibrasyon": kal,
                           "dhash_birincil_ile_kesisim": len(ts & dset)}
    rapor["bitis"] = V.simdi()
    V.json_yaz(d / "sizinti.json", rapor)
    print(json.dumps({k: v for k, v in rapor.items() if k not in ("cifair",)}, ensure_ascii=False, indent=1))
    if "cifair" in rapor:
        print(json.dumps(rapor["cifair"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""ek_veri_hazirla_imagenet32_ek.py — EK ön-kayıt (hipotezler/EK-ONKAYIT-IN32-200.md) için ImageNet32 alt kümeleri
`imagenet32_50` ve `imagenet32_200` (MÜHÜR DIŞI; mevcut scripts/veri_hazirla_imagenet32.py DEĞİŞTİRİLMEDİ, fonksiyonları import edilir).

SABİT KURAL (şef 2026-10-27; seçim serbestliği yok):
  havuz = sorted(map_clsloc.txt'deki 1000 wnid) − CMC ImageNet-100 listesi  (900 sınıf)
  perm  = numpy.random.default_rng(20261027).permutation(900)
  imagenet32_200 sınıfları = havuz[perm[:200]],  imagenet32_50 sınıfları = havuz[perm[200:250]]  (ayrık)
  imagenet32_100_n500 sınıfları = CMC ImageNet-100 listesi (ana IN32-100 ile AYNI sınıflar; şef kararı (C))
  etiket sırası = sorted(wnid) (IN32-100 ile aynı)
Sabit n_c = 500 (ŞEF KARARI (C), EK-ONKAYIT §0/§1.2): ÜÇ veri için sınıf başına `--sinif-basi-cekilen` (varsayılan 550) örnek
  resmî train'den seed'li çekilir, sonra 50'si val'e ayrılır:
  rng_alt = Generator(PCG64(SeedSequence(20261027, spawn_key=(K,)))) (K = 50 / 100 / 200 → ayrık akışlar); her sınıf c (etiket
  sırası): idx_c (resmî sıra, artan) → rng_alt.permutation(idx_c)[:n] ; birleşim artan (resmî sıra korunur).
Val: veri_ortak.split_yaz (seed 20261012, sınıf başına 50; IN32-100 ile aynı kural). Test: resmî ImageNet32 val (50/sınıf).

  "$PY" -I scripts/ek_veri_hazirla_imagenet32_ek.py                       # ikisi birden (train zip tek geçiş)
  "$PY" -I scripts/ek_veri_hazirla_imagenet32_ek.py --veri imagenet32_50
  "$PY" -I scripts/ek_veri_hazirla_imagenet32_ek.py --yalniz-siniflar     # yalnız sınıf listeleri (dosya yazmaz; özet basar)
Çıktı: data/hazir/<veri>/{train.pt,test.pt,kaynak_idx.pt,wnids.json,siniflar.txt,hazirlama.json}, data/splits/<veri>_val.json
Sızıntı denetimi ayrıca: "$PY" -I scripts/veri_sizinti.py --veri <veri>  (IN32-100 ile aynı yöntem)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veri_ortak as V  # noqa: E402  (CUDA gizli, BelowNormal, 2 iş parçacığı)
import veri_hazirla_imagenet32 as VH  # noqa: E402  (zip_dogrula, npz_uyeleri, META, CMC_SHA, MAP_SHA)
import numpy as np  # noqa: E402
import torch  # noqa: E402

SECIM_SEED = 20261027
HAVUZ_N = 900
DILIM = {"imagenet32_200": (0, 200), "imagenet32_50": (200, 250), "imagenet32_100_n500": None}   # None = CMC-100 listesi
CEKILEN_VARSAYILAN = 550
N_VAL_SINIF = 50


def sinif_listeleri():
    cmc_yol, map_yol = VH.META / "imagenet100.txt", VH.META / "map_clsloc.txt"
    s_cmc, s_map = V.sha256_dosya(cmc_yol), V.sha256_dosya(map_yol)
    if s_cmc != VH.CMC_SHA or s_map != VH.MAP_SHA:
        raise SystemExit(f"meta sha256 değişmiş: cmc {s_cmc} map {s_map}")
    cmc = sorted(set(cmc_yol.read_text(encoding="utf-8").split()))
    harita = {}
    for satir in map_yol.read_text(encoding="utf-8").splitlines():
        t = satir.split()
        if len(t) >= 3:
            harita[t[0]] = (int(t[1]), t[2])
    assert len(harita) == 1000 and len(cmc) == 100 and set(cmc) <= set(harita)
    havuz = sorted(w for w in harita if w not in set(cmc))
    assert len(havuz) == HAVUZ_N, len(havuz)
    perm = np.random.default_rng(SECIM_SEED).permutation(HAVUZ_N)
    out = {}
    for veri, dl in DILIM.items():
        wn = sorted(cmc) if dl is None else sorted(havuz[int(i)] for i in perm[dl[0]:dl[1]])
        out[veri] = {"wnids": wn, "classes": [harita[w][1] for w in wn], "orj_etiket_1taban": [harita[w][0] for w in wn]}
    assert not set(out["imagenet32_200"]["wnids"]) & set(out["imagenet32_50"]["wnids"])
    assert not (set(out["imagenet32_200"]["wnids"]) | set(out["imagenet32_50"]["wnids"])) & set(cmc)
    meta = {"imagenet100_txt_sha256": s_cmc, "map_clsloc_txt_sha256": s_map, "havuz_n": len(havuz),
            "kural": f"havuz = sorted(1000 wnid) − CMC-100 ({len(havuz)}); perm = numpy.random.default_rng({SECIM_SEED}).permutation"
                     f"({HAVUZ_N}); imagenet32_200 = havuz[perm[:200]], imagenet32_50 = havuz[perm[200:250]]; imagenet32_100_n500 = CMC-100 listesi; "
                     "etiket = sorted(wnid)",
            "perm_ilk10": [int(x) for x in perm[:10]]}
    return out, meta, cmc


def tiny_kesisim(wnids):
    y = V.HAZIR / "tinyimagenet32" / "wnids.json"
    try:
        j = json.loads(y.read_text(encoding="utf-8"))
        tw = set(j["wnids"] if isinstance(j, dict) else j)
    except (OSError, json.JSONDecodeError, KeyError):
        return None
    return sorted(set(wnids) & tw)


def alt_ornek(labels, K, n, spawn):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(SECIM_SEED, spawn_key=(spawn,))))
    sec = []
    for c in range(K):
        idx = np.flatnonzero(labels == c)
        if len(idx) < n:
            raise SystemExit(f"sınıf {c}: {len(idx)} < {n}")
        sec.append(rng.permutation(idx)[:n])
    return np.sort(np.concatenate(sec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", nargs="+", default=list(DILIM), choices=list(DILIM))
    ap.add_argument("--sinif-basi-cekilen", type=int, default=CEKILEN_VARSAYILAN,
                    help="her veri için sınıf başına resmî train'den çekilen (val 50 dahil); 0 = tam (IN32-200'de 6 GB'ta bellek-uygun değil)")
    ap.add_argument("--yalniz-siniflar", action="store_true")
    a = ap.parse_args()
    listeler, smeta, cmc = sinif_listeleri()
    if a.yalniz_siniflar:
        for v in a.veri:
            print(v, len(listeler[v]["wnids"]), "tiny∩:", len(tiny_kesisim(listeler[v]["wnids"]) or []),
                  "cmc∩:", len(set(cmc) & set(listeler[v]["wnids"])), listeler[v]["wnids"][:5])
        return
    cekilen = {v: (a.sinif_basi_cekilen or None) for v in DILIM}
    rapor = {}
    haritalar = {}
    for v in a.veri:
        o2y = np.full(1001, -1, dtype=np.int64)
        for i, e in enumerate(listeler[v]["orj_etiket_1taban"]):
            o2y[e] = i
        haritalar[v] = o2y
        rapor[v] = {"veri": v, "baslangic": V.simdi(), "kaynak": "ImageNet32x32 (Chrabaszcz ve ark. 2017, arXiv:1707.08819), resmî "
                    "image-net.org/data/downsample npz (box filtresi; etiket 1-tabanlı map_clsloc.txt sırası)",
                    "sinif_secimi": smeta, "K": len(listeler[v]["wnids"]),
                    "cmc_kesisim": len(set(cmc) & set(listeler[v]["wnids"])),
                    "tiny_kesisim_n": len(tiny_kesisim(listeler[v]["wnids"]) or []),
                    "tiny_kesisim_wnid": tiny_kesisim(listeler[v]["wnids"]),
                    "sinif_basi_cekilen": cekilen[v], "olusturan": "scripts/ek_veri_hazirla_imagenet32_ek.py"}
        assert rapor[v]["cmc_kesisim"] == (100 if DILIM[v] is None else 0)

    def sec_hepsi(zyol, ad):
        acc = {v: {"im": [], "lb": [], "kay": []} for v in a.veri}
        uyeler = []
        for bno, (uad, sha, d, anah) in enumerate(VH.npz_uyeleri(zyol)):
            lab = np.asarray(d["labels"]).astype(np.int64).reshape(-1)
            data = np.asarray(d["data"])
            assert data.dtype == np.uint8 and data.shape == (len(lab), 3072)
            assert lab.min() >= 1 and lab.max() <= 1000
            uyeler.append({"uye": uad, "sha256": sha, "N": int(len(lab))})
            for v in a.veri:
                yeni = haritalar[v][lab]
                m = np.flatnonzero(yeni >= 0)
                acc[v]["im"].append(data[m].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
                acc[v]["lb"].append(yeni[m])
                acc[v]["kay"].append(np.stack([np.full(len(m), bno), m], 1))
            del data, lab, d
        out = {}
        for v in a.veri:
            rapor[v][ad] = {"uyeler": uyeler, "N_toplam_kaynak": int(sum(u["N"] for u in uyeler))}
            out[v] = (np.ascontiguousarray(np.concatenate(acc[v]["im"])), np.concatenate(acc[v]["lb"]),
                      np.concatenate(acc[v]["kay"]))
        return out

    r0 = {}
    te = sec_hepsi(VH.zip_dogrula("Imagenet32_val_npz.zip", r0), "val_kaynak")
    tr = sec_hepsi(VH.zip_dogrula("Imagenet32_train_npz.zip", r0), "train_kaynak")
    for v in a.veri:
        K = rapor[v]["K"]
        rapor[v]["arsivler"] = r0["arsivler"]
        te_im, te_lb, te_kay = te[v]
        te_c = np.bincount(te_lb, minlength=K)
        rapor[v]["test_N"] = int(len(te_lb))
        rapor[v]["test_sinif_basi_hep_50"] = bool((te_c == 50).all())
        tr_im, tr_lb, tr_kay = tr[v]
        rapor[v]["tam_train_sinif"] = V.sinif_ozet(tr_lb, K)
        rapor[v]["tam_train_N"] = int(len(tr_lb))
        if cekilen[v]:
            keep = alt_ornek(tr_lb, K, cekilen[v], K)
            tr_im, tr_lb, tr_kay = np.ascontiguousarray(tr_im[keep]), tr_lb[keep], tr_kay[keep]
            rapor[v]["alt_ornekleme"] = {"sinif_basi": cekilen[v], "yontem": "rng_alt = Generator(PCG64(SeedSequence(20261027, "
                                         f"spawn_key=({K},)))); sınıf c=0..K-1: rng_alt.permutation(idx_c)[:{cekilen[v]}]; birleşim artan"}
        out = V.HAZIR / v
        rapor[v]["train_pt"] = V.pt_kaydet(out / "train.pt", tr_im, tr_lb, listeler[v]["classes"])
        rapor[v]["test_pt"] = V.pt_kaydet(out / "test.pt", te_im, te_lb, listeler[v]["classes"])
        torch.save({"train_kaynak_batch_satir": torch.from_numpy(tr_kay), "test_kaynak_satir": torch.from_numpy(te_kay[:, 1]),
                    "wnids": listeler[v]["wnids"], "not": "train: (npz batch sırası 0..9, batch içi satır); test: val_data.npz satırı"},
                   out / "kaynak_idx.pt")
        rapor[v]["kaynak_idx_pt_sha256"] = V.sha256_dosya(out / "kaynak_idx.pt")
        V.json_yaz(out / "wnids.json", {"wnids": listeler[v]["wnids"], "classes": listeler[v]["classes"]})
        (out / "siniflar.txt").write_text("\n".join(listeler[v]["wnids"]) + "\n", encoding="utf-8")
        rapor[v]["siniflar_txt_sha256"] = V.sha256_dosya(out / "siniflar.txt")
        rapor[v]["train_sinif"] = V.sinif_ozet(tr_lb, K)
        _, sp = V.split_yaz(v, tr_lb, N_VAL_SINIF, out / "train.pt",
                            ek={"kullanim": f"{v} seçim/kalibrasyon kümesi (train'den 50/sınıf; hedef-val GİZLİ); resmî val = test.pt"})
        rapor[v]["split"] = sp
        rapor[v]["bitis"] = V.simdi()
        V.json_yaz(out / "hazirlama.json", rapor[v])
        print(v, {k: rapor[v][k] for k in ("K", "tam_train_N", "train_sinif", "test_N", "test_sinif_basi_hep_50", "tiny_kesisim_n")})
        print("  ", rapor[v]["train_pt"], rapor[v]["test_pt"], sp["n_train_split"], sp["n_val"])


if __name__ == "__main__":
    main()

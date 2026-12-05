# -*- coding: utf-8 -*-
"""ek_veri_manifest_in32.py — data/EK-data_manifest-in32.md'yi hazirlama.json + sizinti.json + dosya sha'larından ÜRETİR (elle sayı yok).
  "$PY" -I scripts/ek_veri_manifest_in32.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veri_ortak as V  # noqa: E402

VERILER = ("imagenet32_50", "imagenet32_100_n500", "imagenet32_200")
# Bellek izdüşümü (K3 KAL2 hucre_uygunluk.json ölçümleri; EK-ONKAYIT §1.2): w1×b1024 ayrılan tepe / kart
OLCUM_W1B1024 = {"cifar100 (45 000)": 0.449, "tinyimagenet32 (90 000)": 0.740, "imagenet32_100 (121 689)": 0.904}
KART_MB = 6141.0


def izdusum(n):
    """w1×b1024 ayrılan tepe (·kart) — CIFAR-100 noktası + 40 KB/eğitim görüntüsü (Tiny→IN32-100 eğiminin üst ucu)."""
    return (0.449 * KART_MB + (n - 45000) * 0.040) / KART_MB


def main():
    L = ["# EK Veri Manifesti — ImageNet32 K ∈ {50, 100, 200} @ n_c 500 (EK ön-kayıt, hipotezler/EK-ONKAYIT-IN32-200.md; ŞEF KARARI (C))", "",
         f"Üretildi: {V.simdi()} · `scripts/ek_veri_manifest_in32.py` (sayılar hazirlama.json / sizinti.json / dosya sha'larından) · "
         "CPU-only, BelowNormal. Hazırlama: `\"$PY\" -I scripts/ek_veri_hazirla_imagenet32_ek.py` (log `data/loglar/ek_veri_hazirla_in32_ek.log`); "
         "sızıntı: `\"$PY\" -I scripts/veri_sizinti.py --veri <veri>` (IN32-100 ile AYNI yöntem).", "",
         "> **KİLİTLİ TEST:** test.pt dosyalarına yalnız bütünlük/sızıntı düzeyinde (şekil, N, sha256, dHash) dokunuldu; test etiket dağılımı "
         "yalnız 'sınıf başına 50' bütünlük denetimi olarak, model değerlendirmesi YOK. Val doğrulukları hiçbir yerde yok.", ""]
    L += ["## Özet", "", "| veri | K | tam train N | train.pt N | train_split | val | test | n_c train_split | CMC∩ | Tiny∩ |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    H, S = {}, {}
    for v in VERILER:
        H[v] = json.loads((V.HAZIR / v / "hazirlama.json").read_text(encoding="utf-8"))
        S[v] = json.loads((V.HAZIR / v / "sizinti.json").read_text(encoding="utf-8"))
    W = {v: set(json.loads((V.HAZIR / v / "wnids.json").read_text(encoding="utf-8"))["wnids"]) for v in VERILER}
    for v in VERILER:
        h, s = H[v], S[v]
        L.append(f"| {v} | {h['K']} | {h['tam_train_N']} | {h['train_pt']['N']} | {h['split']['n_train_split']} | {h['split']['n_val']} | "
                 f"{h['test_N']} | {h['split']['n_train_split'] / h['K']:.1f} | {h['cmc_kesisim']} | {h['tiny_kesisim_n']} |")
    L += ["", f"Ayrıklık: 50∩200 = {len(W['imagenet32_50'] & W['imagenet32_200'])}, 50∩100 = {len(W['imagenet32_50'] & W['imagenet32_100_n500'])}, "
          f"200∩100 = {len(W['imagenet32_200'] & W['imagenet32_100_n500'])}. imagenet32_100_n500 = CMC-100 (ana IN32-100 ile aynı sınıflar); "
          f"test.pt ana IN32-100 test.pt ile bayt-özdeş mi: "
          f"{V.sha256_dosya(V.HAZIR / 'imagenet32_100_n500' / 'test.pt') == V.sha256_dosya(V.HAZIR / 'imagenet32_100' / 'test.pt')}."]
    L += ["", "## Dosyalar", "", "| dosya | boyut | sha256 |", "|---|---|---|"]
    for v in VERILER:
        for f in (f"data/hazir/{v}/train.pt", f"data/hazir/{v}/test.pt", f"data/splits/{v}_val.json", f"data/hazir/{v}/siniflar.txt",
                  f"data/hazir/{v}/kaynak_idx.pt", f"data/hazir/{v}/wnids.json", f"data/hazir/{v}/dhash_dup_idx.json"):
            p = V.WS / f
            L.append(f"| `{f}` | {p.stat().st_size} B | `{V.sha256_dosya(p)}` |")
    for v in VERILER:
        h, s = H[v], S[v]
        d = s["dhash"]
        L += ["", f"## {v}", "",
              f"- **Sınıf seçimi:** {h['sinif_secimi']['kural']} (perm ilk 10: {h['sinif_secimi']['perm_ilk10']}; havuz {h['sinif_secimi']['havuz_n']}). "
              f"Meta sha256: imagenet100.txt `{h['sinif_secimi']['imagenet100_txt_sha256']}`, map_clsloc.txt `{h['sinif_secimi']['map_clsloc_txt_sha256']}`.",
              f"- **Arşivler:** " + "; ".join(f"{k} sha256 `{x['sha256']}` (TFDS ref eşleşti: {x['eslesti']})" for k, x in h["arsivler"].items()),
              f"- **Tam train (çekme öncesi):** N = {h['tam_train_N']}, sınıf başına min/medyan/max {h['tam_train_sinif']['n_c_min']}/"
              f"{h['tam_train_sinif']['n_c_medyan']:g}/{h['tam_train_sinif']['n_c_max']}.",
              (f"- **Alt örnekleme (bellek tavanı, EK §1.2):** {h['alt_ornekleme']['yontem']} → train.pt N = {h['train_pt']['N']}."
               if h.get("alt_ornekleme") else "- **Alt örnekleme:** YOK (tam veri)."),
              f"- **train.pt sınıf başına:** min/medyan/max {h['train_sinif']['n_c_min']}/{h['train_sinif']['n_c_medyan']:g}/{h['train_sinif']['n_c_max']} "
              f"(dengesizlik {h['train_sinif']['dengesizlik_orani_max_min']:.3f}); split: val {h['split']['n_val']} (sınıf başına "
              f"{h['split']['val_sinif_basi_min_max']}), train_split {h['split']['n_train_split']} (sınıf başına {h['split']['train_split_sinif_basi_min_max']}); "
              f"seed 20261012 (`veri_ortak.split_yaz`).",
              f"- **Test:** resmî ImageNet32 val, N = {h['test_N']}, sınıf başına hep 50: {h['test_sinif_basi_hep_50']}.",
              f"- **Sızıntı:** indis train_split∩val = {s['indis_train_split_kesisim_val']} (birleşim tam kapsar: {s['indis_birlesim_tam_kapsar']}); "
              f"bayt-özdeş train∩test: {s['bayt_ozdes_train_test']['test_ornegi_train_ile_ozdes']} test örneği (train içi yineleme "
              f"{s['bayt_ozdes_train_test']['train_ic_yineleme (N - benzersiz)']}, test içi {s['bayt_ozdes_train_test']['test_ic_yineleme (N - benzersiz)']}); "
              f"val↔train_split bayt-özdeş {s['bayt_ozdes_trainsplit_val']['val_ornegi_trainsplit_ile_ozdes']}.",
              f"  dHash-64 test→train: " + " · ".join(f"{k}: {x}" for k, x in d["test_to_train_en_yakin_esik_sayimi"].items())
              + f" (birincil ≤4 oranı {d['test_to_train_birincil_oran']:.4f}); val→train_split: "
              + " · ".join(f"{k}: {x}" for k, x in d["val_to_trainsplit_en_yakin_esik_sayimi"].items()) + ". İndisler `dhash_dup_idx.json` (yalnız K5-sonrası betimsel).",
              f"- **Tiny-ImageNet-200 ile ortak sınıf:** {h['tiny_kesisim_n']} ({', '.join(h['tiny_kesisim_wnid'] or [])})."]
    L += ["", "## Bellek izdüşümü (EK §1.2; ölçüme dayalı, doğruluk-kör)", "",
          "w1×b1024 ayrılan tepe / kart ölçümleri (K3 KAL2): " + ", ".join(f"{k} {x}" for k, x in OLCUM_W1B1024.items())
          + " → eğitim görüntüsü başına ≈ 36–40 KB (fp16 veri + normalize/çevrilmiş/dolgulu kopyalar). İzdüşüm (40 KB/görüntü, CIFAR-100 noktasından):", "",
          "| durum | eğitim N | izdüşüm ·kart | §3.1-Φ (c) ≥ 0.92 |", "|---|---|---|---|"]
    tam200 = H["imagenet32_200"]["tam_train_N"] - 10000
    for ad, n in (("imagenet32_50 n_c 500", H["imagenet32_50"]["split"]["n_train_split"]),
                  ("imagenet32_100_n500 n_c 500", H["imagenet32_100_n500"]["split"]["n_train_split"]),
                  ("imagenet32_200 TAM (uygulanamaz)", tam200),
                  ("imagenet32_200 n_c 550", 110000), ("imagenet32_200 n_c 500 (seçilen)", H["imagenet32_200"]["split"]["n_train_split"]),
                  ("imagenet32_200 n_c 450 (geri düşüş = Tiny şekli)", 90000)):
        x = izdusum(n)
        L.append(f"| {ad} | {n} | {x:.3f} | {'UYGUN DEĞİL' if x >= 0.92 else ('payın üstünde (>0.85)' if x > 0.85 else 'uygun (≤0.85 pay)')} |")
    L += ["", "Gerçek uygunluk kararı EK kalibrasyon koşumlarıyla (ölçülmemiş = uygun değil): `scripts/ek_kalibrasyon.py uydur`.",
          "", "## Lisans", "", "ImageNet Terms of Access (kullanıcı 2026-10-12'de kabul etti; IN32-100 ile aynı): yeniden dağıtım yok, makalede görüntü yok; "
          "yalnız sınıf listeleri + betikler paylaşılır."]
    (V.DATA / "EK-data_manifest-in32.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(V.DATA / "EK-data_manifest-in32.md")


if __name__ == "__main__":
    main()

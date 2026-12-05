# -*- coding: utf-8 -*-
"""
k3_kal_teshis_uret.py — K3 kalibrasyon TEŞHİS kuyruğunu (kuyruk/k3-kal-teshis.jsonl) + mekanik beklenti dosyasını ÜRETİR.
HİÇBİR ŞEY BAŞLATMAZ (torch import edilmez; GPU'ya dokunulmaz). Gerekçe/tahminler: rakip/K3-KAL-TESHIS.md §B.
k3_kuyruk_uret.py DEĞİŞTİRİLMEZ; yalnız yardımcıları (rk_komut, satir, kal_hyp, mekanik_kural, ...) içe aktarılır.

Satırlar (hepsi seed 0 = KAL koşumlarıyla aynı; varyant adları 'TES_' → `uydur --desen '^KAL_'` bunları ASLA almaz):
  aşama 1  T01 CIFAR w1 b1024 t2 e3 --isinma-birak                      (normal hücre: süre KAL ile ±%1 aynı olmalı)
  aşama 2  T02 CIFAR w2 b1024 t2 e3 KONTROL (köprü olduğu gibi) +iz       (tek/çift epoch 330/1150 ms deseni yeniden)
           T03 CIFAR w2 b1024 t2 e3 --isinma-birak +iz                  (M1a: desen kaybolur mu)
           T04 CIFAR w2 b1024 t2 e3 cudnn.benchmark=0 (köprü olduğu gibi) +iz (M2: desen sürer mi)
  aşama 3  T05 Tiny w1.5 t0 E=2 --isinma-birak +iz · T06 Tiny w2 t0 --isinma-birak +iz · T07 Tiny w1 t0 --isinma-birak (normal)
           T08 ab95 6 epoch --isinma-birak +iz (B0_ab95 tek-epoch yavaşlaması)
           T09 CIFAR w1.5 b2048 --isinma-birak +iz · T10 CIFAR w2 b2048 --isinma-birak +iz (gerçek kapasite sınırı?; en son, 5 dk)
+iz = --teshis-bellek-iz (bellek_iz.jsonl + donanim_iz.jsonl: WDDM Dedicated/Shared Usage, nvidia-smi). Normal-hücre
değişmezlik satırlarında (T01, T07) iz YOK (örnekleyici süreyi etkilemesin; KAL ile birebir kıyas).

Kullanım:  "$PY" scripts/k3_kal_teshis_uret.py [--kuru]      (var olan farklı içerik + başlatılmış kuyruk → rc=2)
Başlatma (YALNIZ ŞEF, B1 bittikten sonra, GPU boşken):
  "$PY" "$SK/kuyruk.py" --kok "$WS" kos k3-kal-teshis --kademeli     (bg Bash + Monitor; K1)
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import k3_kuyruk_uret as K  # noqa: E402  (değiştirilmez; yalnız yardımcılar)

AD = "k3-kal-teshis"
BIRAK = ["--isinma-birak"]
IZ = ["--teshis-bellek-iz"]

# (kimlik, aşama, veri, betik, w|None, batch, tta, epoch, ek_bayraklar, beklenen_sn, en_kotu_sn, amaç)
SATIRLAR = [
    ("T01", 1, "cifar100", "airbench94", 1.0, 1024, 2, 3.0, BIRAK, 50, 70,
     "normal hücre değişmezliği: egitim_sure_sn KAL (16.56 s) ile ±%1"),
    ("T02", 2, "cifar100", "airbench94", 2.0, 1024, 2, 3.0, IZ, 130, 135,
     "KONTROL: köprü olduğu gibi; epoch ms deseni [330,1150,330] + WDDM Shared Usage izi"),
    ("T03", 2, "cifar100", "airbench94", 2.0, 1024, 2, 3.0, BIRAK + IZ, 110, 135,
     "M1a: ısınma yerelleri bırakılınca tek-epoch cezası kaybolur mu"),
    ("T04", 2, "cifar100", "airbench94", 2.0, 1024, 2, 3.0, ["--teshis-cudnn-benchmark", "0"] + IZ, 140, 170,
     "M2: cudnn.benchmark kapalı (köprü olduğu gibi) — desen sürerse cudnn sebep değil"),
    ("T05", 3, "tinyimagenet32", "airbench94", 1.5, 1024, 0, 2.0, BIRAK + IZ, 105, 300,
     "Tiny w1.5 (5× yavaş, kararsız) bırakınca ~238 ms/adım'a iner mi (E=2: bütçe; epoch başı ms yeterli)"),
    ("T06", 3, "tinyimagenet32", "airbench94", 2.0, 1024, 0, 3.0, BIRAK + IZ, 165, 215,
     "Tiny w2 (538 ms/adım) bırakınca ~330 ms/adım'a iner mi"),
    ("T07", 3, "tinyimagenet32", "airbench94", 1.0, 1024, 0, 3.0, BIRAK, 70, 75,
     "normal hücre değişmezliği (Tiny): egitim_sure_sn KAL (33.1 s) ile ±%1"),
    ("T08", 3, "cifar100", "airbench95", None, 1024, 2, 6.0, BIRAK + IZ, 125, 150,
     "B0_ab95 tek-epoch cezası (11.5 vs 20 s/epoch) bırakınca kaybolur mu"),
    ("T09", 3, "cifar100", "airbench94", 1.5, 2048, 2, 3.0, BIRAK + IZ, 90, 160,
     "b2048 w1.5 (3.7×) bırakınca normale döner mi"),
    ("T10", 3, "cifar100", "airbench94", 2.0, 2048, 2, 3.0, BIRAK + IZ, 130, 300,
     "b2048 w2 (3.9×; tahsis ~5.1 GiB + bağlam) gerçek kapasite sınırı mı — EN SON, 5 dk sınır"),
]


def ad(kimlik, veri, betik, w, batch, tta, epoch, ek):
    v = "t" if veri == "tinyimagenet32" else "c"
    govde = f"ab95_e{K._g(epoch)}" if betik == "airbench95" else f"{v}_w{K._g(w)}_b{batch}_t{tta}_e{K._g(epoch)}"
    son = "birak" if "--isinma-birak" in ek else ("cudnn0" if "--teshis-cudnn-benchmark" in ek else "kontrol")
    return f"TES_{kimlik}_{govde}_{son}"


def satirlar(py=K.PY_VARSAYILAN):
    out = []
    for kimlik, asama, veri, betik, w, batch, tta, epoch, ek, bek, kotu, amac in SATIRLAR:
        n = K.N_EGITIM[(veri, "val")]
        if betik == "airbench95":
            hyp = {"opt": {"train_epochs": float(epoch)}}
            k = K.rk_komut(py, betik, veri, "val", 0, False, hyp=hyp, norm="kaynak")
        else:
            hyp = K.kal_hyp(w, batch, tta, epoch)
            k = K.rk_komut(py, betik, veri, "val", 0, False, varyant=K.KAL_VARYANT, hyp=hyp, norm="kaynak")
        k = k[:-2] + list(ek) + k[-2:]                         # bayraklar --cikti {RUN_DIR}'den önce
        alt = 0.02 if veri == "tinyimagenet32" else 0.05
        kur = K.mekanik_kural(math.ceil((n // batch) * epoch), {"val_acc": alt})
        zaman = float(max(6, math.ceil(1.5 * kotu / 60.0))) if kimlik != "T10" else 5.0  # T10: düzelmezse ~380 s → 300 s'de
        # kesilir; progress/bellek_iz/donanim_iz yine yazılmış olur (iki epoch), metrics yazılmaz (aşama 3 son aşama)
        j = K.satir(ad(kimlik, veri, betik, w, batch, tta, epoch, ek), 0,
                    f"K3-KAL-TESHIS {kimlik}: {amac}", asama, zaman, kur, k,
                    teshis={"kimlik": kimlik, "beklenen_duvar_sn": bek, "en_kotu_duvar_sn": kotu})
        out.append(j)
    return out


_SONLU = {"tur": "sonlu", "kaynak": "mekanik: metrik sonlu olmalı (NaN/Inf = ıraksama/hata)"}


def _alt(alt, neden):
    return {"tur": "aralik", "alt": alt, "ust": 1.0, "kaynak": neden}


def beklenti():
    """Yalnız MEKANİK kapı (teşhis koşumu: süre ölçümü; bilimsel bant yok). Teşhis tahminleri K3-KAL-TESHIS.md §B'de."""
    c100 = "mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISA teşhis koşumu (3–6 epoch) — yalnız süre/bellek ölçümü"
    karma = "mekanik alt sınır: Tiny şans 1/200 = 0.005 + pay (aşamada CIFAR-100 satırları da var; ortak en gevşek sınır)"
    return {
        "_aciklama": "ÖN-KAYIT (2026-10-19, rakip/K3-KAL-TESHIS.md): K3 kalibrasyon teşhis kuyruğu. YALNIZ MEKANİK kurallar; "
                     "teşhis tahminleri ve karar eşikleri K3-KAL-TESHIS.md §B'de koşumdan ÖNCE yazıldı. TES_* koşumları "
                     "kalibrasyon tablosuna GİRMEZ (uydur --desen '^KAL_').",
        "metrik": "val_acc", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN: T01 (--isinma-birak yolu GPU'da; normal hücre)",
                  "kurallar": [_SONLU, _alt(0.05, c100), {"tur": "min_kosum", "n": 1, "kaynak": "mekanik"}]},
            "2": {"aciklama": "CIFAR w2 b1024 üçlüsü: kontrol / bırak / cudnn0",
                  "kurallar": [_SONLU, _alt(0.05, c100), {"tur": "min_kosum", "n": 3, "kaynak": "mekanik"}]},
            "3": {"aciklama": "Tiny w1.5/w2/w1, ab95 6 ep, b2048 w1.5/w2 (hepsi --isinma-birak)",
                  "kurallar": [_SONLU, _alt(0.02, karma), {"tur": "min_kosum", "n": 6, "kaynak": "mekanik"}]},
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cikti-dir", default=str(WS / "kuyruk"))
    p.add_argument("--kuru", action="store_true")
    a = p.parse_args(argv)
    od = Path(a.cikti_dir)
    S = satirlar()
    metin = K.jsonl_metni(S)
    bmetin = json.dumps(beklenti(), ensure_ascii=False, indent=2) + "\n"
    bek = sum(j["teshis"]["beklenen_duvar_sn"] for j in S)
    kotu = sum(min(j["teshis"]["en_kotu_duvar_sn"], 60 * j["zaman_siniri_dk"]) for j in S)
    print(f"{AD}: {len(S)} satır; tahmini duvar {bek / 60:.1f} dk (beklenen) · {kotu / 60:.1f} dk (en kötü) "
          f"= {bek / 3600:.2f}–{kotu / 3600:.2f} GPU-sa")
    for j in S:
        print(f"  a{j['asama']} {j['varyant']:42} sınır {j['zaman_siniri_dk']:.0f} dk")
    if a.kuru:
        return 0
    q, b = od / f"{AD}.jsonl", od / f"{AD}.beklenti.json"
    baslatildi = (WS / "runs" / "kuyruklar" / f"{AD}.baslat.json").exists()
    for yol, icerik in ((q, metin), (b, bmetin)):
        if yol.exists():
            eski = yol.read_text(encoding="utf-8")
            if eski == icerik:
                print(f"  {yol.name}: değişmedi")
                continue
            if baslatildi or yol == b:
                print(f"  RED: {yol} var ve farklı (başlatılmış kuyruk / ön-kayıtlı beklenti değişmez)", file=sys.stderr)
                return 2
        K.atomik_yaz(yol, icerik)
        print(f"  yazıldı: {yol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

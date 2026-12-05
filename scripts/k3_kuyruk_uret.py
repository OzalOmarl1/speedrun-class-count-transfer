# -*- coding: utf-8 -*-
"""
k3_kuyruk_uret.py — K3 GPU kapısı KUYRUKLARINI (kuyruk.py JSONL satır biçimi) ve ÖN-KAYITLI beklenti dosyalarını ÜRETİR.
HİÇBİR ŞEY BAŞLATMAZ (kuyruk.py kos çağrılmaz; torch import edilmez; GPU'ya dokunulmaz). Kaynak: rakip/K3-PLAN.md §1–§5,
rakip/B2-KURULUM.md §5 (kalibrasyon tasarımı), orkestrasyon_durumu.md 2026-10-14 17:10.

Kuyruklar (WS/kuyruk/<ad>.jsonl):
  k3-derle       derleme denemesi (derle kararından BAĞIMSIZ; kademesiz koşulur): muon derlemesiz/derlemeli + faster 3 ep
  k3-rep94       legacy/airbench94 CIFAR-10 resmî test; aşama 2 seed 900–901, aşama 3 seed 0–24            (K3-PLAN §1)
  k3-rep94muon   airbench94_muon CIFAR-10 resmî test; aşama 2 seed 900–901, aşama 3 seed 0–9 (≥10)         (K3-PLAN §1 ikincil)
  k3-b0          B0 naif port, CIFAR-100 val; aşama 1 ab94 tek seed, aşama 2 beş kol × 900/901, aşama 3 beş kol × 0–4,
                 kol sırası seed içinde serpiştirilmiş + seed başına döndürülmüş (termal kayma)              (K3-PLAN §2)
  k3-kal         KAL_* bütçe-doldurucu kalibrasyonu, CIFAR-100 val (B2-KURULUM §5-1…4): w × {epoch 3/9.9, batch 512/2048,
                 tta 0/1} ×2 tekrar, cutout 0↔12 (w=1), bellek denemesi batch 2048 × w 2 (OOM BEKLENEN sonuç; son aşama)
  k3-kal-hedef   KAL_tiny_* Tiny-ImageNet-32 n_deger=10 000 için tta × w sabit kayıtları ×2 (B2-KURULUM §5-5)
  ── K3 kapanış (şef kararı 2026-10-19, rakip/K3-KAL-TESHIS.md §D; sonuclar/k3-kal-teshis.md) ──
  k3-kal2        KAL2_* = k3-kal tasarımı + `--isinma-birak` (köprü ısınma-tutma yapıntısı düzeltmesi); w2×b2048 hücresi YOK
                 (teşhis T10: bellek-uygun değil); bellek aşaması YOK. (w,1024,t2) E=3 ve E=9.9 → her w için iki epoch sayısı,
                 ikisi de ≤ 157.3 s (1.5·2·T_94) → `uydur --maks-sure 157.3` ile tanımlanabilir.
  k3-kal2-hedef  KAL2_tiny_* (k3-kal-hedef tasarımı ×2) + Tiny bellek-uygunluk yoklamaları (b512 × 4 w, b2048 × w≤1.5; t2 e3 ×1)
                 + KAL2_in32_* ImageNet32-100 bellek-uygunluk yoklamaları (11 hücre, t2 e3 ×1; n_deger 5000 = CIFAR kayıtları).
                 HEDEF-VAL GİZLİLİĞİ (şef kararı 2026-10-19; ON-KAYIT §1): BÜTÜN satırlar `--dogruluk-gizle` (doğruluk hiçbir
                 çıktıya yazılmaz; saglik_ok yazılır); kural'da val_acc alt sınırı YOK; beklenti metriği saglik_ok + süre.
                 k3-kal2 (CIFAR-100 = geliştirme verisi) gizlemesiz.
  ESKİ kuyruklar (k3-*, KAL_*) TARİHSEL KAYITTIR: üretimleri BİREBİR korunur (rk_komut birak=False varsayılanı). YENİ her rakip_kos
  kuyruğu birak=True ile üretilir (ON-KAYIT §8).

DERLEME KARARI tek bayrakla (--derle hayir|evet) bütün kollara aynı uygulanır:
  evet → derleme yolu OLAN betiklerin (airbench94_muon, airbench96_faster) BÜTÜN satırlarına `--derle`; derlemeli muon'da
         `--isinma-epoch` VERİLMEZ (K3-PLAN §1: whiten_bias_grad 3. epoch'ta değişip yeniden derleme tetikler).
  legacy betikler (airbench94/95/96 ve KAL'ın airbench94_b2 varyantı) rakipte derlemesizdir ve portlarında derleme yolu yoktur
  → bayrak etkisiz olacağı için EKLENMEZ (meta.json'da yanıltıcı derle=True kaydı olmasın).
Beklenti dosyaları (kuyruk/<ad>.beklenti.json) derle kararından BAĞIMSIZDIR; YOKSA yazılır, VARSA içerik karşılaştırılır:
aynıysa dokunulmaz, farklıysa rc=2 (ön-kayıt değişmez; --uzerine-yaz beklentiyi ASLA ezmez).

Kullanım (GPU'suz, saniyeler):
  "$PY" scripts/k3_kuyruk_uret.py --derle hayir                   # ilk üretim (var olan farklı kuyruk → rc=2)
  "$PY" scripts/k3_kuyruk_uret.py --derle evet --uzerine-yaz      # derleme kararı EVET çıkarsa yeniden üretim
  "$PY" scripts/k3_kuyruk_uret.py --derle hayir --kuru            # yalnız özet; hiçbir şey yazılmaz
Seçenekler: --cikti-dir (varsayılan WS/kuyruk), --t94 (tahmin için, varsayılan 60 sn), --kuyruklar <ad...> (alt küme).
Koruma: başlatılmış kuyruk (WS/runs/kuyruklar/<ad>.baslat.json var) içeriği farklıysa --uzerine-yaz ile de EZİLMEZ (rc=2).
Test kilidi: --bolum test yalnız --veri cifar10 (resmî-test replikasyonu) satırlarında; aksi üretimde ValueError.
Çıkış kodları: 0 · 2 ayar/ön-kayıt/üzerine-yazma reddi.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import butce_doldurucu as BD  # noqa: E402  (yalnız stdlib + numpy-tembel; torch YOK)

PY_VARSAYILAN = (WS / "env" / ".venv" / "Scripts" / "python.exe").as_posix()
RAKIP_KOS = (WS / "scripts" / "rakip_kos.py").as_posix()
KAL_VARYANT = "varyantlar/B2_birlesik/airbench94_b2.py"   # B2'nin kod yolu (H05+H06 birleşik; m=1, cutout=0 → ebeveyn)
DERLENEBILIR = ("airbench94_muon", "airbench96_faster")   # portlarında derleme yolu olanlar (P7)
KUYRUKLAR = ("k3-derle", "k3-rep94", "k3-rep94muon", "k3-b0", "k3-kal", "k3-kal-hedef", "k3-kal2", "k3-kal2-hedef")
BEKLENTILI = ("k3-rep94", "k3-rep94muon", "k3-b0", "k3-kal", "k3-kal-hedef", "k3-kal2", "k3-kal2-hedef")

# betik → (batch, rakip epoch'u, K3-PLAN §5 koşum başı süre çarpanı ×T94 [ısınma dahil, CIFAR-100 45k])
BETIK = {
    "airbench94": (1024, 9.9, 1.1),
    "airbench94_muon": (2000, 8.0, 1.0),
    "airbench95": (1024, 15.0, 4.3),
    "airbench96": (1024, 37.0, 15.0),
    "airbench96_faster": (1024, 45.0, 10.0),
}
N_EGITIM = {("cifar10", "test"): 50000, ("cifar100", "val"): 45000, ("tinyimagenet32", "val"): 90000,
            ("imagenet32_100", "val"): 121689}
N_DEGER = {("cifar10", "test"): 10000, ("cifar100", "val"): 5000, ("tinyimagenet32", "val"): 10000,
           ("imagenet32_100", "val"): 5000}
B0_KOLLAR = (("B0_ab94", "airbench94"), ("B0_ab94muon", "airbench94_muon"), ("B0_ab95", "airbench95"),
             ("B0_ab96", "airbench96"), ("B0_ab96faster", "airbench96_faster"))
B0_ZAMAN_DK = {"airbench94": 20, "airbench94_muon": 20, "airbench95": 30, "airbench96": 60, "airbench96_faster": 45}
DERLE_EK_DK = 15           # derlemeli satırların zaman sınırına eklenen pay (max-autotune süreç başına derler)
DERLE_EK_SN_TAHMIN = 120   # tahmin: derlemeli satır başına derleme süresi (VARSAYIM; k3-derle ölçer)
EK_YUK_SN = 20             # tahmin: import + veri yükleme + termal bekleme + tahmin/FLOP (K3-PLAN §5)
T_SABIT_SN = 3.0           # tahmin: whitening init + TTA(5000) (VARSAYIM; KAL ölçer)

# KAL tasarımı (B2-KURULUM §5-2): w başına 6 nokta = (batch, tta, epoch). (1024, 2) iki epoch'la → t_sabit/t_adim ayrışır;
# 512/2048 ve tta 0/1 bu çiftle bağlanır. "Bir epoch" = 3 (kısa; adım terimi yine baskın değil ama ölçülebilir).
KAL_W = (0.75, 1.0, 1.5, 2.0)
KAL_NOKTA = ((1024, 2, 3.0), (1024, 2, 9.9), (512, 2, 3.0), (2048, 2, 3.0), (1024, 0, 3.0), (1024, 1, 3.0))
KAL_DUMAN = (1.0, 1024, 2, 3.0)          # aşama 1 (B0 reçetesine en yakın kısa nokta)
KAL_BELLEK = (2.0, 2048, 2, 3.0)         # §5-4: OOM beklenen; son aşamaya (4) alınır, ızgaradan çıkarılır
KAL_CUTOUT = (1.0, 1024, 2, 9.9, 12)     # §5-3: cutout 12; c0 eşi = ızgaradaki aynı konfig (hemen öncesinde koşar)
KAL_HEDEF_TTA = (0, 1, 2)
KAL_HEDEF_EPOCH = 3.0
# K3 kapanış (KAL2): bellek-uygun olmadığı teşhisle belirlenen hücre ızgaradan çıkar; hedef veriler için uygunluk yoklamaları
KAL2_DISLANAN = ((2.0, 2048),)                           # (w, B): K3-KAL-TESHIS T10 → bütün verilerde (kalıtım) uzay dışı
KAL2_TINY_YOKLAMA = tuple((w, 512) for w in KAL_W) + tuple((w, 2048) for w in KAL_W if (w, 2048) not in KAL2_DISLANAN)
KAL2_IN32_YOKLAMA = tuple((w, B) for B in (512, 1024, 2048) for w in KAL_W if (w, B) not in KAL2_DISLANAN)
# Süre tahmini (yalnız --isinma-birak satırları): ölçülen normal ms/adım (KAL + teşhis T01–T09, 2026-10-19)
OLCULEN_MS = {(0.75, 512): 42, (0.75, 1024): 92, (0.75, 2048): 225, (1.0, 512): 57, (1.0, 1024): 124, (1.0, 2048): 284,
              (1.5, 512): 104, (1.5, 1024): 238, (1.5, 2048): 542, (2.0, 512): 145, (2.0, 1024): 329}
ISINMA_EK_SN = 11.0        # ısınma = 1 epoch + cuDNN benchmark/TTA ≈ ape·ms + 11 s (KAL isinma_duvar_sn)
KAL2_EK_YUK_SN = 15.0      # süreç başlatma + veri yükleme + tahmin/FLOP + termal pencere (KAL .done sure_sn − ölçüm − ısınma)


# ───────────────────────── yardımcılar ─────────────────────────
def _g(x):
    return f"{float(x):g}"


def kural_json(d):
    return json.dumps(d, separators=(",", ":"), ensure_ascii=False)


def mekanik_kural(min_adim=None, alt=None, sabit_sn=600):
    k = {"nan_kes": True}
    if min_adim is not None:
        k["min_adim"] = int(min_adim)
    if alt:
        k["alt_sinir"] = alt
    k["sabit_sn"] = sabit_sn
    return kural_json(k)


def rk_komut(py, betik, veri, bolum, seed, derle, varyant=None, hyp=None, norm=None, isinma_epoch=True, birak=False,
             gizle=False):
    """rakip_kos.py komut listesi (yalnız gerçek argümanlar: scripts/rakip_kos.py::arguman).
    birak=True → `--isinma-birak` (ON-KAYIT §8, şef kararı 2026-10-19: YENİ bütün kuyruklar). birak=False yalnız tarihsel
    K3 kuyruklarının birebir yeniden üretimi içindir."""
    if bolum == "test" and veri != "cifar10":
        raise ValueError(f"TEST KİLİDİ: {veri} için --bolum test üretilemez (yalnız K5, kilit açılınca)")
    if betik not in BETIK:
        raise ValueError(f"bilinmeyen betik {betik}")
    k = [py, RAKIP_KOS, "--betik", betik]
    if varyant:
        k += ["--varyant", varyant]
    k += ["--veri", veri, "--bolum", bolum, "--seed", str(seed), "--cihaz", "cuda", "--isinma"]
    derlenir = derle and betik in DERLENEBILIR
    if isinma_epoch and not (derlenir and betik == "airbench94_muon"):
        k += ["--isinma-epoch", "1"]
    if birak:
        k += ["--isinma-birak"]
    if norm:
        k += ["--norm", norm]
    if hyp is not None:
        k += ["--hyp-json", json.dumps(hyp, separators=(",", ":"), sort_keys=True)]
    if derlenir:
        k += ["--derle"]
    if gizle:
        k += ["--dogruluk-gizle"]      # hedef-val gizliliği (ON-KAYIT §1)
    k += ["--cikti", "{RUN_DIR}"]
    return k


def satir(varyant, seed, etiket, asama, zaman_dk, kural, komut, **ek):
    """kuyruk.py cmd_ekle ile AYNI anahtarlar/sıra (seed str: argparse'tan geldiği gibi); ek alanlar sona (kuyruk.py yok sayar)."""
    j = {"varyant": varyant, "seed": str(seed), "etiket": etiket, "hipotez": None, "ebeveyn": None,
         "gpu_zorunlu": True, "asama": int(asama), "zaman_siniri_dk": float(zaman_dk), "kural": kural, "komut": komut}
    j.update(ek)
    return j


def kal_hyp(w, batch, tta, epoch, cutout=0):
    return {"opt": {"train_epochs": float(epoch), "batch_size": int(batch)},
            "aug": {"cutout": int(cutout)},
            "net": {"widths": BD.genislikler(w), "tta_level": int(tta)}}


def kal_ad(w, batch, tta, epoch, cutout=0, veri="cifar100", onek="KAL_"):
    on = onek + {"tinyimagenet32": "tiny_", "imagenet32_100": "in32_"}.get(veri, "")
    return f"{on}w{_g(w)}_b{batch}_t{tta}_e{_g(epoch)}" + (f"_c{cutout}" if cutout else "")


# ───────────────────────── süre tahmini (VARSAYIM: T94 ve K3-PLAN §5 çarpanları) ─────────────────────────
def tahmin_sn(j, t94):
    """Satır başı duvar süresi tahmini (sn). airbench94-ailesi hyp'li satırlar: w²·epoch ölçeği; diğerleri K3-PLAN §5 çarpanı."""
    a = j["komut"]
    al = lambda bayrak, vs=None: a[a.index(bayrak) + 1] if bayrak in a else vs  # noqa: E731
    betik, veri, bolum = al("--betik"), al("--veri"), al("--bolum")
    hyp = json.loads(al("--hyp-json")) if "--hyp-json" in a else {}
    n = N_EGITIM[(veri, bolum)]
    olcek = n / 45000.0
    c = (t94 - T_SABIT_SN) / 9.9                      # airbench94 w=1, CIFAR-100 45k: epoch başı sn
    B, E_def, carpan = BETIK[betik]
    E = float(hyp.get("opt", {}).get("train_epochs", E_def))
    if "--isinma-birak" in a and betik == "airbench94" and hyp.get("net", {}).get("widths"):
        w = hyp["net"]["widths"]["block3"] / BD.TABAN_GENISLIK["block3"]
        Bh = int(hyp["opt"]["batch_size"])
        ms = OLCULEN_MS[(w, Bh)] / 1000.0
        ape = BD.adim_per_epoch(n, Bh)
        ts = T_SABIT_SN * N_DEGER[(veri, bolum)] / 5000.0
        return ts + ms * math.ceil(ape * E) + (ms * ape + ISINMA_EK_SN) + KAL2_EK_YUK_SN
    if betik == "airbench94" and hyp.get("net", {}).get("widths"):
        w = hyp["net"]["widths"]["block3"] / BD.TABAN_GENISLIK["block3"]
        ts = T_SABIT_SN * N_DEGER[(veri, bolum)] / 5000.0
        sure = (ts + w * w * E * c * olcek) + (ts + w * w * 1.0 * c * olcek)   # ölçülen + 1 epoch ısınma
    else:
        sure = carpan * t94 * olcek * (E / E_def)
    if "--derle" in a:
        sure += DERLE_EK_SN_TAHMIN
    return sure + EK_YUK_SN


# ───────────────────────── kuyruklar ─────────────────────────
def q_derle(py, derle):
    """Derleme denemesi (derle kararından BAĞIMSIZ): CIFAR-100 val, seed 900/901 (N_dev dışı). muon tam reçete; faster 3 epoch
    (kısaltılmış, YALNIZ derleme dumanı — analize girmez). evet satırları kararı 'evet' olan kuyrukların komutunu taklit eder."""
    out = []
    kur = mekanik_kural(sabit_sn=900)
    for ad, betik, seed, d, hyp in (("DERLE_muon_hayir", "airbench94_muon", 900, False, None),
                                    ("DERLE_muon_evet", "airbench94_muon", 900, True, None),
                                    ("DERLE_muon_evet", "airbench94_muon", 901, True, None),   # sıcak önbellek ölçümü
                                    ("DERLE_faster3ep_hayir", "airbench96_faster", 900, False, {"opt": {"train_epochs": 3.0}}),
                                    ("DERLE_faster3ep_evet", "airbench96_faster", 900, True, {"opt": {"train_epochs": 3.0}})):
        et = (f"derleme denemesi {betik} {'--derle' if d else 'derlemesiz'} (CIFAR-100 val"
              + (", 3 epoch KISALTILMIS, yalniz derleme dumani" if hyp else ", rakip recetesi") + ")")
        out.append(satir(ad, seed, et, 1, 45, kur,
                         rk_komut(py, betik, "cifar100", "val", seed, d, hyp=hyp, norm="kaynak")))
    return out


def q_rep94(py, derle):
    kur = mekanik_kural(144, {"ara_acc": 0.40})       # 3 epoch × (50000//1024=48) adım
    et = "airbench94 resmi protokol (CIFAR-10 test)"
    out = [satir("rep94_c10", s, et, 2, 20, kur, rk_komut(py, "airbench94", "cifar10", "test", s, derle)) for s in (900, 901)]
    out += [satir("rep94_c10", s, et, 3, 20, kur, rk_komut(py, "airbench94", "cifar10", "test", s, derle)) for s in range(25)]
    return out


def q_rep94muon(py, derle):
    kur = mekanik_kural(75, {"ara_acc": 0.40})        # 3 epoch × (50000//2000=25) adım
    et = "airbench94_muon resmi protokol (CIFAR-10 test; ikincil satir)" + (" --derle" if derle else " derlemesiz")
    z = 20 + (DERLE_EK_DK if derle else 0)
    out = [satir("rep94muon_c10", s, et, 2, z, kur, rk_komut(py, "airbench94_muon", "cifar10", "test", s, derle))
           for s in (900, 901)]
    out += [satir("rep94muon_c10", s, et, 3, z, kur, rk_komut(py, "airbench94_muon", "cifar10", "test", s, derle))
            for s in range(10)]
    return out


def _b0_satir(py, derle, ad, betik, seed, asama):
    B = BETIK[betik][0]
    kur = mekanik_kural(3 * (45000 // B), {"val_acc": 0.05})   # ab94/95/96/faster 129, muon 66
    z = B0_ZAMAN_DK[betik] + (DERLE_EK_DK if derle and betik in DERLENEBILIR else 0)
    et = f"B0 naif port (cikis K=100) {betik}, CIFAR-100 val" + (" --derle" if derle and betik in DERLENEBILIR else "")
    return satir(ad, seed, et, asama, z, kur, rk_komut(py, betik, "cifar100", "val", seed, derle, norm="kaynak"))


def b0_sira(seedler):
    """Seed-ana sıra; seed içinde beş kol, seed indeksine göre döndürülmüş (her kol her konuma eşit sıklıkta düşer)."""
    out = []
    for i, s in enumerate(seedler):
        r = i % len(B0_KOLLAR)
        for ad, betik in B0_KOLLAR[r:] + B0_KOLLAR[:r]:
            out.append((ad, betik, s))
    return out


def q_b0(py, derle):
    out = [_b0_satir(py, derle, "B0_ab94_duman", "airbench94", 900, 1)]
    out += [_b0_satir(py, derle, ad, b, s, 2) for ad, b, s in b0_sira((900, 901))]
    out += [_b0_satir(py, derle, ad, b, s, 3) for ad, b, s in b0_sira(range(5))]
    return out


def _kal_satir(py, derle, w, batch, tta, epoch, asama, tekrar, cutout=0, veri="cifar100", onek="KAL_", birak=False,
               etiket_ek="", gizle=False, **ek):
    n = N_EGITIM[(veri, "val")]
    alt = 0.02 if veri in ("tinyimagenet32", "imagenet32_100") else 0.05
    kur = mekanik_kural(3 * (n // batch), None if gizle else {"val_acc": alt})   # gizlide progress'te val_acc yok
    hyp = kal_hyp(w, batch, tta, epoch, cutout)
    k = rk_komut(py, "airbench94", veri, "val", 0, derle, varyant=KAL_VARYANT, hyp=hyp, norm="kaynak", birak=birak,
                 gizle=gizle)
    j = satir(kal_ad(w, batch, tta, epoch, cutout, veri, onek), 0,
              f"{onek.rstrip('_')} kalibrasyon {veri} w={_g(w)} B={batch} tta={tta} E={_g(epoch)}"
              + (f" cutout={cutout}" if cutout else "") + f" (B2-KURULUM §5, tekrar {tekrar})" + etiket_ek, asama, 15, kur, k,
              **ek)
    j["zaman_siniri_dk"] = float(max(15, math.ceil(4 * tahmin_sn(j, 60.0) / 60.0)))
    return j


def kal_tekrar_sira():
    """Izgara (KAL_NOKTA × KAL_W) nokta-ana / genişlik-iç sırası; bellek konfigürasyonu çıkarılır."""
    out = []
    for batch, tta, epoch in KAL_NOKTA:
        for w in KAL_W:
            if (w, batch, tta, epoch) == KAL_BELLEK:
                continue
            out.append((w, batch, tta, epoch))
    return out


def q_kal(py, derle):
    sira = kal_tekrar_sira()                                # 23 nokta
    out = [_kal_satir(py, derle, *KAL_DUMAN, asama=1, tekrar=1)]
    for p in sira:                                         # tekrar 1 (aşama 2): duman noktası hariç
        if p == KAL_DUMAN:
            continue
        out.append(_kal_satir(py, derle, *p, asama=2, tekrar=1))
        if p == KAL_CUTOUT[:4]:                            # §5-3: c0 (bu satır) ↔ c12 ardışık
            out.append(_kal_satir(py, derle, *KAL_CUTOUT[:4], asama=2, tekrar=1, cutout=KAL_CUTOUT[4]))
    for p in reversed(sira):                               # tekrar 2 (aşama 3): ters sıra (termal kayma dengelenir)
        out.append(_kal_satir(py, derle, *p, asama=3, tekrar=2))
    for t in (1, 2):                                       # §5-4 bellek: OOM BEKLENEN sonuç (son aşama → kapı koşmaz)
        j = _kal_satir(py, derle, *KAL_BELLEK, asama=4, tekrar=t, oom_beklenen=True)
        j["etiket"] += " BELLEK denemesi: OOM (rc!=0) BEKLENEN SONUC -> B2 PRUNED karari"
        out.append(j)
    return out


def q_kal_hedef(py, derle):
    sira = [(w, 1024, t, KAL_HEDEF_EPOCH) for t in KAL_HEDEF_TTA for w in KAL_W]   # 12 nokta
    duman = (1.0, 1024, 2, KAL_HEDEF_EPOCH)
    out = [_kal_satir(py, derle, *duman, asama=1, tekrar=1, veri="tinyimagenet32")]
    out += [_kal_satir(py, derle, *p, asama=2, tekrar=1, veri="tinyimagenet32") for p in sira if p != duman]
    out += [_kal_satir(py, derle, *p, asama=3, tekrar=2, veri="tinyimagenet32") for p in reversed(sira)]
    return out


def q_kal2(py, derle):
    """K3 kapanış: k3-kal tasarımı + --isinma-birak; KAL2_DISLANAN hücreleri ve bellek aşaması YOK."""
    kw = dict(onek="KAL2_", birak=True, etiket_ek=" | K3 kapanış: --isinma-birak")
    sira = [p for p in kal_tekrar_sira() if (p[0], p[1]) not in KAL2_DISLANAN]
    out = [_kal_satir(py, derle, *KAL_DUMAN, asama=1, tekrar=1, **kw)]
    for p in sira:
        if p == KAL_DUMAN:
            continue
        out.append(_kal_satir(py, derle, *p, asama=2, tekrar=1, **kw))
        if p == KAL_CUTOUT[:4]:
            out.append(_kal_satir(py, derle, *KAL_CUTOUT[:4], asama=2, tekrar=1, cutout=KAL_CUTOUT[4], **kw))
    for p in reversed(sira):
        out.append(_kal_satir(py, derle, *p, asama=3, tekrar=2, **kw))
    return out


def q_kal2_hedef(py, derle):
    """Tiny: k3-kal-hedef tasarımı ×2 + bellek-uygunluk yoklamaları (aşama 2); IN32-100 yoklamaları SON aşamada (4)."""
    kw = dict(onek="KAL2_", birak=True, gizle=True, etiket_ek=" | K3 kapanış: --isinma-birak --dogruluk-gizle")
    yk = dict(onek="KAL2_", birak=True, gizle=True,
              etiket_ek=" | K3 kapanış: bellek-uygunluk yoklaması (--isinma-birak --dogruluk-gizle)")
    T = "tinyimagenet32"
    sira = [(w, 1024, t, KAL_HEDEF_EPOCH) for t in KAL_HEDEF_TTA for w in KAL_W]
    duman = (1.0, 1024, 2, KAL_HEDEF_EPOCH)
    out = [_kal_satir(py, derle, *duman, asama=1, tekrar=1, veri=T, **kw)]
    out += [_kal_satir(py, derle, *p, asama=2, tekrar=1, veri=T, **kw) for p in sira if p != duman]
    out += [_kal_satir(py, derle, w, B, 2, KAL_HEDEF_EPOCH, asama=2, tekrar=1, veri=T, **yk) for w, B in KAL2_TINY_YOKLAMA]
    out += [_kal_satir(py, derle, *p, asama=3, tekrar=2, veri=T, **kw) for p in reversed(sira)]
    out += [_kal_satir(py, derle, w, B, 2, KAL_HEDEF_EPOCH, asama=4, tekrar=1, veri="imagenet32_100", **yk)
            for w, B in KAL2_IN32_YOKLAMA]
    return out


URETICI = {"k3-derle": q_derle, "k3-rep94": q_rep94, "k3-rep94muon": q_rep94muon, "k3-b0": q_b0,
           "k3-kal": q_kal, "k3-kal-hedef": q_kal_hedef, "k3-kal2": q_kal2, "k3-kal2-hedef": q_kal2_hedef}


# ───────────────────────── beklenti (ÖN-KAYIT; derle kararından bağımsız SABİTLER) ─────────────────────────
_SONLU = {"tur": "sonlu", "kaynak": "mekanik: metrik sonlu olmalı (NaN/Inf = ıraksama/hata)"}
_FARKLI = {"tur": "farkli_seedler_farkli", "kaynak": "R5: seed bağlı (rakip_kos tohumlar) → farklı seed farklı sonuç; aynıysa seed bağlanmamış"}
_KOLLAR = {"tur": "kollar_farkli", "kaynak": "mekanik: beş kol farklı betik → aynı seed'de bit-bit aynı sonuç = plasebo kol / yanlış betik"}
_JORDAN = "Jordan 2024, arXiv:2404.00498v2, Tablo 4 (airbench94, TTA, n=10000, ort. 94.01%, std 0.128 pt); repo KellerJordan/cifar10-airbench@4c1b6d1e"
_SURE = {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": 600,
         "kaynak": "mekanik: CUDA-event süresi pozitif ve bekçi sınırı içinde (A100 3.83 s; RTX 4050 Laptop tahmini 30–90 s, K3-PLAN §5); "
                   "üst sınır asılma/termal askı bekçisi, bilimsel kapı değil"}
_C100_ALT = {"tur": "aralik", "alt": 0.05, "ust": 1.0,
             "kaynak": "mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2); airbench94 ölçeğinde CIFAR-100 literatür "
                       "değeri YOK (literatur-cipa §3.1-3) → bilimsel bant konmaz"}
_C100_TAVAN = {"tur": "aralik", "alt": 0.0, "ust": 0.816,
               "kaynak": "TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 "
                         "81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5, test, 50k train) → İHLAL = sızıntı / val–train "
                         "karışması / yanlış metrik soruşturması"}


def _min(n, neden="mekanik: aşamadaki satır sayısı kadar başarılı koşum"):
    return {"tur": "min_kosum", "n": n, "kaynak": neden}


def beklentiler():
    rep94 = {
        "_aciklama": "ÖN-KAYIT (2026-10-14, rakip-kurucu, hafif mod): K3-PLAN §1 taslağı BİREBİR (eşik değerleri aynı; yalnız her "
                     "kurala `kaynak` ve aşamalara `aciklama` eklendi). Koşumdan ÖNCE yazıldı, sonra DEĞİŞTİRİLMEZ; derle kararından "
                     "bağımsız (legacy airbench94 derlemesiz). Kuyrukta aşama-1 satırı yok (duman = k3-derle/k3-b0); aşama 3 kapısını "
                     "kuyruk koşmaz (son aşama) → şef: beklenti_kontrol --asama 3 + replikasyon_kapisi (YEŞİL bant 94.01 ± 0.26 pt = "
                     "2×std; SARI ±0.52).",
        "metrik": "test_acc", "yon": "max",
        "asama": {
            "1": {"aciklama": "duman (bu kuyrukta satır yok; taslakta olduğu gibi korunur)",
                  "kurallar": [dict(_SONLU), {"tur": "aralik", "alt": 0.0, "ust": 1.0, "kaynak": "metrik tanımı"},
                               _min(1)]},
            "2": {"aciklama": "ÖN-UÇUŞ seed 900, 901 — TAM protokol (9.9 epoch, TTA 2; kısaltma YOK); bant n=2 gürültüsü için SARI",
                  "kurallar": [dict(_SONLU), dict(_FARKLI),
                               {"tur": "aralik", "varyant": "rep94_c10", "alt": 0.9349, "ust": 0.9453,
                                "kaynak": "Jordan 2024 Tablo 4: 94.01±0.128 (n=1e4); 2 seed için SARI bandı (±0.52 pt ≈ 4σ) — "
                                          "kısaltma YOK, gevşetme yalnız n=2 gürültüsü için"},
                               dict(_SURE)]},
            "3": {"aciklama": "TAM seed 0–24 (25 seed); bilimsel karar replikasyon_kapisi.py (--lit 0.9401 --tolerans 0.0026)",
                  "kurallar": [dict(_SONLU), dict(_FARKLI), _min(25, "K3-PLAN §1: tam koşum 25 seed (Tablo 4 karşılaştırması)")]},
        },
    }
    rep94muon = {
        "_aciklama": "ÖN-KAYIT (2026-10-14): K3-PLAN §1 ikincil satırı (airbench94_muon CIFAR-10 test, ≥10 seed) — rep94 taslağının "
                     "aynısı, varyant rep94muon_c10. Çıpa: airbench94_muon.py docstring 94.01% (n=200), std verilmemiş → rep94 "
                     "toleransı kullanılır (not edilir). Derle kararından bağımsız (egitim_sure_sn derlemeyi içermez: derleme ısınmada).",
        "metrik": "test_acc", "yon": "max",
        "asama": {
            "2": {"aciklama": "ÖN-UÇUŞ seed 900, 901 — tam reçete (8 epoch, TTA 2)",
                  "kurallar": [dict(_SONLU), dict(_FARKLI),
                               {"tur": "aralik", "varyant": "rep94muon_c10", "alt": 0.9349, "ust": 0.9453,
                                "kaynak": "airbench94_muon.py docstring @4c1b6d1e: 94.01% (n=200, std yok) → rep94 toleransı (Jordan "
                                          "2024 Tablo 4 std 0.128 pt); 2 seed için SARI bandı ±0.52 pt (K3-PLAN §1 ikincil satır) — "
                                          "kısaltma YOK"},
                               dict(_SURE)]},
            "3": {"aciklama": "TAM seed 0–9 (≥10); karar replikasyon_kapisi.py --baseline rep94muon_c10 --min-seed 10",
                  "kurallar": [dict(_SONLU), dict(_FARKLI), _min(10, "K3-PLAN §1: ikincil satır ≥10 seed")]},
        },
    }
    b0 = {
        "_aciklama": "ÖN-KAYIT (2026-10-14): K3-PLAN §2. CIFAR-100 val, airbench94 ölçeğinde literatür değeri YOK → yalnız mekanik alt "
                     "sınır 0.05 + TAVAN (hata) 0.816 (kol ortalaması). İNCELE eşiği 0.793 beklenti_kontrol.py'de UYARI seviyeli "
                     "aralık türü olmadığı için kapıya KONMADI (kapıyı durdururdu): `_incele` alanı + K3-RUNBOOK §5 komutu. "
                     "airbench96 kolu için aralık kuralı konmaz (sürüm farkı; kaynaklı bant yok), yalnız tavan. Derle kararından bağımsız.",
        "_incele": {"metrik": "val_acc", "esik": 0.793, "seviye": "İNCELE (durdurmaz)",
                    "kaynak": "airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, test, 50k train, 40 ep makale sürümü); bizim "
                              "legacy 37 ep + 45k train + val → birkaç puan altı beklenir. Kol ort. ≥ 0.793 → sızıntı/split/metrik "
                              "soruşturması (analiz durmaz)"},
        "metrik": "val_acc", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN: B0_ab94_duman seed 900 (tam reçete; analize girmez)",
                  "kurallar": [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), _min(1)]},
            "2": {"aciklama": "ÖN-UÇUŞ: beş kol × seed 900, 901 (tam reçeteler; kısaltma YOK)",
                  "kurallar": [dict(_SONLU), dict(_FARKLI), dict(_KOLLAR), dict(_C100_ALT), dict(_C100_TAVAN), _min(10)]},
            "3": {"aciklama": "TAM: beş kol × seed 0–4 (eşleştirilmiş); T_94 = B0_ab94 sure_gecerli=1 medyanı",
                  "kurallar": [dict(_SONLU), dict(_FARKLI), dict(_KOLLAR), dict(_C100_ALT), dict(_C100_TAVAN), _min(25)]},
        },
    }
    kal_alt = {"tur": "aralik", "alt": 0.05, "ust": 1.0,
               "kaynak": "mekanik alt sınır: CIFAR-100 şans 0.01 + pay; KISALTILMIŞ kalibrasyon koşumları (3/9.9 epoch, değişken w/B/tta) "
                         "— yalnız süre ölçümü içindir, doğruluk analize girmez → bilimsel bant UYGULANMAZ"}
    kal = {
        "_aciklama": "ÖN-KAYIT (2026-10-14): B2-KURULUM §5 kalibrasyon (KAL_*). YALNIZ MEKANİK kurallar (süre ölçümü; doğruluk analize "
                     "girmez). sure_gecerli=0 koşumlar kapıyı DURDURMAZ (termal askı beklenebilir); butce_doldurucu.py uydur yalnız "
                     "sure_gecerli=1'i okur — eksik kalan nokta için aynı satır <ad>-tekrar kuyruğuyla yeniden koşulur. Derle "
                     "kararından bağımsız (airbench94_b2 legacy tabanlı, derleme yolu yok).",
        "metrik": "val_acc", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN: KAL_w1_b1024_t2_e3 (varyant + hyp-json yolu GPU'da)",
                  "kurallar": [dict(_SONLU), dict(kal_alt), _min(1)]},
            "2": {"aciklama": "TEKRAR 1: ızgara (4 w × 6 nokta, bellek noktası hariç) + cutout 12 (w=1, 9.9 ep)",
                  "kurallar": [dict(_SONLU), dict(kal_alt), _min(23)]},
            "3": {"aciklama": "TEKRAR 2 (gürültü için ×2, ters sıra)",
                  "kurallar": [dict(_SONLU), dict(kal_alt), _min(23)]},
            "4": {"aciklama": "BELLEK denemesi (B2-KURULUM §5-4): batch 2048 × genişlik 2. OOM (rc≠0, stdout.log'da OutOfMemoryError) "
                              "BEKLENEN BİR SONUÇTUR, kurulum hatası DEĞİL: satırlar `oom_beklenen=true` işaretli; B2 sürücüsü bu "
                              "konfigde PRUNED işaretler; 2048'in uzaydan çıkarılması mı PRUNED mı kalacağı ön-kayıt KARARI. Son aşama → "
                              "kuyruk kapı koşmaz; elle beklenti_kontrol'de 'rc≠0 İHLAL' satırı yalnız OOM ise bu sonuç kaydıdır.",
                  "kurallar": [dict(_SONLU), dict(kal_alt)]},
        },
    }
    tiny_alt = {"tur": "aralik", "alt": 0.02, "ust": 1.0,
                "kaynak": "mekanik alt sınır: Tiny-ImageNet-32 şans 1/200 = 0.005 + pay; KISALTILMIŞ (3 epoch) kalibrasyon koşumu — "
                          "yalnız süre ölçümü, bilimsel bant UYGULANMAZ"}
    kal_hedef = {
        "_aciklama": "ÖN-KAYIT (2026-10-14): B2-KURULUM §5-5 hedef veri kalibrasyonu: Tiny n_deger=10 000 için tta × w sabit kayıtları "
                     "(batch 1024, 3 epoch, ×2). t_adim(w,B) CIFAR-100 KAL satırlarıyla ORTAK uydurulur (uydur --desen '^KAL_' tek "
                     "çağrı). IN32-100 n_deger=5 000 = CIFAR-100 → ek kayıt yok. YALNIZ MEKANİK kurallar; derle kararından bağımsız.",
        "metrik": "val_acc", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN: KAL_tiny_w1_b1024_t2_e3 (Tiny veri yolu GPU'da)",
                  "kurallar": [dict(_SONLU), dict(tiny_alt), _min(1)]},
            "2": {"aciklama": "TEKRAR 1 (kalan 11 nokta)", "kurallar": [dict(_SONLU), dict(tiny_alt), _min(11)]},
            "3": {"aciklama": "TEKRAR 2 (12 nokta, ters sıra)", "kurallar": [dict(_SONLU), dict(tiny_alt), _min(12)]},
        },
    }
    k2_not = (" K3 KAPANIŞ (şef kararı 2026-10-19; rakip/K3-KAL-TESHIS.md §D, sonuclar/k3-kal-teshis.md): bütün satırlar "
              "--isinma-birak. Bu koşumlardan ayrıca bellek-uygunluk tablosu üretilir (butce_doldurucu.py uygunluk/uydur "
              "--uygunluk-desen '^KAL2_'; eşikler UYGUNLUK_ESIK, koşumdan ÖNCE sabit). YALNIZ MEKANİK kapı; yavaş (uygun olmayan) "
              "hücre kapıyı DURDURMAZ — o bir ölçüm sonucudur.")
    kal2 = {
        "_aciklama": "ÖN-KAYIT (2026-10-19): k3-kal tasarımının KAL2_ yinelemesi; w2×b2048 hücresi ve bellek aşaması YOK." + k2_not,
        "metrik": "val_acc", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN: KAL2_w1_b1024_t2_e3 (--isinma-birak yolu)", "kurallar": [dict(_SONLU), dict(kal_alt), _min(1)]},
            "2": {"aciklama": "TEKRAR 1: ızgara (23 nokta; w2×b2048 zaten yok; duman hariç 22) + cutout 12 (w=1, 9.9 ep)",
                  "kurallar": [dict(_SONLU), dict(kal_alt), _min(23)]},
            "3": {"aciklama": "TEKRAR 2 (23 nokta, ters sıra; c12 yok)", "kurallar": [dict(_SONLU), dict(kal_alt), _min(23)]},
        },
    }
    saglik = {"tur": "aralik", "alt": 1.0, "ust": 1.0,
              "kaynak": "mekanik sağlık (HEDEF-VAL GİZLİ, ON-KAYIT §1): her koşumda saglik_ok = (TTA val doğruluğu > 0.02, şans "
                        "üstü) köprüde hesaplanır, SAYI hiçbir yere yazılmaz; varyant ortalaması 1.0 olmalı (hepsi True)"}
    sure_k = {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": 600,
              "kaynak": "mekanik: CUDA-event süresi pozitif ve bekçi sınırı içinde (KAL2 satırları ≤ ~160 s beklenir; 600 = asılma)"}
    kal2_hedef = {
        "_aciklama": "ÖN-KAYIT (2026-10-19; gizlilik revizyonu koşumdan ÖNCE, şef kararı): k3-kal-hedef tasarımının KAL2_tiny_ "
                     "yinelemesi + Tiny/IN32-100 bellek-uygunluk yoklamaları (t2, 3 epoch, ×1). t_adim CIFAR KAL2 ile ORTAK "
                     "uydurulur. BÜTÜN satırlar --dogruluk-gizle: kapı metriği val_acc DEĞİL saglik_ok (bool); doğruluk aralığı "
                     "kuralı YOK." + k2_not,
        "metrik": "saglik_ok", "yon": "max",
        "asama": {
            "1": {"aciklama": "DUMAN: KAL2_tiny_w1_b1024_t2_e3", "kurallar": [dict(_SONLU), dict(saglik), dict(sure_k), _min(1)]},
            "2": {"aciklama": "TEKRAR 1 (11 nokta) + Tiny yoklamaları (b512 ×4 w, b2048 × w≤1.5)",
                  "kurallar": [dict(_SONLU), dict(saglik), dict(sure_k), _min(18)]},
            "3": {"aciklama": "TEKRAR 2 (12 nokta, ters sıra)",
                  "kurallar": [dict(_SONLU), dict(saglik), dict(sure_k), _min(12)]},
            "4": {"aciklama": "ImageNet32-100 bellek-uygunluk yoklamaları (11 hücre; SON aşama → kuyruk kapı koşmaz)",
                  "kurallar": [dict(_SONLU), dict(saglik), dict(sure_k), _min(11)]},
        },
    }
    return {"k3-rep94": rep94, "k3-rep94muon": rep94muon, "k3-b0": b0, "k3-kal": kal, "k3-kal-hedef": kal_hedef,
            "k3-kal2": kal2, "k3-kal2-hedef": kal2_hedef}


# ───────────────────────── yazım ─────────────────────────
def jsonl_metni(satirlar):
    return "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in satirlar)


def atomik_yaz(yol, metin):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(metin, encoding="utf-8", newline="\n")
    os.replace(tmp, yol)


class Ret(Exception):
    pass


def uret(derle, cikti_dir, uzerine_yaz=False, kuru=False, t94=60.0, kuyruklar=KUYRUKLAR, py=PY_VARSAYILAN):
    """Dönüş: özet sözlüğü. Reddedilen durumda Ret (rc=2) — o ana kadar HİÇBİR dosya yazılmamış olur (önce denetim, sonra yazım)."""
    if derle not in ("hayir", "evet"):
        raise Ret("--derle hayir|evet")
    d = derle == "evet"
    cikti_dir = Path(cikti_dir)
    kuyruklar_dir = cikti_dir.parent / "runs" / "kuyruklar"
    B = beklentiler()
    plan, red = [], []
    ozet = {"uretim": datetime.now().isoformat(timespec="seconds"), "derle": derle, "t94_varsayim_sn": t94,
            "betik": "scripts/k3_kuyruk_uret.py", "kuyruklar": {}}
    for ad in kuyruklar:
        if ad not in URETICI:
            raise Ret(f"bilinmeyen kuyruk {ad}")
        satirlar = URETICI[ad](py, d)
        metin = jsonl_metni(satirlar)
        yol = cikti_dir / f"{ad}.jsonl"
        durum = "yeni"
        if yol.exists():
            if yol.read_text(encoding="utf-8") == metin:
                durum = "degismedi"
            elif (kuyruklar_dir / f"{ad}.baslat.json").exists():
                red.append(f"{ad}: kuyruk BAŞLATILMIŞ ({kuyruklar_dir / (ad + '.baslat.json')}) ve içerik farklı — ezilmez; yeni ad ver")
            elif not uzerine_yaz:
                red.append(f"{ad}: {yol} var ve içerik farklı (--uzerine-yaz ile ezilir)")
            else:
                durum = "uzerine_yazildi"
        if durum != "degismedi":
            plan.append((yol, metin))
        asamalar = {}
        for j in satirlar:
            a = asamalar.setdefault(str(j["asama"]), {"satir": 0, "tahmin_sn": 0.0})
            a["satir"] += 1
            a["tahmin_sn"] += tahmin_sn(j, t94)
        ozet["kuyruklar"][ad] = {"satir": len(satirlar), "asama": {k: {"satir": v["satir"], "tahmin_sa": round(v["tahmin_sn"] / 3600, 3)}
                                                                   for k, v in sorted(asamalar.items())},
                                 "tahmin_gpu_sa": round(sum(v["tahmin_sn"] for v in asamalar.values()) / 3600, 3),
                                 "sha256": hashlib.sha256(metin.encode("utf-8")).hexdigest(), "durum": durum,
                                 "beklenti": f"{ad}.beklenti.json" if ad in BEKLENTILI else None}
        if ad in BEKLENTILI:
            by = cikti_dir / f"{ad}.beklenti.json"
            if by.exists():
                try:
                    eski = json.loads(by.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    eski = None
                if eski != B[ad]:
                    red.append(f"{ad}: beklenti dosyası {by} var ve ön-kayıt sabitinden FARKLI — beklenti DEĞİŞTİRİLMEZ (elle incele)")
                ozet["kuyruklar"][ad]["beklenti_durum"] = "degismedi" if eski == B[ad] else "FARKLI"
            else:
                plan.append((by, json.dumps(B[ad], ensure_ascii=False, indent=2) + "\n"))
                ozet["kuyruklar"][ad]["beklenti_durum"] = "yeni"
    ozet["toplam_satir"] = sum(v["satir"] for v in ozet["kuyruklar"].values())
    ozet["toplam_tahmin_gpu_sa"] = round(sum(v["tahmin_gpu_sa"] for v in ozet["kuyruklar"].values()), 3)
    ozet["tahmin_notu"] = (f"VARSAYIM: T94={t94:g} sn; K3-PLAN §5 çarpanları (ab94 1.1, muon 1.0, ab95 4.3, ab96 15, faster 10; CIFAR-10 "
                           f"×50/45); KAL: (t_sabit {T_SABIT_SN:g} sn + w²·E·(T94−t_sabit)/9.9) + 1 epoch ısınma; koşum başı ek yük "
                           f"{EK_YUK_SN} sn; derlemeli satır +{DERLE_EK_SN_TAHMIN} sn. k3-b1 DAHİL DEĞİL.")
    if red:
        raise Ret("; ".join(red))
    if not kuru:
        for yol, metin in plan:
            atomik_yaz(yol, metin)
        atomik_yaz(cikti_dir / "k3_uretim_ozeti.json", json.dumps(ozet, ensure_ascii=False, indent=2) + "\n")
    return ozet


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--derle", required=True, choices=["hayir", "evet"])
    p.add_argument("--uzerine-yaz", action="store_true")
    p.add_argument("--kuru", action="store_true", help="hiçbir şey yazma; yalnız özet")
    p.add_argument("--cikti-dir", default=str(WS / "kuyruk"))
    p.add_argument("--t94", type=float, default=60.0, help="süre tahmini için T_94 varsayımı (sn)")
    p.add_argument("--kuyruklar", nargs="+", default=list(KUYRUKLAR), choices=list(KUYRUKLAR))
    p.add_argument("--py", default=PY_VARSAYILAN, help="kuyruk satırlarındaki python yolu")
    a = p.parse_args(argv)
    try:
        oz = uret(a.derle, a.cikti_dir, a.uzerine_yaz, a.kuru, a.t94, tuple(a.kuyruklar), a.py)
    except Ret as e:
        print(f"[k3_kuyruk_uret] REDDEDİLDİ (rc=2): {e}", file=sys.stderr)
        return 2
    for ad, v in oz["kuyruklar"].items():
        asa = ", ".join(f"a{k}={x['satir']}" for k, x in v["asama"].items())
        print(f"{ad:<14} {v['satir']:>3} satır ({asa})  ~{v['tahmin_gpu_sa']:.2f} GPU-sa  kuyruk:{v['durum']}"
              + (f"  beklenti:{v.get('beklenti_durum')}" if v.get("beklenti") else ""))
    print(f"TOPLAM {oz['toplam_satir']} satır, ~{oz['toplam_tahmin_gpu_sa']:.2f} GPU-sa (derle={a.derle}; {oz['tahmin_notu']})")
    print("KURU — hiçbir şey yazılmadı" if a.kuru else f"yazıldı → {a.cikti_dir} (BAŞLATILMADI)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

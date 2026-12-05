# -*- coding: utf-8 -*-
"""
k4_kuyruk_uret.py — K4 TUR 1 kuyruklarını (kuyruk.py JSONL satır biçimi) ve ÖN-KAYITLI beklenti dosyalarını ÜRETİR.
HİÇBİR ŞEY BAŞLATMAZ (kuyruk.py kos çağrılmaz; torch import edilmez; GPU'ya dokunulmaz). Satır/komut yardımcıları
k3_kuyruk_uret.py'den (rk_komut, satir, mekanik_kural, jsonl_metni, atomik_yaz) — K3 B0_ab94 satırıyla AYNI komut biçimi.

Kaynak: hipotezler/TUR1-ONAY.md (kullanıcı onayı 2026-10-19 12:03), H03.md, H03b.md, H07b.md, H09.md, H05.md, SIRALAMA.md §1/§4.
Ebeveyn B0_ab94 = K3 k3-b0 satırı (airbench94 portu, CIFAR-100 val, --norm kaynak, --isinma --isinma-epoch 1, derlemesiz legacy);
tek fark `--isinma-birak` (ON-KAYIT §8; köprüde artık varsayılan, komutta AÇIKÇA yazılır).

Kuyruklar
  k4-tur1  (bu betik `uret`): kademeli, 5 aşama
     a1 DUMAN T_94-sınıfı   s900: H09_b512_T94_duman, H05_hl10_duman              (kapı: süre T_94 ±%5 HER koşum — H09 kartı)
     a2 DUMAN H03 3×        s900: H03_ep3x_duman                                  (kapı: mekanik; 3× süre ±%5 yalnız UYARI — H03 kartı)
     a3 ÖN-UÇUŞ T_94-sınıfı 900/901: B0_ab94, H09_b512_T94, H05_hl10               (kapı: süre T_94 ±%5, kollar farklı, yön/tavan, çıpa)
     a4 ÖN-UÇUŞ H03         900/901: H03_ep2x, H03_ep3x                           (kapı: K3 çıpasına göre yön + tavan; süre mekanik)
     a5 TAM (N_dev'e girer): tarama seed 100–104 × {B0_ab94, H09_b512_T94, H05 ×5}; doğrulama seed 200–214 × {B0_ab94,
        H09_b512_T94, H03 ×5}; kollar seed içinde serpiştirilmiş + seed başına döndürülmüş (k3-b0 deseni) → 140 satır.
     Süre bantları aşamalara bölündü çünkü beklenti_kontrol `ikincil_aralik` kuralı varyant süzmez (aşamadaki bütün koşumlara uygulanır).
  k4-tur1-dogrulama (bu betik `dogrulama`; ŞİMDİ YAZILMAZ — şef H05 tarama sonucunu ve H09 kararını görünce):
     H05 doğrulama (seçilen m, seed 200–214, 15) ± H09 koşullu ablasyon H09_b512_ep9p9 (seed 200–214, 15; yalnız H09 TUT ise).
     Ebeveyn koşumları k4-tur1'de (B0_ab94 200–214) → eşleştirme oradan; yeni ebeveyn satırı YOK.

Yardımcı (CPU, salt-okunur runs/):
  h05-sec        H05 tarama kuralı (kart, mekanik): seed 100–104 eşli Δ̄_ℓ = ort(H05_ℓ − B0_ab94); max ≤ 0 → ÖLDÜR, aksi argmax ℓ.
  sure-denetle   varyant başına MEDYAN egitim_sure_sn (yalnız sure_gecerli=1) vs beklenen ±%5 (butce_doldurucu.gecerlilik).

Kullanım (GPU'suz, saniyeler):
  "$PY" scripts/k4_kuyruk_uret.py uret [--kuru] [--uzerine-yaz]
  "$PY" scripts/k4_kuyruk_uret.py dogrulama --h05-m 4 --h09-ablasyon hayir [--kuru]
  "$PY" scripts/k4_kuyruk_uret.py h05-sec
  "$PY" scripts/k4_kuyruk_uret.py sure-denetle --kuyruk k4-tur1 [--asama 5]
  TUR 4 (H11 birleşim kartı; ayrıntı: dosyadaki "K4 TUR 4" bloğu):
  "$PY" scripts/k4_kuyruk_uret.py tur4-duman [--kuru]        # k4-tur4-duman (a1: A@½T, A@T, B@T, C@T; s900)
  "$PY" scripts/k4_kuyruk_uret.py tur4 [--dus A] [--ad ..]  # k4-tur4 (a2 ön-uçuş 6, a3 tam 135); duman sonucunu okur
  "$PY" scripts/k4_kuyruk_uret.py tur4-devam [--ad k4-tur4-v2]  # tam aşama durduysa kalan satırlar (ıraksayan aday hariç)
  "$PY" scripts/k4_kuyruk_uret.py tur4-hyp [--kuru]          # varyantlar/H11_birlesim/hyp/*.json
  "$PY" scripts/k4_kuyruk_uret.py tur4-sure [--kuyruk ..]    # HER koşum süre G ±%5 (H11 kartı)
Koruma (k3_kuyruk_uret ile aynı): içerik farklı var olan kuyruk --uzerine-yaz ister; BAŞLATILMIŞ kuyruk (runs/kuyruklar/<ad>.baslat.json)
ezilmez; var olan beklenti dosyası farklıysa ASLA ezilmez (rc=2). Test kilidi: --bolum test üretilemez (rk_komut).
Çıkış kodları: 0 · 2 ayar/ön-kayıt/üzerine-yazma reddi.
"""
import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import butce_doldurucu as BD  # noqa: E402
import k3_kuyruk_uret as K3  # noqa: E402

PY_VARSAYILAN = K3.PY_VARSAYILAN
KALIBRASYON = WS / "sonuclar" / "kalibrasyon" / "butce_kalibrasyon.json"
AD = "k4-tur1"
AD_DOG = "k4-tur1-dogrulama"
VERI, BOLUM, N_EG, N_DEG = "cifar100", "val", 45000, 5000

# ── ön-kayıtlı sabitler (kartlar; TUR1-ONAY) ──
T94 = 52.42                                   # K3 B0_ab94 sure_gecerli=1 medyanı (orkestrasyon_durumu 2026-10-18 23:27)
TOL = BD.TOLERANS                             # ±%5
TARAMA = tuple(range(100, 105))
DOGRULAMA = tuple(range(200, 215))            # 15 seed (K3.5 σ_d kuralı; kullanıcı onayı 2026-10-19)
ONUCUS = (900, 901)
DUMAN = 900
EBEVEYN = "B0_ab94"
H03_EPOCH = (("H03_ep0p5x", 4.95), ("H03_ep0p75x", 7.425), ("H03_ep1p5x", 14.85), ("H03_ep2x", 19.8), ("H03_ep3x", 29.7))
H05_M = (("H05_hl0p25", 0.25), ("H05_hl0p5", 0.5), ("H05_hl2", 2.0), ("H05_hl4", 4.0), ("H05_hl10", 10.0))
H05_VARYANT = "varyantlar/H05_headlr/airbench94_headlr.py"
H09 = "H09_b512_T94"
H09_ABL = "H09_b512_ep9p9"
H09_ABL_EPOCH = 9.9
H09_KART_E = 10.6128                          # kartın elle hesabı (H09.md Uygulama notu); geçerli olan hesapla çıktısı
ZAMAN_DK = 20.0                               # K3 B0 airbench94 satırıyla aynı (en uzun satır H03 3× ≈ 3.5 dk)
B0_K3_ORT, B0_K3_STD = 0.6948, 0.0019         # K3 B0_ab94 s0–4 (n=5)
SIGMA_RUN, SIGMA_D = 0.00355, 0.0050          # hata-analizi §5 (havuzlanmış run-std; σ_d ≈ √2·σ_run)
GURULTU_2SEED = round(2 * SIGMA_D / math.sqrt(2), 4)   # 2·SE(n=2 eşli fark ortalaması) = 0.0071
B0_BANT = 0.01                                # ±1.0 pp ≈ ±4·SE(2-seed ort. vs K3 ort.) = 4·√(σ_run²/2 + std²/5)


def ek_yuk_sn(E):
    """Ölçülmüş koşum başı ek yük o(E) ≈ 30 + 0.75·E sn (SIRALAMA §1; KAL2 ardışık başlangıç aralıkları; E=9.9 → 37.4)."""
    return 30.0 + 0.75 * float(E)


def tablo_yukle(yol=KALIBRASYON):
    return BD.KalibrasyonTablosu.yukle(yol)


def zamanlanan_sn(tablo, B, E, tta=2):
    """Kalibrasyon modeli: t_sabit(w1, tta, 5000) + t_adim(w1, B)·⌈ape·E⌉ (butce_doldurucu ile aynı)."""
    ape = BD.adim_per_epoch(N_EG, B)
    return tablo.t_sabit(1.0, tta, N_DEG) + tablo.t_adim(1.0, B) * math.ceil(ape * float(E)), math.ceil(ape * float(E))


def h09_doldur(tablo):
    """H09 epoch'u ORTAK doldurucudan (butce_doldurucu hesapla --T 52.42 --genislik 1 --batch 512 --tta 2 --veri cifar100)."""
    return BD.epoch_doldur(T94, tablo, 1.0, 512, 2, N_EG, N_DEG, veri=VERI)


def kollar(tablo):
    """varyant → kol tanımı (hipotez, hyp, varyant dosyası, batch, epoch, beklenen zamanlanan sn, adım, etiket)."""
    d = h09_doldur(tablo)
    K = {}

    def ekle(ad, hip, hyp, B, E, etiket, vdosya=None, ebeveyn=EBEVEYN):
        z, adim = zamanlanan_sn(tablo, B, E)
        K[ad] = {"hipotez": hip, "hyp": hyp, "varyant_dosya": vdosya, "B": B, "E": float(E), "zamanlanan_sn": z,
                 "adim": adim, "etiket": etiket, "ebeveyn": ebeveyn}
    ekle(EBEVEYN, None, None, 1024, 9.9, "K4 ebeveyni B0_ab94 (airbench94 naif port, CIFAR-100 val, --norm kaynak; K3 k3-b0 satırı "
         "+ --isinma-birak)", ebeveyn=None)
    for ad, E in H03_EPOCH:
        ekle(ad, "H03", {"opt": {"train_epochs": E}}, 1024, E,
             f"H03 epoch bütçesi: train_epochs 9.9 -> {E:g} (ebeveynin {E / 9.9:g} katı); başka her şey B0_ab94")
    ekle(H09, "H09", {"opt": {"batch_size": 512, "train_epochs": d["epoch"]}}, 512, d["epoch"],
         f"H09 batch 1024 -> 512, epoch ortak doldurucudan T_94={T94:g} s: E={d['epoch']:.6f} ({d['adim_toplam']} adım)")
    ekle(H09_ABL, "H09", {"opt": {"batch_size": 512, "train_epochs": H09_ABL_EPOCH}}, 512, H09_ABL_EPOCH,
         "H09 koşullu ablasyon: batch 512 @ 9.9 epoch (sabit-süre kolu DEĞİL; adım sayısı mı örnek-başı hız mı ayrıştırması)")
    for ad, m in H05_M:
        ekle(ad, "H05", {"opt": {"head_lr_mult": m}}, 1024, 9.9,
             f"H05 head lr çarpanı m={m:g} (yalnız net[7].weight ayrı grup: lr·m, wd/(m·lr)); başka her şey B0_ab94",
             vdosya=H05_VARYANT)
    return K, d


def k4_satir(K, ad, seed, asama, rol, py=PY_VARSAYILAN, ad_ek="", tur="K4-tur1"):
    k = K[ad]
    kur = K3.mekanik_kural(3 * (N_EG // k["B"]), {"val_acc": 0.05})      # B0 satırıyla aynı (b512: 3×87=261 adım)
    komut = K3.rk_komut(py, "airbench94", VERI, BOLUM, seed, False, varyant=k["varyant_dosya"], hyp=k["hyp"],
                        norm="kaynak", birak=True)
    j = K3.satir(ad + ad_ek, seed, f"{k['etiket']} [{rol}]", asama, ZAMAN_DK, kur, komut,
                 tur=tur, k4_rol=rol, beklenen_egitim_sn=round(k["zamanlanan_sn"], 3), adim_beklenen=k["adim"])
    j["hipotez"], j["ebeveyn"] = k["hipotez"], k["ebeveyn"]
    return j


def serpistir(kollar_, seedler):
    """Seed-ana sıra; seed içinde kollar seed indeksine göre döndürülür (her kol her konuma eşit sıklıkta; k3-b0 deseni)."""
    out = []
    for i, s in enumerate(seedler):
        r = i % len(kollar_)
        out += [(ad, s) for ad in kollar_[r:] + kollar_[:r]]
    return out


TARAMA_KOLLARI = (EBEVEYN, H09) + tuple(a for a, _ in H05_M)
DOGRULAMA_KOLLARI = (EBEVEYN, H09) + tuple(a for a, _ in H03_EPOCH)


def q_tur1(tablo, py=PY_VARSAYILAN):
    K, _ = kollar(tablo)
    out = [k4_satir(K, H09, DUMAN, 1, "duman", py, "_duman"), k4_satir(K, "H05_hl10", DUMAN, 1, "duman", py, "_duman")]
    out.append(k4_satir(K, "H03_ep3x", DUMAN, 2, "duman", py, "_duman"))
    out += [k4_satir(K, a, s, 3, "onucus", py) for a, s in serpistir((EBEVEYN, H09, "H05_hl10"), ONUCUS)]
    out += [k4_satir(K, a, s, 4, "onucus", py) for a, s in serpistir(("H03_ep2x", "H03_ep3x"), ONUCUS)]
    out += [k4_satir(K, a, s, 5, "ebeveyn" if a == EBEVEYN else "tarama", py) for a, s in serpistir(TARAMA_KOLLARI, TARAMA)]
    out += [k4_satir(K, a, s, 5, "ebeveyn" if a == EBEVEYN else "dogrulama", py) for a, s in serpistir(DOGRULAMA_KOLLARI, DOGRULAMA)]
    return out


def q_dogrulama(tablo, h05_m=None, h09_ablasyon=False, py=PY_VARSAYILAN):
    K, _ = kollar(tablo)
    arms = []
    if h05_m is not None:
        ad = h05_ad(h05_m)
        arms.append(ad)
    if h09_ablasyon:
        arms.append(H09_ABL)
    if not arms:
        raise K3.Ret("doğrulama kuyruğu boş: --h05-m verilmedi (tarama ÖLDÜR) ve --h09-ablasyon hayir → kuyruk YAZILMAZ")
    out = []
    if h09_ablasyon:
        out.append(k4_satir(K, H09_ABL, DUMAN, 1, "duman", py, "_duman"))
    out += [k4_satir(K, a, s, 3, "dogrulama" if a.startswith("H05") else "ablasyon", py) for a, s in serpistir(tuple(arms), DOGRULAMA)]
    return out


def h05_ad(m):
    for ad, mm in H05_M:
        if abs(float(m) - mm) < 1e-12:
            return ad
    raise K3.Ret(f"--h05-m {m}: kart seviyesi değil ({[mm for _, mm in H05_M]})")


# ───────────────────────── beklenti (ÖN-KAYIT; koşumdan ÖNCE) ─────────────────────────
_SONLU = {"tur": "sonlu", "kaynak": "mekanik: metrik sonlu olmalı (NaN/Inf = ıraksama/hata; H05 m=10 nan_kes)"}
_FARKLI = {"tur": "farkli_seedler_farkli", "kaynak": "R5: seed bağlı (rakip_kos tohumlar) → farklı seed farklı sonuç; aynıysa seed bağlanmamış"}
_KOLLAR = {"tur": "kollar_farkli", "kaynak": "P (M8): kart değişikliği devreye girmiş mi — aynı seed'de ebeveynle/kardeş kolla bit-bit aynı "
                                             "val_acc = değişiklik uygulanmamış (plasebo kol; ör. H05 varyant yolu ya da hyp-json yutulmuş)"}
_C100_ALT = {"tur": "aralik", "alt": 0.05, "ust": 1.0,
             "kaynak": "mekanik alt sınır: CIFAR-100 şans 1/100 = 0.01 + pay (K3-PLAN §2; k3-b0.beklenti ile aynı)"}
_C100_TAVAN = {"tur": "aralik", "alt": 0.0, "ust": 0.816,
               "kaynak": "TAVAN (neredeyse kesin hata, K3-PLAN §2): kısa bütçede val_acc ≥ 0.816 görülmemiş — WRN-28-10 200 ep CIFAR-100 "
                         "81.2–81.6%; airbench96 AYARSIZ 79.27% (Jordan 2024 Tablo 5) → İHLAL = sızıntı / val–train karışması / yanlış metrik"}
_INCELE = {"tur": "aralik", "alt": 0.0, "ust": 0.793,
           "kaynak": "İNCELE (ON-KAYIT-TASLAK §7: ön-uçuş otomatik kapısı 'tavan 0.793 → İNCELE'; H03/H05/H09 kartları 'herhangi bir seviyede "
                     "val_acc ≥ 0.793 → İNCELE'): airbench96 AYARSIZ CIFAR-100 79.27% (Jordan 2024 Tablo 5, 40 ep, daha geniş/derin) — "
                     "9.9–29.7 epoch w1 bunu geçmemeli; geçerse kuyruk durur, sızıntı/split/metrik soruşturması"}
_SURE_MEK = {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": 1, "ust": 600,
             "kaynak": "mekanik: CUDA-event süresi pozitif ve asılma bekçisi içinde (en uzun satır H03 3× ≈ 156.5 s beklenir)"}
_SURE_T94 = {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": round((1 - TOL) * T94, 3), "ust": round((1 + TOL) * T94, 3),
             "kaynak": "H09 kartı: 'Duman/ön-uçuşta süre ±%5 dışı → DUR (kalibrasyon), kart kapanmaz'; Φ_T ±%5 (butce_doldurucu.TOLERANS, "
                       "ön kayıt); T_94 = 52.42 s (K3 B0_ab94 medyanı). Bu aşamadaki BÜTÜN kollar T_94 sınıfında: B0 (tanım), H09 "
                       "(doldurucu 52.46 s), H05 ('egitim_sure_sn değişmemeli', kart). Kural HER koşuma uygulanır (medyandan sıkı; "
                       "termal askı da durdurur — bilerek)"}
_B0_CIPA = {"tur": "aralik", "varyant": EBEVEYN, "alt": round(B0_K3_ORT - B0_BANT, 4), "ust": round(B0_K3_ORT + B0_BANT, 4),
            "kaynak": "ÇIPA: K3 B0_ab94 CIFAR-100 val 0.6948 ± 0.0019 (n=5, k3-b0, orkestrasyon_durumu 2026-10-18 23:27); havuzlanmış "
                      "σ_run 0.355 pp (hata-analizi §5) → 2-seed ortalaması için SE ≈ 0.26 pp, bant ±1.0 pp ≈ ±4·SE (k3-rep94 SARI bandı "
                      "gibi 4σ). --isinma-birak doğruluğu değiştirmez (K3-KAL-TESHIS T01; B0_ab95v2 4/5 seed bit-aynı)"}


def _min(n, neden="mekanik: aşamadaki satır sayısı kadar başarılı koşum"):
    return {"tur": "min_kosum", "n": n, "kaynak": neden}


def _yon(v, en_az_kart, kaynak):
    en_az = round(en_az_kart - GURULTU_2SEED, 4)
    return {"tur": "yon_vs", "varyant": v, "referans": EBEVEYN, "beklenen": "+", "en_az": en_az,
            "kaynak": f"E (M8): {kaynak}; en_az = kartın alt ucu {en_az_kart:+.4f} − 2·SE(n=2) {GURULTU_2SEED} (σ_d 0.50 pp, hata-analizi §5) "
                      f"= {en_az:+.4f} — gürültü payı, ters yön (ebeveynden açıkça kötü) durdurur"}


def _tavan(v, en_cok, kaynak):
    return {"tur": "tavan", "varyant": v, "referans": EBEVEYN, "en_cok": en_cok, "kaynak": kaynak}


_T_H09 = "H09 kartı 'görülmemiş kadar iyi': Δ ≥ +6.0 pp (KAL2 w1 e3 b512 +3.01 pp × 2; e9.9'da etkinin e3'ten büyük olması beklenmez) → İNCELE"
_T_H05 = "H05 kartı 'görülmemiş kadar iyi': Δ ≥ +2.0 pp (kütüphane A1 tipik üst sınırı 1.0 pp × 2) → İNCELE"
_T_H03 = ("H03 kartı 'görülmemiş kadar iyi': Δ(2× vs 1×) ≥ +10 pp (Arazo 2021 T6 +6.68'in 1.5 katı) → İNCELE")


def sure_denetimi(K, d):
    """Varyant başına beklenen zamanlanan süre + ±%5 bant + seviye (kartlardan). beklenti_kontrol medyan kuralı içermediği için bu
    blok `sure-denetle` alt komutunun ön-kayıtlı girdisidir; aşama kapılarında yalnız a1/a3 (T_94 sınıfı, HER koşum) otomatik."""
    out = {}
    for ad, k in K.items():
        hedef = T94 if ad in (EBEVEYN, H09) or ad.startswith(("H05", "H08", "H02", "H06")) else k["zamanlanan_sn"]
        seviye = ("DUR (H09 kartı: kalibrasyon, kart kararı ertelenir; tam koşumda medyan dışı → İNCELE-süre)" if ad == H09 else
                  "UYARI (H03 kartı: kalibrasyon uyarısı, Φ_T denetimi)" if ad.startswith("H03") else
                  "UYARI (H05b kartı: süre değişmemeli, ±%5)" if ad.startswith("H05b") else
                  "UYARI (H05 kartı: süre değişmemeli)" if ad.startswith("H05") else
                  "UYARI (H08/H02 kartı: egitim_sure_sn değişmemeli)" if ad.startswith(("H08", "H02")) else
                  "UYARI (ablasyon sabit-süre kolu değil; kalibrasyon bilgisi)" if ad == H09_ABL else
                  "UYARI (ebeveyn tanım gereği T_94)")
        out[ad] = {"beklenen_sn": round(hedef, 3), "kalibrasyon_ongorusu_sn": round(k["zamanlanan_sn"], 3), "adim": k["adim"],
                   "alt": round((1 - TOL) * hedef, 3), "ust": round((1 + TOL) * hedef, 3), "seviye": seviye}
    return {"kural": "varyant başına MEDYAN egitim_sure_sn (yalnız sure_gecerli=1) ∈ beklenen·[0.95, 1.05] (butce_doldurucu.gecerlilik)",
            "komut": f'"$PY" scripts/k4_kuyruk_uret.py sure-denetle --kuyruk <ad> [--asama k]',
            "kalibrasyon": "sonuclar/kalibrasyon/butce_kalibrasyon.json (KAL2; bağıl RMS %0.57)",
            "h09_hesapla": {"epoch": d["epoch"], "adim_toplam": d["adim_toplam"], "beklenen_sure_sn": d["beklenen_sure_sn"],
                            "kart_elle_epoch": H09_KART_E},
            "varyant": out}


def beklenti_tur1(tablo):
    K, d = kollar(tablo)
    S = lambda r: dict(r)  # noqa: E731
    mek = [S(_SONLU), S(_C100_ALT), S(_C100_TAVAN), S(_INCELE)]
    n5 = len(TARAMA_KOLLARI) * len(TARAMA) + len(DOGRULAMA_KOLLARI) * len(DOGRULAMA)
    return {
        "_aciklama": "ÖN-KAYIT (2026-10-19, deney-yürütücü, K4 tur 1; kullanıcı onayı TUR1-ONAY 2026-10-19 12:03). Koşumdan ÖNCE yazıldı, "
                     "sonra DEĞİŞTİRİLMEZ. Kurallar kartlardan (H03/H09/H05; H03b/H07b yalnız analiz) türetildi. Aşamalar 1→5; süre "
                     "kuralları beklenti_kontrol'ün ikincil_aralik'ı varyant süzmediği için T_94-sınıfı (a1, a3) ve H03 (a2, a4) "
                     "aşamalarına ayrıldı. Son aşama (a5) kapısını kuyruk KOŞMAZ → şef: beklenti_kontrol --asama 5 + sure-denetle + "
                     "h05-sec. 0.793 İNCELE bu kuyrukta kapı kuralıdır (ON-KAYIT §7) — K3'te (k3-b0) yalnız `_incele` notuydu.",
        "metrik": "val_acc", "yon": "max",
        "_sure_denetimi": sure_denetimi(K, d),
        "asama": {
            "1": {"aciklama": "DUMAN T_94-sınıfı (s900; analize girmez): H09_b512_T94_duman (batch 512 + doldurucu epoch yolu, süre ±%5), "
                              "H05_hl10_duman (varyant dosyası yolu, en riskli m=10: NaN/patlama)",
                  "kurallar": mek + [S(_SURE_T94), _min(2)]},
            "2": {"aciklama": "DUMAN H03 3× (s900; analize girmez): en uzun satır (≈156.5 s + ek yük), termal/askı; süre ±%5 yalnız UYARI "
                              "(_sure_denetimi) — kart: kalibrasyon uyarısı",
                  "kurallar": mek + [S(_SURE_MEK), _min(1)]},
            "3": {"aciklama": "ÖN-UÇUŞ T_94-sınıfı (seed 900, 901; N_dev dışı): B0_ab94, H09_b512_T94, H05_hl10 — P: çökme yok, sonlu, "
                              "ebeveynden farklı; E: H09 beklenen yönde (gürültü payıyla), tavanlar; ebeveyn K3 çıpasında; süre ±%5",
                  "kurallar": mek + [S(_FARKLI), S(_KOLLAR), S(_B0_CIPA), S(_SURE_T94),
                                     _yon(H09, 0.003, "H09 kartı Δ ∈ [+0.3, +3.6] pp, birincil öngörü TUT"),
                                     _tavan(H09, 0.06, _T_H09), _tavan("H05_hl10", 0.02, _T_H05), _min(6)]},
            "4": {"aciklama": "ÖN-UÇUŞ H03 (seed 900, 901; N_dev dışı): H03_ep2x (karar seviyesi), H03_ep3x (en uzun). Ebeveyn bu aşamada "
                              "yeniden koşulmaz → yön ve tavan K3 B0_ab94 çıpasına (0.6948) göre mutlak aralık",
                  "kurallar": mek + [S(_FARKLI), S(_KOLLAR), S(_SURE_MEK),
                                     {"tur": "aralik", "varyant": "H03_ep2x", "alt": round(B0_K3_ORT + 0.0064 - GURULTU_2SEED, 4),
                                      "ust": round(B0_K3_ORT + 0.10, 4),
                                      "kaynak": f"E (M8) + tavan, K3 çıpasına göre: alt = 0.6948 + 0.64 pp (H03 kartı Δ_2× alt ucu, airbench "
                                                f"Tablo 4) − 2·SE {GURULTU_2SEED}; ust = 0.6948 + 10 pp ({_T_H03})"},
                                     {"tur": "aralik", "varyant": "H03_ep3x", "alt": round(B0_K3_ORT + 0.0064 - GURULTU_2SEED, 4), "ust": 1.0,
                                      "kaynak": "E (M8), K3 çıpasına göre: 3× ≥ 2×'in alt ucu (0.6948 + 0.64 pp − 2·SE); üst sınır genel "
                                                "İNCELE 0.793 (H03 kartında 3× için ayrı Δ tavanı yok)"},
                                     _min(4)]},
            "5": {"aciklama": f"TAM ({n5} satır; N_dev'e girer): tarama 100–104 × (B0, H09, H05 ×5); doğrulama 200–214 × (B0, H09, H03 ×5). "
                              "Kapı kuyrukta koşmaz (son aşama); şef elle. Tavanlar 'görülmemiş' (İNCELE) eşikleri; karar tahlilcinin "
                              "(eşleştirilmiş t, kartların öldürme kuralları)",
                  "kurallar": mek + [S(_FARKLI), S(_KOLLAR), S(_SURE_MEK),
                                     dict(_B0_CIPA, kaynak=_B0_CIPA["kaynak"] + " (n=20'de aynı bant: kaba çıpa, karar değil)"),
                                     _tavan(H09, 0.06, _T_H09), _tavan("H03_ep2x", 0.10, _T_H03)]
                  + [_tavan(a, 0.02, _T_H05 + " (tarama 5 seed vs ebeveynin 20 seed ortalaması; kaba)") for a, _ in H05_M]
                  + [_min(n5, "kartlar: H03 5×15, H09 20, H05 tarama 5×5, ebeveyn 20")]},
        },
    }


def beklenti_dogrulama(tablo, h05_m, h09_ablasyon):
    K, d = kollar(tablo)
    arms = ([h05_ad(h05_m)] if h05_m is not None else []) + ([H09_ABL] if h09_ablasyon else [])
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    n = len(arms) * len(DOGRULAMA)
    a = {}
    if h09_ablasyon:
        a["1"] = {"aciklama": "DUMAN H09_b512_ep9p9_duman (s900; yeni konfig b512 @ 9.9 ep, beklenen 49.0 s)",
                  "kurallar": mek + [dict(_SURE_MEK), _min(1)]}
    a["3"] = {"aciklama": f"TAM ({n} satır, seed 200–214; N_dev'e girer): {', '.join(arms)}. Ebeveyn B0_ab94 200–214 k4-tur1'de. "
                          "Kapı kuyrukta koşmaz (son aşama); şef elle",
              "kurallar": mek + [dict(_FARKLI), dict(_SURE_MEK)] + ([dict(_KOLLAR)] if len(arms) > 1 else [])
              + [_min(n, "H05 doğrulama 15 (kart) + H09 koşullu ablasyon 15 (kart, yalnız TUT ise)")]}
    sd = sure_denetimi({k: v for k, v in K.items() if k in arms}, d)
    return {"_aciklama": f"ÖN-KAYIT (deney-yürütücü üreticisi, K4 tur 1 doğrulama; üretim anı koşumdan ÖNCE): H05 m="
                         f"{h05_m if h05_m is not None else 'YOK (tarama ÖLDÜR)'} (seçim: h05-sec, kart kuralı), H09 ablasyonu="
                         f"{'EVET (H09 TUT)' if h09_ablasyon else 'HAYIR'}. H05 seviyesi taramada 5 seed koştu → ayrı ön-uçuş yok.",
            "metrik": "val_acc", "yon": "max", "_sure_denetimi": sd, "asama": a}


# ───────────────────────── yazım ─────────────────────────
def _plan(ad, satirlar, beklenti, cikti_dir, uzerine_yaz):
    cikti_dir = Path(cikti_dir)
    kdir = cikti_dir.parent / "runs" / "kuyruklar"
    metin = K3.jsonl_metni(satirlar)
    yol, by = cikti_dir / f"{ad}.jsonl", cikti_dir / f"{ad}.beklenti.json"
    plan, red, durum = [], [], "yeni"
    if yol.exists():
        if yol.read_text(encoding="utf-8") == metin:
            durum = "degismedi"
        elif (kdir / f"{ad}.baslat.json").exists():
            red.append(f"{ad}: kuyruk BAŞLATILMIŞ ve içerik farklı — ezilmez; yeni ad ver")
        elif not uzerine_yaz:
            red.append(f"{ad}: {yol} var ve içerik farklı (--uzerine-yaz ile ezilir)")
        else:
            durum = "uzerine_yazildi"
    if durum != "degismedi":
        plan.append((yol, metin))
    if by.exists():
        try:
            eski = json.loads(by.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            eski = None
        bdurum = "degismedi" if eski == beklenti else "FARKLI"
        if bdurum == "FARKLI":
            red.append(f"{ad}: beklenti {by} var ve üretilenden FARKLI — beklenti DEĞİŞTİRİLMEZ (elle incele)")
    else:
        bdurum = "yeni"
        plan.append((by, json.dumps(beklenti, ensure_ascii=False, indent=2) + "\n"))
    return plan, red, durum, bdurum, hashlib.sha256(metin.encode("utf-8")).hexdigest()


def satir_epoch(j):
    """Satırın train_epochs'u (hyp-json'da yoksa ebeveyn 9.9)."""
    k = j["komut"]
    hyp = json.loads(k[k.index("--hyp-json") + 1]) if "--hyp-json" in k else {}
    return float(hyp.get("opt", {}).get("train_epochs", 9.9))


def ozet(ad, satirlar, durum, bdurum, sha):
    asa = {}
    for j in satirlar:
        E = satir_epoch(j)
        a = asa.setdefault(str(j["asama"]), {"satir": 0, "zamanlanan_sn": 0.0, "duvar_sn": 0.0, "n_dev": 0})
        a["satir"] += 1
        a["zamanlanan_sn"] += j["beklenen_egitim_sn"]
        a["duvar_sn"] += j["beklenen_egitim_sn"] + j.get("ek_yuk_tahmin_sn", ek_yuk_sn(E))
        a["n_dev"] += int(int(j["seed"]) not in ONUCUS)
    v = {}
    for j in satirlar:
        x = v.setdefault(j["varyant"], {"n": 0, "seedler": []})
        x["n"] += 1
        x["seedler"].append(int(j["seed"]))
    return {"satir": len(satirlar), "durum": durum, "beklenti_durum": bdurum, "sha256": sha,
            "asama": {k: {"satir": x["satir"], "n_dev": x["n_dev"], "zamanlanan_sa": round(x["zamanlanan_sn"] / 3600, 3),
                          "duvar_gpu_sa": round(x["duvar_sn"] / 3600, 3)} for k, x in sorted(asa.items())},
            "n_dev": sum(x["n_dev"] for x in asa.values()),
            "duvar_gpu_sa": round(sum(x["duvar_sn"] for x in asa.values()) / 3600, 3),
            "varyant": {k: {"n": x["n"], "seedler": sorted(x["seedler"])} for k, x in v.items()}}


def uret(cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON):
    tablo = tablo_yukle(kalibrasyon)
    satirlar = q_tur1(tablo, py)
    plan, red, durum, bdurum, sha = _plan(AD, satirlar, beklenti_tur1(tablo), cikti_dir, uzerine_yaz)
    if red:
        raise K3.Ret("; ".join(red))
    d = h09_doldur(tablo)
    oz = {"uretim": datetime.now().isoformat(timespec="seconds"), "betik": "scripts/k4_kuyruk_uret.py", "kalibrasyon_sha256": tablo.sha256(),
          "h09_hesapla": {k: d[k] for k in ("epoch", "adim_toplam", "beklenen_sure_sn")}, "h09_kart_elle_epoch": H09_KART_E,
          "ek_yuk_modeli": "o(E) = 30 + 0.75·E sn (SIRALAMA §1)", "kuyruklar": {AD: ozet(AD, satirlar, durum, bdurum, sha)}}
    if not kuru:
        for yol, metin in plan:
            K3.atomik_yaz(yol, metin)
        K3.atomik_yaz(Path(cikti_dir) / "k4_uretim_ozeti.json", json.dumps(oz, ensure_ascii=False, indent=2) + "\n")
    return oz


def dogrulama(h05_m, h09_ablasyon, cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON,
              ad=AD_DOG):
    tablo = tablo_yukle(kalibrasyon)
    satirlar = q_dogrulama(tablo, h05_m, h09_ablasyon, py)
    plan, red, durum, bdurum, sha = _plan(ad, satirlar, beklenti_dogrulama(tablo, h05_m, h09_ablasyon), cikti_dir, uzerine_yaz)
    if red:
        raise K3.Ret("; ".join(red))
    oz = {"uretim": datetime.now().isoformat(timespec="seconds"), "h05_m": h05_m, "h09_ablasyon": h09_ablasyon,
          "kuyruklar": {ad: ozet(ad, satirlar, durum, bdurum, sha)}}
    if not kuru:
        for yol, metin in plan:
            K3.atomik_yaz(yol, metin)
    return oz


# ───────────────────────── yardımcılar (salt-okunur runs/) ─────────────────────────
def kosumlari_oku(kok, kuyruk, asama=None):
    out = []
    for d in sorted((Path(kok) / "runs").glob("*/")):
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            j = json.loads((d / ".done").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if c.get("kuyruk") != kuyruk or (asama is not None and int(c.get("asama", 3)) != int(asama)):
            continue
        if j.get("rc") != 0:
            continue
        m = j.get("metrics") or {}
        if any(str(k).startswith("test_") for k in m):
            raise K3.Ret(f"{d.name}: test_* metriği — K4'te YASAK (test kilidi)")
        out.append({"run": d.name, "varyant": c.get("varyant"), "seed": int(c.get("seed")), "m": m})
    return out


def h05_sec(kok=WS, kuyruk=AD):
    """Kart kuralı (mekanik): tarama seed 100–104, Δ̄_ℓ = ort_s(H05_ℓ,s − B0_ab94,s); max_ℓ Δ̄_ℓ ≤ 0 → ÖLDÜR; aksi argmax ℓ."""
    K = kosumlari_oku(kok, kuyruk, 5)
    acc = {}
    for k in K:
        if k["seed"] in TARAMA:
            acc.setdefault(k["varyant"], {})[k["seed"]] = float(k["m"]["val_acc"])
    b0 = acc.get(EBEVEYN, {})
    sat, eksik = [], []
    for ad, m in H05_M:
        ss = acc.get(ad, {})
        ort = sorted(set(ss) & set(b0))
        if len(ort) < len(TARAMA):
            eksik.append(f"{ad}: {len(ort)}/{len(TARAMA)} eşli seed")
        if ort:
            sat.append((ad, m, mean(ss[s] - b0[s] for s in ort), len(ort)))
    if eksik:
        return {"karar": "EKSİK", "eksik": eksik, "seviyeler": sat}
    en = max(sat, key=lambda x: x[2])
    return {"karar": "ÖLDÜR (tarama max Δ̄ ≤ 0 → head lr aktarılıyor)" if en[2] <= 0 else f"DOĞRULAMA m={en[1]:g} ({en[0]})",
            "m": None if en[2] <= 0 else en[1], "seviyeler": sat, "max": en}


def sure_denetle(kok=WS, kuyruk=AD, asama=None):
    by = Path(kok) / "kuyruk" / f"{kuyruk}.beklenti.json"
    sd = json.loads(by.read_text(encoding="utf-8"))["_sure_denetimi"]["varyant"]
    gr = {}
    for k in kosumlari_oku(kok, kuyruk, asama):
        if k["m"].get("sure_gecerli") == 1:
            gr.setdefault(k["varyant"], []).append(float(k["m"]["egitim_sure_sn"]))
    out = {}
    for v, s in sorted(gr.items()):
        taban = v[:-len("_duman")] if v.endswith("_duman") else v
        if taban not in sd:
            continue
        g = BD.gecerlilik(s, sd[taban]["beklenen_sn"])
        out[v] = dict(g, beklenen_sn=sd[taban]["beklenen_sn"], seviye=sd[taban]["seviye"])
    return out


# ═════════════════════════ K4 TUR 2 (H05b, H08, H02) — hipotezler/TUR2-PLAN.md ═════════════════════════
# Kuyruklar: k4-tur2-duman (a1, 3 satır, tek aşama → kapı ŞEF elle) → k4-tur2 (a2 ön-uçuş + sürüklenme 8 satır, a3 tarama 65 satır)
# → seçim (h05b-sec / h08-sec / h02-sec) → k4-tur2-dogrulama (a3, seçilen seviyeler × 200–214).
# Duman AYRI kuyruk: H05b/H08 kartları "duman/tarama ıraksaması → o seviye düşer, kuyruk DURMAZ" der; kademeli kapı rc≠0'ı her zaman
# İHLAL saydığı için ıraksama aynı kuyrukta durdururdu ve ön-uçuş seviyesi (m=80 düşerse en yüksek kalan) duman sonucuna bağlıdır.
AD2_DUMAN, AD2, AD2_DOG = "k4-tur2-duman", "k4-tur2", "k4-tur2-dogrulama"
H05B_M = (("H05b_hl20", 20.0), ("H05b_hl40", 40.0), ("H05b_hl80", 80.0))
H08_LR = (("H08_lr0p5x", 5.75), ("H08_lr0p71x", 8.13), ("H08_lr1p41x", 16.26), ("H08_lr2x", 23.0))
H02_LS = (("H02_ls0p00", 0.0), ("H02_ls0p05", 0.05), ("H02_ls0p10", 0.1), ("H02_ls0p30", 0.3), ("H02_ls0p50", 0.5), ("H02_ls0p714", 0.714))
TUR2_KART = {  # kart → (seviyeler, hyp anahtarı, karşı kol, ıraksamada seviye düşer mi (kart), tavan pp, duman seviyesi)
    "H05b": (H05B_M, "head_lr_mult", "H05_hl10", True, 0.020, "H05b_hl80"),
    "H08": (H08_LR, "lr", EBEVEYN, True, 0.020, "H08_lr2x"),
    "H02": (H02_LS, "label_smoothing", EBEVEYN, False, 0.012, "H02_ls0p714"),
}
# Karşı kol değerleri (tur 1, runs/; kartlar/TUR2-PLAN bunlara atıf yapar). Test bunları runs/ ile karşılaştırır.
TUR1_ONUCUS = {EBEVEYN: (0.6920, 0.6960), "H05_hl10": (0.7210, 0.7176)}          # k4-tur1 a3, seed 900/901 (TUR2-PLAN §2; H05b kartı)
TUR1_TARAMA_ORT = {EBEVEYN: 0.69664, "H05_hl10": 0.71980}                         # k4-tur1-v2 a5, seed 100–104 ortalaması
SURUKLENME = {EBEVEYN: 0.6920, "H05_hl10": 0.7210}                                # s900 tekrarı referansı (H05b/H08 kartı; tur 1 k4-tur1 a3)
SURUKLENME_KART_TOL = 0.006                                                       # kartlarda/TUR2-PLAN'da yazılı ilk bant
SURUKLENME_TOL = 0.015                                                            # ŞEF REVİZYONU (2026-10-19 22:2x, koşum öncesi): VARSAYILAN
SURUKLENME_REVIZYON = (" | ŞEF REVİZYONU (koşum öncesi, 2026-10-19 22:2x): bant ±0.006 → ±0.015. Gerekçe: aynı seed GPU tekrarı tur 1'de "
                       "0.5 pp oynadı (B0 s900 0.6920→0.6872; H05_hl10 s900 0.7210→0.7156; cudnn.benchmark nondeterminizmi) → tek-koşum "
                       "fark sd ≈ √2·0.355 = 0.50 pp; ±0.006 ≈%23 yanlış durdurma/kontrol. ±1.5 pp ≈ 3σ: gerçek sürüklenme/kod hatasını "
                       "yakalar, gürültüde durmaz.")


def surukleme_kurali(v, r, kaynak_on="TUR2-PLAN §2 a2'; H05b kartı bütçe satırı, H08 kartı tur 2 notu 5", tol=SURUKLENME_TOL):
    """s900 sürüklenme tekrarı aralığı. Kaynak metni korunur (kart bandı ±0.006 + şef revizyonu ±0.015 gerekçesi)."""
    return {"tur": "aralik", "varyant": f"{v}_surukleme", "alt": round(r - tol, 4), "ust": round(r + tol, 4),
            "kaynak": f"SÜRÜKLENME ({kaynak_on}): {v} s900 tekrarı |acc − {r}| ≤ {SURUKLENME_KART_TOL} "
                      f"(≈2σ_run; tur 1 karşı kolları ile eşleştirme geçerli mi). Aşılırsa DUR + şef teşhisi. NOT: aynı-seed GPU tekrarları "
                      f"k4-tur1→v2'de B0 0.6920→0.6872, H05_hl10 0.7210→0.7156 verdi (nondeterminizm ≈0.5 pp) → yanlış alarm riski var"
                      + (SURUKLENME_REVIZYON if abs(tol - SURUKLENME_KART_TOL) > 1e-12 else "")}
H05B_VAL_TAVAN = 0.740                                                            # H05b kartı: herhangi bir koşumda val_acc ≥ 0.740 → İNCELE
DUMAN_SEVIYELERI = tuple(v[5] for v in TUR2_KART.values())


def kart_of(ad):
    taban = ad.replace("_duman", "").replace("_surukleme", "")
    for k, v in TUR2_KART.items():
        if taban in dict(v[0]):
            return k
    return None


def kollar2(tablo):
    K, d = kollar(tablo)
    for kart, (sev, anahtar, karsi, _, _, _) in TUR2_KART.items():
        for ad, x in sev:
            z, adim = zamanlanan_sn(tablo, 1024, 9.9)
            K[ad] = {"hipotez": kart, "hyp": {"opt": {anahtar: x}}, "varyant_dosya": H05_VARYANT if kart == "H05b" else None,
                     "B": 1024, "E": 9.9, "zamanlanan_sn": z, "adim": adim, "ebeveyn": karsi,
                     "etiket": f"{kart}: {anahtar} = {x:g} (ebeveyn {karsi}); başka her şey ebeveynle aynı"}
    return K, d


def _seviyeler(kart, dus=()):
    return tuple(a for a, _ in TUR2_KART[kart][0] if a not in dus)


def _dus_dogrula(dus):
    for a in dus:
        k = kart_of(a)
        if k is None or not TUR2_KART[k][3]:
            raise K3.Ret(f"--dus {a}: yalnız ıraksamada seviye düşüren kartların (H05b, H08) seviyeleri düşürülebilir")
    for k in ("H05b", "H08"):
        if not _seviyeler(k, dus):
            raise K3.Ret(f"{k}: bütün seviyeler düştü → kart ÖLDÜR (tarama koşulmaz); kuyruk elle yeniden tasarlanmalı")


def q_tur2_duman(tablo, py=PY_VARSAYILAN):
    K, _ = kollar2(tablo)
    return [k4_satir(K, a, DUMAN, 1, "duman", py, "_duman", tur="K4-tur2") for a in DUMAN_SEVIYELERI]


def tur2_onucus_kollari(dus=()):
    """Ön-uçuş: her kartın en riskli KALAN seviyesi (H05b: en büyük m; H08: en büyük lr; H02: 0.714)."""
    return (_seviyeler("H05b", dus)[-1], _seviyeler("H08", dus)[-1], "H02_ls0p714")


def q_tur2(tablo, dus=(), py=PY_VARSAYILAN):
    _dus_dogrula(dus)
    K, _ = kollar2(tablo)
    kol = tur2_onucus_kollari(dus)
    out = [k4_satir(K, EBEVEYN, DUMAN, 2, "surukleme", py, "_surukleme", tur="K4-tur2"),
           k4_satir(K, "H05_hl10", DUMAN, 2, "surukleme", py, "_surukleme", tur="K4-tur2")]
    out += [k4_satir(K, a, s, 2, "onucus", py, tur="K4-tur2") for a, s in serpistir(kol, ONUCUS)]
    tarama = _seviyeler("H05b", dus) + _seviyeler("H08", dus) + _seviyeler("H02", dus)
    out += [k4_satir(K, a, s, 3, "tarama", py, tur="K4-tur2") for a, s in serpistir(tarama, TARAMA)]
    return out


def q_tur2_dogrulama(tablo, secim, py=PY_VARSAYILAN):
    """secim: {kart: seviye adı | None}. Karşı kollar mevcut (B0_ab94 k4-tur1-v2, H05_hl10 k4-tur1-dogrulama; 200–214)."""
    K, _ = kollar2(tablo)
    arms = []
    for kart, ad in secim.items():
        if ad is None:
            continue
        if kart_of(ad) != kart:
            raise K3.Ret(f"{kart}: {ad} bu kartın seviyesi değil ({[a for a, _ in TUR2_KART[kart][0]]})")
        arms.append(ad)
    if not arms:
        raise K3.Ret("tur 2 doğrulama kuyruğu boş (üç tarama da ÖLDÜR) → kuyruk YAZILMAZ")
    return [k4_satir(K, a, s, 3, "dogrulama", py, tur="K4-tur2") for a, s in serpistir(tuple(arms), DOGRULAMA)]


def seviye_ad(kart, deger):
    for ad, x in TUR2_KART[kart][0]:
        if abs(float(deger) - x) < 1e-9:
            return ad
    raise K3.Ret(f"{kart}: {deger} kart seviyesi değil ({[x for _, x in TUR2_KART[kart][0]]})")


_SURE_T94_T2 = dict(_SURE_T94, kaynak="H05b/H08/H02 kartları: egitim_sure_sn değişmemeli (yalnız head lr / lr / ε); TUR2-PLAN §2 süre "
                                      "bandı T_94 ±%5 HER koşum (butce_doldurucu.TOLERANS; T_94 = 52.42 s K3 medyanı); termal askı da durdurur")
_VAL_TAVAN_T2 = {"tur": "ikincil_aralik", "metrik": "val_acc", "alt": 0.0, "ust": H05B_VAL_TAVAN,
                 "kaynak": "H05b kartı 'görülmemiş': herhangi bir koşumda val_acc ≥ 0.740 (= 69.52 + 2.47 + 2.0; ≈ KAL2 w1.5 e9.9'un 2× "
                           "sürede ulaştığı 73.72) → İNCELE, DURDURUCU (ölçülmüş eğriden türetilmiş). Kural aşamadaki HER koşuma uygulanır: "
                           "H08/H02 için 0.740 kendi tavanlarının (B0 + 2.0 / + 1.2 pp) çok üstünde → onlar için ek kısıt değil"}


def _tavan_mutlak(ad, ref_ort, pp, kaynak):
    return {"tur": "aralik", "varyant": ad, "alt": 0.0, "ust": round(ref_ort + pp, 4), "kaynak": kaynak}


def _t2_tavan_kaynak(kart, ref_ad, ref_txt):
    return {"H05b": f"H05b kartı 'görülmemiş': D̄ ≥ +2.0 pp vs H05_hl10 ({ref_txt}) → İNCELE, DURDURUCU — eşik ölçülmüş H05 eğrisinden türetildi "
                    "(10→80 son eğim 0.43 pp/katlanma × 3 × 1.5 = 1.94 ≈ 2.0); tetiklenirse beklenti-ihlali.md 5 hipotezli denetim",
            "H08": f"H08 kartı 'görülmemiş': Δ ≥ +2.0 pp vs B0_ab94 ({ref_txt}) → İNCELE (kart eşiği DEĞİŞMEZ; kütüphane A1 × 2)",
            "H02": f"H02 kartı 'görülmemiş': Δ ≥ +1.2 pp vs B0_ab94 ({ref_txt}) → İNCELE (Müller 2019 +0.6 × 2)"}[kart]


def beklenti_tur2_duman(tablo):
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    return {"_aciklama": "ÖN-KAYIT (2026-10-19, deney-yürütücü, K4 tur 2 DUMAN; koşumdan ÖNCE). Tek aşama → kuyruk kapı koşmaz; şef: "
                         "beklenti_kontrol --kuyruk k4-tur2-duman --asama 1 + `k4_kuyruk_uret.py tur2` (duman sonucunu okur). IRAKSAMA (rc=95 "
                         "NaN/alt-sınır ya da val_acc < 0.02): H05b_hl80 / H08_lr2x → yalnız o seviye düşer (kartlar), tur2 üreticisi "
                         "düşeni dışarıda bırakır; H02 ıraksaması ve diğer her İHLAL (süre bandı, başka rc) → DUR + teşhis.",
            "metrik": "val_acc", "yon": "max",
            "asama": {"1": {"aciklama": "DUMAN s900: H05b_hl80 (m=80, NaN/ıraksama), H08_lr2x (lr 23.0, NaN), H02_ls0p714 (ε=0.714)",
                            "kurallar": mek + [dict(_SURE_T94_T2), _min(3)]}}}


def beklenti_tur2(tablo, dus=()):
    kol = tur2_onucus_kollari(dus)
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    ref_on = {k: round(sum(v) / 2, 4) for k, v in TUR1_ONUCUS.items()}
    on_tavan = []
    for ad in kol:
        kart = kart_of(ad)
        ref = TUR2_KART[kart][2]
        on_tavan.append(_tavan_mutlak(ad, ref_on[ref], TUR2_KART[kart][4], _t2_tavan_kaynak(
            kart, ref, f"tur 1 ön-uçuş s900/901 = {TUR1_ONUCUS[ref][0]}/{TUR1_ONUCUS[ref][1]}, ort {ref_on[ref]}; karşı kol yeniden koşulmaz")))
    sur = [surukleme_kurali(v, r) for v, r in SURUKLENME.items()]
    n3 = len(TARAMA) * sum(len(_seviyeler(k, dus)) for k in TUR2_KART)
    tar_tavan = []
    for kart in TUR2_KART:
        ref = TUR2_KART[kart][2]
        for ad in _seviyeler(kart, dus):
            tar_tavan.append(_tavan_mutlak(ad, TUR1_TARAMA_ORT[ref], TUR2_KART[kart][4], _t2_tavan_kaynak(
                kart, ref, f"tur 1 tarama 100–104 ort {TUR1_TARAMA_ORT[ref]} (k4-tur1-v2)")))
    return {
        "_aciklama": "ÖN-KAYIT (2026-10-19, deney-yürütücü, K4 tur 2; koşumdan ÖNCE, sonra DEĞİŞTİRİLMEZ). Kaynak: TUR2-PLAN.md §2, "
                     "kartlar H05b/H08/H02. Duman ayrı kuyrukta (k4-tur2-duman). Düşen seviyeler: "
                     + (", ".join(dus) if dus else "YOK") + ". Karşı kollar (B0_ab94, H05_hl10) YENİDEN KOŞULMAZ — tavanlar tur 1 "
                     "değerlerine göre mutlak aralık; yalnız s900 sürüklenme tekrarı (ayrı ad *_surukleme). Yön kuralı YOK (üç kart iki "
                     "yönlü). kollar_farkli ile çakışan (ebeveynle aynı olması beklenen) kontrol satırı YOK; sürüklenme satırları ebeveynin "
                     "kendisidir, kart kollarıyla aynı seed'de FARKLI olmaları beklenir (plasebo yakalayıcı). Son aşama (a3) kapısını "
                     "kuyruk koşmaz → şef: beklenti_kontrol --asama 3 + sure-denetle + h05b-sec/h08-sec/h02-sec. a3'te H05b/H08 ıraksaması "
                     "(rc=95) beklenen olası sonuçtur (seviye düşer; kart), kapı raporundaki rc≠0 satırı o durumda bulgu kaydıdır.",
        "metrik": "val_acc", "yon": "max",
        "_sure_denetimi": sure_denetimi({k: v for k, v in kollar2(tablo)[0].items() if kart_of(k) or k in (EBEVEYN, "H05_hl10")},
                                        h09_doldur(tablo)),
        "asama": {
            "2": {"aciklama": f"ÖN-UÇUŞ (900/901; N_dev dışı): {', '.join(kol)} + SÜRÜKLENME s900: B0_ab94_surukleme, H05_hl10_surukleme",
                  "kurallar": mek + [dict(_FARKLI), dict(_KOLLAR), dict(_SURE_T94_T2), dict(_VAL_TAVAN_T2)] + on_tavan + sur
                  + [_min(2 + 2 * len(kol))]},
            "3": {"aciklama": f"TARAMA ({n3} satır, seed 100–104; N_dev'e girer), seed-öncelikli serpiştirme. Kapı kuyrukta koşmaz",
                  "kurallar": mek + [dict(_FARKLI), dict(_KOLLAR), dict(_SURE_T94_T2), dict(_VAL_TAVAN_T2)] + tar_tavan
                  + [_min(n3, "kartlar: H05b 3×5, H08 4×5, H02 6×5 (düşen seviyeler hariç)")]},
        },
    }


def beklenti_tur2_dogrulama(tablo, arms):
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    n = len(arms) * len(DOGRULAMA)
    return {"_aciklama": f"ÖN-KAYIT (K4 tur 2 doğrulama; üretim anı koşumdan ÖNCE): {', '.join(arms)} × 200–214 (seçim: h05b-sec/h08-sec/"
                         "h02-sec, kart kuralı). Karşı kollar mevcut: B0_ab94 (k4-tur1-v2) ve H05_hl10 (k4-tur1-dogrulama) 200–214. "
                         "Seviyeler taramada 5 seed koştu → ayrı ön-uçuş yok (tur 1 deseni).",
            "metrik": "val_acc", "yon": "max",
            "_sure_denetimi": sure_denetimi({k: v for k, v in kollar2(tablo)[0].items() if k in arms}, h09_doldur(tablo)),
            "asama": {"3": {"aciklama": f"DOĞRULAMA ({n} satır; N_dev'e girer). Kapı kuyrukta koşmaz",
                            "kurallar": mek + [dict(_FARKLI), dict(_SURE_T94_T2)] + ([dict(_KOLLAR)] if len(arms) > 1 else [])
                            + [_min(n, "seçilen seviye × 15 (kartlar)")]}}}


def _yaz(ad, satirlar, bek, cikti_dir, uzerine_yaz, kuru, ek=None):
    plan, red, durum, bdurum, sha = _plan(ad, satirlar, bek, cikti_dir, uzerine_yaz)
    if red:
        raise K3.Ret("; ".join(red))
    oz = {"uretim": datetime.now().isoformat(timespec="seconds"), **(ek or {}), "kuyruklar": {ad: ozet(ad, satirlar, durum, bdurum, sha)}}
    if not kuru:
        for yol, metin in plan:
            K3.atomik_yaz(yol, metin)
    return oz


# ── koşum okuma (rc≠0 dahil; ıraksama sınıflaması) ──
def kosumlari_oku_tum(kok, kuyruk_sec):
    out = []
    for d in sorted((Path(kok) / "runs").glob("*/")):
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            j = json.loads((d / ".done").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not kuyruk_sec(str(c.get("kuyruk", ""))):
            continue
        m = j.get("metrics") or {}
        if any(str(k).startswith("test_") for k in m):
            raise K3.Ret(f"{d.name}: test_* metriği — K4'te YASAK (test kilidi)")
        neden = ""
        if (d / ".erken_durdurma.json").exists():
            try:
                neden = json.loads((d / ".erken_durdurma.json").read_text(encoding="utf-8")).get("neden", "")
            except (OSError, json.JSONDecodeError):
                neden = "?"
        out.append({"run": d.name, "kuyruk": c.get("kuyruk"), "asama": int(c.get("asama", 3)), "varyant": c.get("varyant"),
                    "seed": int(c.get("seed")), "rc": j.get("rc"), "m": m, "neden": neden})
    return out


def iraksadi_mi(k):
    """Kart tanımı: kayip NaN ya da val_acc < 0.02. kosum --kural: NaN/Inf ya da 129 adımdan sonra val_acc < 0.05 (öğrenmiyor) → rc=95."""
    if k["rc"] == 95 and ("NaN" in k["neden"] or "alt sınır" in k["neden"]):
        return True
    v = k["m"].get("val_acc")
    return k["rc"] == 0 and (not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0.02)


def duman_degerlendir(kok=WS, kuyruk=AD2_DUMAN):
    K = kosumlari_oku_tum(kok, lambda q: q == kuyruk)
    if not K:
        return None
    dus, hata, ok = [], [], []
    alt, ust = (1 - TOL) * T94, (1 + TOL) * T94
    for k in K:
        taban = k["varyant"].replace("_duman", "")
        kart = kart_of(taban)
        if iraksadi_mi(k):
            (dus if TUR2_KART[kart][3] else hata).append(taban if TUR2_KART[kart][3] else f"{taban}: ıraksadı (kartta seviye düşürme yok)")
        elif k["rc"] != 0:
            hata.append(f"{taban}: rc={k['rc']} {k['neden']}")
        elif not (alt <= float(k["m"].get("egitim_sure_sn", -1)) <= ust):
            hata.append(f"{taban}: egitim_sure_sn {k['m'].get('egitim_sure_sn')} T_94 ±%5 dışı → DUR (kalibrasyon/termal)")
        else:
            ok.append(taban)
    eksik = [a for a in DUMAN_SEVIYELERI if a not in dus + ok and not any(h.startswith(a) for h in hata)]
    # Önceki k4-tur2* ana kuyruklarının ön-uçuşunda (a2) ıraksayan seviye de düşer (kart: herhangi bir seed ıraksarsa o seviye düşer);
    # yalnız ıraksama okunur — ön-uçuşun diğer İHLAL'leri (süre, tavan, sürüklenme) şefin teşhisidir, üreticiyi bağlamaz.
    for k in kosumlari_oku_tum(kok, lambda q: q.startswith(AD2) and q not in (AD2_DUMAN, AD2_DOG)):
        kart = kart_of(k["varyant"])
        if k["asama"] == 2 and kart and not k["varyant"].endswith("_surukleme") and iraksadi_mi(k):
            if TUR2_KART[kart][3]:
                dus.append(k["varyant"])
            else:
                hata.append(f"{k['varyant']}: ön-uçuşta ıraksadı (kartta seviye düşürme yok)")
    return {"dus": sorted(set(dus)), "hata": hata, "ok": ok, "eksik": eksik}


def tur2(dus=None, cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON, ad=AD2, kok=WS):
    tablo = tablo_yukle(kalibrasyon)
    dd = duman_degerlendir(kok)
    if dd is not None:
        if dd["hata"] or dd["eksik"]:
            raise K3.Ret(f"duman (k4-tur2-duman) temiz değil → DUR + teşhis: hata={dd['hata']} eksik={dd['eksik']}")
        if dus is not None and sorted(dus) != dd["dus"]:
            raise K3.Ret(f"--dus {sorted(dus)} duman sonucuyla ({dd['dus']}) uyuşmuyor (kart kuralı mekanik)")
        dus = dd["dus"]
    dus = tuple(sorted(dus or ()))
    not_ = ("duman sonucu: " + (f"düşen {list(dus)}" if dd is not None else "YOK — varsayım: düşen seviye yok; duman ıraksarsa `tur2 --ad "
                                                                               "k4-tur2-v2` (duman sonucunu okur, yeni ad)"))
    return _yaz(ad, q_tur2(tablo, dus, py), beklenti_tur2(tablo, dus), cikti_dir, uzerine_yaz, kuru, {"dus": list(dus), "not": not_})


def tur2_duman(cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON):
    tablo = tablo_yukle(kalibrasyon)
    return _yaz(AD2_DUMAN, q_tur2_duman(tablo, py), beklenti_tur2_duman(tablo), cikti_dir, uzerine_yaz, kuru)


def dogrulama_tur2(secim, cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON, ad=AD2_DOG):
    tablo = tablo_yukle(kalibrasyon)
    satirlar = q_tur2_dogrulama(tablo, secim, py)
    arms = [a for a in secim.values() if a]
    return _yaz(ad, satirlar, beklenti_tur2_dogrulama(tablo, arms), cikti_dir, uzerine_yaz, kuru, {"secim": secim})


def sec_kart(kart, kartlar, kok=WS, onek=AD2, asama=3, dus=(), haric=(AD2_DUMAN, AD2_DOG)):
    """Kart kuralı (mekanik): seed 100–104, D̄_ℓ = ort_s(ℓ − karşı kol). Iraksayan seed'i olan seviye TAMAMEN düşer (kart izin verirse);
    aksi başarısız koşum → EKSİK. `dus`: kart kuralıyla ÖNCEDEN çıkarılmış seviyeler (duman/ön-uçuş ıraksaması, bellek) — tarama satırı
    hiç yazılmadığı için EKSİK sayılmaz, seçimde yok sayılır ve raporda `dusen` altında belirtilir. max ≤ 0 (ya da seviye kalmadı) → ÖLDÜR."""
    sev, _, karsi, dusurur, _, _ = kartlar[kart]
    adlar = [a for a, _ in sev]
    for a in dus:
        if a not in adlar:
            raise K3.Ret(f"--dus {a}: {kart} seviyesi değil ({adlar})")
        if not dusurur:
            raise K3.Ret(f"--dus {a}: {kart} kartında seviye düşürme kuralı yok")
    T = kosumlari_oku_tum(kok, lambda q: q.startswith(onek) and q not in haric)
    ref = {k["seed"]: float(k["m"]["val_acc"]) for k in kosumlari_oku_tum(kok, lambda q: q == "k4-tur1-v2")
           if k["varyant"] == karsi and k["rc"] == 0 and k["asama"] == 5 and k["seed"] in TARAMA}
    sat, dusen, eksik = [], [], []
    if len(ref) < len(TARAMA):
        eksik.append(f"karşı kol {karsi}: {len(ref)}/{len(TARAMA)} (k4-tur1-v2)")
    for ad, x in sev:
        if ad in dus:
            dusen.append(f"{ad} (önceden düşürüldü: --dus)")
            continue
        ks = [k for k in T if k["varyant"] == ad and k["seed"] in TARAMA and k["asama"] == asama]
        if any(iraksadi_mi(k) for k in ks):
            if dusurur:
                dusen.append(f"{ad} (taramada ıraksadı)")
                continue
            eksik.append(f"{ad}: ıraksama (kartta seviye düşürme yok → teşhis)")
        iyi = {k["seed"]: float(k["m"]["val_acc"]) for k in ks if k["rc"] == 0 and not iraksadi_mi(k)}
        if any(k["rc"] != 0 and not iraksadi_mi(k) for k in ks) or len(iyi) < len(TARAMA):
            eksik.append(f"{ad}: {len(iyi)}/{len(TARAMA)} başarılı koşum")
            continue
        sat.append((ad, x, mean(iyi[s] - ref[s] for s in TARAMA if s in ref), len(iyi)))
    if eksik:
        return {"kart": kart, "karar": "EKSİK", "eksik": eksik, "dusen": dusen, "seviyeler": sat, "secim": None}
    if not sat:
        return {"kart": kart, "karar": "ÖLDÜR (kalan seviye yok: hepsi düştü)", "dusen": dusen, "seviyeler": sat, "secim": None}
    en = max(sat, key=lambda s: s[2])
    if en[2] <= 0:
        return {"kart": kart, "karar": f"ÖLDÜR (tarama max D̄ = {100 * en[2]:+.3f} pp ≤ 0)", "dusen": dusen, "seviyeler": sat, "secim": None}
    return {"kart": kart, "karar": f"DOĞRULAMA {en[0]} (D̄ {100 * en[2]:+.3f} pp)", "dusen": dusen, "seviyeler": sat, "secim": en[0],
            "deger": en[1]}


def sec_tur2(kart, kok=WS, dus=()):
    return sec_kart(kart, TUR2_KART, kok, AD2, 3, dus, (AD2_DUMAN, AD2_DOG))


# ═════════════════════════ K4 TUR 3 (H04 genişlik, H06 cutout {4,8}) — SIRALAMA.md tur 3 (H01 İPTAL) ═════════════════════════
# k4-tur3-duman (a1: H04_w2x, H06_cut8; tek aşama, kapı şef) → k4-tur3 (a2 ön-uçuş T_94 sınıfı: B0_ab94_surukleme s900 + H06_cut8 ×2;
# a3 ön-uçuş H04 en geniş KALAN seviye ×2; a4 tam: H06 tarama 100–104 ×2 + H04 3 seviye × 200–214) → h06-sec → dogrulama-tur3.
# H04: kart "epoch (9.9) ebeveynle aynı" → süre genişlikle değişir, karar H03 sınırına göre (tahlilci). Doldurucu KULLANILMAZ (kart).
AD3_DUMAN, AD3, AD3_DOG = "k4-tur3-duman", "k4-tur3", "k4-tur3-dogrulama"
H04_W = (("H04_w0p75x", 0.75), ("H04_w1p5x", 1.5), ("H04_w2x", 2.0))
H04_EK_YUK = {0.75: 41.4, 1.5: 48.4, 2.0: 50.2}       # H04 kartı bütçe satırı: KAL2'de ölçülen koşum başı ek yük (sn)
H06_S = (("H06_cut4", 4), ("H06_cut8", 8))
H06_VARYANT = "varyantlar/H06_cutout/airbench94_cutout.py"
TUR3_KART = {  # kart → (seviyeler, anahtar, karşı kol, seviye düşer mi (kart), tavan pp (ham Δ; H04'te yok), duman seviyesi)
    "H04": (H04_W, "widths", EBEVEYN, True, None, "H04_w2x"),      # düşme: yalnız bellek-uygunluk (ön-uçuş) — kart
    "H06": (H06_S, "cutout", EBEVEYN, False, 0.010, "H06_cut8"),
}
H04_P_BANT = 0.25    # ön-uçuş P: genişlik devrede mi — süre beklenenin ±%25'inde (w1 52 s ↔ w2 139.6 s)


def kart3_of(ad):
    taban = ad.replace("_duman", "").replace("_surukleme", "")
    for k, v in TUR3_KART.items():
        if taban in dict(v[0]):
            return k
    return None


def kollar3(tablo):
    K, d = kollar(tablo)
    for ad, w in H04_W:
        if not tablo.uygun(VERI, w, 1024):
            raise K3.Ret(f"{ad}: (cifar100, w={w:g}, B=1024) hücresi bellek-uygun değil (hucre_uygunluk) → kart: seviye düşer")
        ape = BD.adim_per_epoch(N_EG, 1024)
        adim = math.ceil(ape * 9.9)
        z = tablo.t_sabit(w, 2, N_DEG) + tablo.t_adim(w, 1024) * adim
        K[ad] = {"hipotez": "H04", "hyp": {"net": {"widths": BD.genislikler(w)}}, "varyant_dosya": None, "B": 1024, "E": 9.9,
                 "zamanlanan_sn": z, "adim": adim, "ebeveyn": EBEVEYN, "ek_yuk": H04_EK_YUK[w],
                 "etiket": f"H04 genişlik ×{w:g} (widths {BD.genislikler(w)}); epoch 9.9 ve başka her şey B0_ab94"}
    for ad, s in H06_S:
        z, adim = zamanlanan_sn(tablo, 1024, 9.9)
        K[ad] = {"hipotez": "H06", "hyp": {"aug": {"cutout": s, "flip": True, "translate": 2}}, "varyant_dosya": H06_VARYANT, "B": 1024,
                 "E": 9.9, "zamanlanan_sn": z, "adim": adim, "ebeveyn": EBEVEYN,
                 "etiket": f"H06 eğitim cutout {s}×{s} px (airbench96 batch_cutout); başka her şey B0_ab94"}
    return K, d


def k4_satir3(K, ad, seed, asama, rol, py=PY_VARSAYILAN, ad_ek=""):
    j = k4_satir(K, ad, seed, asama, rol, py, ad_ek, tur="K4-tur3")
    if "ek_yuk" in K[ad]:
        j["ek_yuk_tahmin_sn"] = K[ad]["ek_yuk"]
    return j


def _seviyeler3(kart, dus=()):
    return tuple(a for a, _ in TUR3_KART[kart][0] if a not in dus)


def _dus_dogrula3(dus):
    for a in dus:
        k = kart3_of(a)
        if k is None or not TUR3_KART[k][3]:
            raise K3.Ret(f"--dus {a}: yalnız H04 seviyeleri (bellek-uygunluk; kart) düşürülebilir")
    if not _seviyeler3("H04", dus):
        raise K3.Ret("H04: bütün seviyeler düştü → kuyruk elle yeniden tasarlanmalı")


def q_tur3_duman(tablo, py=PY_VARSAYILAN):
    K, _ = kollar3(tablo)
    return [k4_satir3(K, a, DUMAN, 1, "duman", py, "_duman") for a in ("H04_w2x", "H06_cut8")]


def q_tur3(tablo, dus=(), py=PY_VARSAYILAN):
    _dus_dogrula3(dus)
    K, _ = kollar3(tablo)
    h04_on = _seviyeler3("H04", dus)[-1]
    out = [k4_satir3(K, EBEVEYN, DUMAN, 2, "surukleme", py, "_surukleme")]
    out += [k4_satir3(K, "H06_cut8", s, 2, "onucus", py) for s in ONUCUS]
    out += [k4_satir3(K, h04_on, s, 3, "onucus", py) for s in ONUCUS]
    out += [k4_satir3(K, a, s, 4, "tarama", py) for a, s in serpistir(_seviyeler3("H06"), TARAMA)]
    out += [k4_satir3(K, a, s, 4, "dogrulama", py) for a, s in serpistir(_seviyeler3("H04", dus), DOGRULAMA)]
    return out


def q_tur3_dogrulama(tablo, h06_ad, py=PY_VARSAYILAN):
    K, _ = kollar3(tablo)
    if h06_ad is None:
        raise K3.Ret("tur 3 doğrulama kuyruğu boş (H06 tarama ÖLDÜR) → kuyruk YAZILMAZ")
    if kart3_of(h06_ad) != "H06":
        raise K3.Ret(f"{h06_ad}: H06 seviyesi değil ({[a for a, _ in H06_S]})")
    return [k4_satir3(K, h06_ad, s, 3, "dogrulama", py) for s in DOGRULAMA]


def seviye_ad3(kart, deger):
    for ad, x in TUR3_KART[kart][0]:
        if abs(float(deger) - x) < 1e-9:
            return ad
    raise K3.Ret(f"{kart}: {deger} kart seviyesi değil ({[x for _, x in TUR3_KART[kart][0]]})")


_SURE_T94_T3 = dict(_SURE_T94, kaynak="H06 kartı: cutout süre farkı < %1 (KAL2 c12 52.58 vs c0 52.62/52.51 s) → egitim_sure_sn değişmemeli; "
                                      "tur 2 deseni: T_94 ±%5 HER koşum (butce_doldurucu.TOLERANS); termal askı da durdurur")
_T_H06 = "H06 kartı 'görülmemiş': Δ ≥ +1.0 pp (CIFAR-100 cutout literatür kazancı ~+0.5 × 2) → İNCELE"


def _h04_p_bant(K, ad):
    z = K[ad]["zamanlanan_sn"]
    return {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": round((1 - H04_P_BANT) * z, 2), "ust": round((1 + H04_P_BANT) * z, 2),
            "kaynak": f"P (M8): genişlik devrede mi — {ad} kalibrasyon beklentisi {z:.2f} s (KAL2 w ölçümleriyle uyumlu, H04 kartı bütçe "
                      f"satırı); w1'de 52.4 s olurdu (hyp-json yutulmuş). ±%25 = kaba P bandı + asılma; ±%5 sapma yalnız UYARI "
                      f"(H04 kartında süre DUR kuralı yok; `sure-denetle`)"}


def beklenti_tur3_duman(tablo):
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    return {"_aciklama": "ÖN-KAYIT (2026-10-20, deney-yürütücü, K4 tur 3 DUMAN; koşumdan ÖNCE). Tek aşama → kuyruk kapı koşmaz; şef: "
                         "beklenti_kontrol --kuyruk k4-tur3-duman --asama 1 + `k4_kuyruk_uret.py tur3` (duman sonucunu okur: H04_w2x bellek-"
                         "uygunluğu (butce_doldurucu UYGUNLUK_ESIK (a)/(c)) ya da OOM → yalnız o seviye düşer (H04 kartı); H06 ya da H04'ün başka "
                         "her sorunu (çökme, ıraksama, H06 süresi T_94 ±%5 dışı, H04 süresi ±%25 dışı) → DUR + teşhis). Süre kuralı burada "
                         "mekanik: iki satır farklı süre sınıfında (ikincil_aralik varyant süzmez).",
            "metrik": "val_acc", "yon": "max", "_sure_denetimi": sure_denetimi({k: v for k, v in kollar3(tablo)[0].items()
                                                                                  if k in ("H04_w2x", "H06_cut8")}, h09_doldur(tablo)),
            "asama": {"1": {"aciklama": "DUMAN s900: H04_w2x (en geniş: bellek/WDDM taşması, süre 139.6 s), H06_cut8 (cutout varyant yolu)",
                            "kurallar": mek + [dict(_SURE_MEK), _min(2)]}}}


def beklenti_tur3(tablo, dus=()):
    K, d = kollar3(tablo)
    h04_on = _seviyeler3("H04", dus)[-1]
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    b0_on = round(sum(TUR1_ONUCUS[EBEVEYN]) / 2, 4)
    n4 = len(_seviyeler3("H06")) * len(TARAMA) + len(_seviyeler3("H04", dus)) * len(DOGRULAMA)
    sd = sure_denetimi({k: v for k, v in K.items() if kart3_of(k) or k == EBEVEYN}, d)
    for ad, _ in H04_W:   # H04: beklenen = kalibrasyon (T_94 değil); seviye UYARI (kartta süre DUR kuralı yok)
        z = K[ad]["zamanlanan_sn"]
        sd["varyant"][ad] = {"beklenen_sn": round(z, 3), "kalibrasyon_ongorusu_sn": round(z, 3), "adim": K[ad]["adim"],
                             "alt": round((1 - TOL) * z, 3), "ust": round((1 + TOL) * z, 3),
                             "seviye": "UYARI (H04 kartı: süre sınır eksenidir; ±%5 sapma kalibrasyon uyarısı)"}
    for ad, _ in H06_S:
        sd["varyant"][ad]["seviye"] = "UYARI (H06 kartı: >%3 artış raporlanır)"
    return {
        "_aciklama": "ÖN-KAYIT (2026-10-20, deney-yürütücü, K4 tur 3; koşumdan ÖNCE, sonra DEĞİŞTİRİLMEZ). Kaynak: SIRALAMA.md tur 3 (H01 "
                     "İPTAL), kartlar H04/H06. Duman ayrı kuyrukta (k4-tur3-duman). Düşen seviyeler: " + (", ".join(dus) if dus else "YOK")
                     + ". Ebeveyn B0_ab94 tam koşumda YENİDEN KOŞULMAZ (tur 1 k4-tur1-v2: 100–104, 200–214; H03 sınırı 200–214); "
                     "yalnız s900 sürüklenme tekrarı (B0_ab94_surukleme, bant ±0.015 = tur 2 şef revizyonu). Süre bantları süre sınıfına "
                     "göre aşamalara ayrıldı (a2 T_94 sınıfı, a3 H04). Yön kuralı: H06 yok (kart: negatif-sıfır öngörü, karar taramada); "
                     "H04 ham Δ > 0 (kart) → K3/tur 1 çıpasına göre gürültü paylı alt sınır. H04'ün kararı SINIR FAZLASI e (H03 eğrisi) "
                     "olduğu için 'görülmemiş' eşiği (e ≥ +2.0 pp) kapıda hesaplanamaz → tahlilci. Son aşama (a4) kapısını kuyruk "
                     "KOŞMAZ → şef: beklenti_kontrol --asama 4 + sure-denetle + h06-sec.",
        "metrik": "val_acc", "yon": "max", "_sure_denetimi": sd,
        "asama": {
            "2": {"aciklama": "ÖN-UÇUŞ T_94 sınıfı (N_dev dışı): H06_cut8 × 900/901 + SÜRÜKLENME B0_ab94_surukleme s900 (aynı seed'de "
                              "H06 ile FARKLI olmalı → plasebo yakalayıcı)",
                  "kurallar": mek + [dict(_FARKLI), dict(_KOLLAR), dict(_SURE_T94_T3),
                                     surukleme_kurali(EBEVEYN, SURUKLENME[EBEVEYN], "tur 3, tur 2 deseni: TUR2-PLAN §2 a2'"),
                                     _tavan_mutlak("H06_cut8", b0_on, 0.010, _T_H06 + f" (tur 1 B0 ön-uçuş s900/901 = "
                                                   f"{TUR1_ONUCUS[EBEVEYN][0]}/{TUR1_ONUCUS[EBEVEYN][1]}, ort {b0_on})"), _min(3)]},
            "3": {"aciklama": f"ÖN-UÇUŞ H04 (N_dev dışı): {h04_on} × 900/901 — P: genişlik devrede (süre bandı), E: ham Δ > 0",
                  "kurallar": mek + [dict(_FARKLI), _h04_p_bant(K, h04_on),
                                     {"tur": "aralik", "varyant": h04_on, "alt": round(b0_on - GURULTU_2SEED, 4), "ust": 1.0,
                                      "kaynak": f"E (M8): H04 kartı 'Ham Δ (×1.5, ×2) > 0 beklenir' → ort ≥ tur 1 B0 ön-uçuş ort {b0_on} − "
                                                f"2·SE(n=2) {GURULTU_2SEED} (ebeveyn bu aşamada koşmaz); KAL2 w2/w1.5 e9.9 s0 74.34/73.72 "
                                                f"(n=1, betimsel) ile tutarlı"}, _min(2)]},
            "4": {"aciklama": f"TAM ({n4} satır; N_dev'e girer): H06 tarama 100–104 × {{cut4, cut8}}; H04 {len(_seviyeler3('H04', dus))} "
                              "seviye × 200–214 (seçim yok). Kapı kuyrukta koşmaz",
                  "kurallar": mek + [dict(_FARKLI), dict(_KOLLAR), dict(_SURE_MEK)]
                  + [_tavan_mutlak(a, TUR1_TARAMA_ORT[EBEVEYN], 0.010, _T_H06 + f" (tur 1 B0 100–104 ort {TUR1_TARAMA_ORT[EBEVEYN]})")
                     for a in _seviyeler3("H06")]
                  + [_min(n4, "kartlar: H06 2×5, H04 3×15 (düşen seviye hariç)")]},
        },
    }


def beklenti_tur3_dogrulama(tablo, h06_ad):
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    return {"_aciklama": f"ÖN-KAYIT (K4 tur 3 doğrulama; üretim anı koşumdan ÖNCE): {h06_ad} × 200–214 (seçim: h06-sec, kart kuralı). "
                         "Karşı kol B0_ab94 200–214 (k4-tur1-v2). Seviye taramada 5 seed koştu → ayrı ön-uçuş yok.",
            "metrik": "val_acc", "yon": "max",
            "_sure_denetimi": sure_denetimi({k: v for k, v in kollar3(tablo)[0].items() if k == h06_ad}, h09_doldur(tablo)),
            "asama": {"3": {"aciklama": "DOĞRULAMA (15 satır; N_dev'e girer). Kapı kuyrukta koşmaz",
                            "kurallar": mek + [dict(_FARKLI), dict(_SURE_T94_T3), _min(15, "H06 kartı: seçilen seviye × 15")]}}}


def _bellek_uygun_degil(kok, varyantlar):
    """H04 kartı: ön-uçuş/duman bellek-uygunluk denetimi (butce_doldurucu UYGUNLUK_ESIK; (b) tek hücrede bilgi taşımaz)."""
    import re as _re
    desen = "^(" + "|".join(_re.escape(v) for v in varyantlar) + ")$"
    olc = BD.uygunluk_olcumleri(Path(kok) / "runs", desen)
    tab = BD.uygunluk_tablosu(olc, dislanan={})
    return {(h["genislik_carpani"]): h for h in tab["hucreler"] if h["veri"] == VERI and h["batch_size"] == 1024 and h["olcum"]}


def duman3_degerlendir(kok=WS, kuyruk=AD3_DUMAN, tablo=None):
    K = kosumlari_oku_tum(kok, lambda q: q == kuyruk)
    if not K:
        return None
    tablo = tablo or tablo_yukle()
    KK = kollar3(tablo)[0]
    dus, hata, uyari, ok = [], [], [], []
    for k in K:
        taban = k["varyant"].replace("_duman", "")
        kart = kart3_of(taban)
        try:
            log = (Path(kok) / "runs" / k["run"] / "stdout.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            log = ""
        if kart == "H04" and k["rc"] != 0 and ("out of memory" in log.lower() or "OutOfMemoryError" in log):
            dus.append(taban); continue
        if k["rc"] != 0 or iraksadi_mi(k):
            hata.append(f"{taban}: rc={k['rc']} {k['neden']} (kartta ıraksama düşürme kuralı yok → teşhis)"); continue
        s = float(k["m"].get("egitim_sure_sn", -1))
        z = KK[taban]["zamanlanan_sn"] if kart == "H04" else T94
        if kart == "H04":
            u = _bellek_uygun_degil(kok, [k["varyant"]])
            h = u.get(dict(H04_W)[taban])
            if h is not None and h["uygun"] is False:
                dus.append(taban); uyari.append(f"{taban}: bellek-uygun değil {h['neden']} → seviye düşer (kart)"); continue
            if not ((1 - H04_P_BANT) * z <= s <= (1 + H04_P_BANT) * z):
                hata.append(f"{taban}: süre {s:.1f} s beklenen {z:.1f} ±%25 dışı → DUR (genişlik devrede mi / yavaşlama)"); continue
            if not ((1 - TOL) * z <= s <= (1 + TOL) * z):
                uyari.append(f"{taban}: süre {s:.1f} s beklenen {z:.1f} ±%5 dışı (UYARI, kart)")
        elif not ((1 - TOL) * T94 <= s <= (1 + TOL) * T94):
            hata.append(f"{taban}: süre {s:.1f} s T_94 ±%5 dışı → DUR"); continue
        ok.append(taban)
    eksik = [a for a in ("H04_w2x", "H06_cut8") if a not in dus + ok and not any(h.startswith(a) for h in hata)]
    for k in kosumlari_oku_tum(kok, lambda q: q.startswith(AD3) and q not in (AD3_DUMAN, AD3_DOG)):   # ön-uçuş (a3) bellek
        if k["asama"] == 3 and kart3_of(k["varyant"]) == "H04" and k["rc"] == 0:
            h = _bellek_uygun_degil(kok, [k["varyant"]]).get(dict(H04_W)[k["varyant"]])
            if h is not None and h["uygun"] is False and k["varyant"] not in dus:
                dus.append(k["varyant"]); uyari.append(f"{k['varyant']}: ön-uçuşta bellek-uygun değil {h['neden']} → düşer")
    return {"dus": sorted(set(dus)), "hata": hata, "uyari": uyari, "ok": ok, "eksik": eksik}


def tur3(dus=None, cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON, ad=AD3, kok=WS):
    tablo = tablo_yukle(kalibrasyon)
    dd = duman3_degerlendir(kok, tablo=tablo)
    if dd is not None:
        if dd["hata"] or dd["eksik"]:
            raise K3.Ret(f"duman (k4-tur3-duman) temiz değil → DUR + teşhis: hata={dd['hata']} eksik={dd['eksik']}")
        if dus is not None and sorted(dus) != dd["dus"]:
            raise K3.Ret(f"--dus {sorted(dus)} duman/ön-uçuş sonucuyla ({dd['dus']}) uyuşmuyor (kart kuralı mekanik)")
        dus = dd["dus"]
    dus = tuple(sorted(dus or ()))
    not_ = ("duman sonucu: " + (f"düşen {list(dus)}; uyarı {dd['uyari']}" if dd is not None else
                                "YOK — varsayım: düşen seviye yok; H04_w2x bellek-uygun çıkmazsa `tur3 --ad k4-tur3-v2`"))
    return _yaz(ad, q_tur3(tablo, dus, py), beklenti_tur3(tablo, dus), cikti_dir, uzerine_yaz, kuru, {"dus": list(dus), "not": not_})


def tur3_duman(cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON):
    tablo = tablo_yukle(kalibrasyon)
    return _yaz(AD3_DUMAN, q_tur3_duman(tablo, py), beklenti_tur3_duman(tablo), cikti_dir, uzerine_yaz, kuru)


def dogrulama_tur3(h06_ad, cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON, ad=AD3_DOG):
    tablo = tablo_yukle(kalibrasyon)
    return _yaz(ad, q_tur3_dogrulama(tablo, h06_ad, py), beklenti_tur3_dogrulama(tablo, h06_ad), cikti_dir, uzerine_yaz, kuru,
                {"secim": h06_ad})


def sec_tur3(kart, kok=WS, dus=()):
    if kart != "H06":
        raise K3.Ret("tur 3'te seçim yalnız H06 (H04 seçimsiz: 3 seviye × 15, sınır fazlasıyla tahlilci)")
    return sec_kart("H06", TUR3_KART, kok, AD3, 4, dus, (AD3_DUMAN, AD3_DOG))


# ═════════════════════════ K4 TUR 4 — BİRLEŞİM KARTI H11 (hipotezler/H11.md; TUR4-PLAN.md §1/§2/§6) ═════════════════════════
# k4-tur4-duman (a1 tek aşama, s900: A@½T, A@T, B@T, C@T; kapı şef elle + `tur4` duman okuması) → k4-tur4 (a2 ön-uçuş: sürüklenme
# B0_ab94/H05_hl10 s900 + A, B @T × 900/901; a3 TAM 135 = {C, B, A} × G × seed 300–314, seed-öncelikli serpiştirme).
# R = Ψ_K ∘ Φ_T (H11 §1): m = min((K/10)^1, 40) + Ş1 ETKİN koruma (m·lr/11.5 ≤ 40); lr = 11.5·(K/10)^a_lr (H08); B = 512 ⇔ K ≥ K_b = 31.6
# (H09; Ş3); w = ızgara_kırp((K/10)^a_w) (H04; Ş4 ızgara üstü → 2); epoch Φ_T ORTAK doldurucu (butce_doldurucu.epoch_doldur, uygunluk +
# geri çekilme). Iraksama → aday TAMAMEN düşer (kart S0): duman/ön-uçuşta → `tur4` yeniden üretir (--ad k4-tur4-v2); tam aşamada →
# kuyruk `--ilk-hatada-dur` ile durur, `tur4-devam` kalan satırları (düşen aday hariç) yeni kuyruğa yazar. Seed seçimi YOK.
AD4_DUMAN, AD4, AD4_DEVAM = "k4-tur4-duman", "k4-tur4", "k4-tur4-v2"
H11_EBEVEYN = "H05_hl10"
TAM4 = tuple(range(300, 315))                                     # H11 kartı: seed 300–314 (ON-KAYIT §5 "K4 ek/kural 300–399")
G4 = (("g05", 26.21), ("g1", 52.42), ("g2", 104.84))              # G = {½, 1, 2}·T_94 (H11 §1a)
G4_AD = {"g05": "½T_94", "g1": "T_94", "g2": "2T_94"}
import r_hyp_uret as R  # noqa: E402  — R'nin parametre mantığının TEK yeri (rakip-kurucu; şef 2026-10-25: hyp'ler ELLE yazılmaz)
K_HEDEF = 100                                                     # CIFAR-100 (R.VERI_TANIM['cifar100'])
R_VERI = "cifar100"
ADAYLAR = tuple((h, R.ADAY_BILESEN[h]) for h in R.ADAYLAR)       # C={H05}, B={H05,H09,H08}, A=B+{H04}
ADAY_SIRA = ("C", "B", "A")                                       # serpiştirme sırası (TUR4-PLAN §1: s300: C, B, A × ½T, T, 2T)
EK_YUK_EP = {1.0: 0.75, 2.0: 2.04}                                # o(E) = 30 + c_w·E sn (SIRALAMA §1; w2: ölçülmüş epoch-içi değ., H11 bütçe)
MIN_ADIM_MUAF = ("H11_A_g05",)                                    # Ş6: A@½T (E 1.93, 169 adım < 3·87 = 261) min_adim muafiyeti
H11_KART_E = {"H11_C_g05": 4.8260, "H11_C_g1": 9.8340, "H11_C_g2": 19.8501, "H11_B_g05": 5.2082, "H11_B_g1": 10.6128,
              "H11_B_g2": 21.4221, "H11_A_g05": 1.9343, "H11_A_g1": 4.0605, "H11_A_g2": 8.3129}          # H11 §1a (elle)
H11_KART_ADIM = {"H11_C_g05": 208, "H11_C_g1": 423, "H11_C_g2": 854, "H11_B_g05": 454, "H11_B_g1": 924, "H11_B_g2": 1864,
                 "H11_A_g05": 169, "H11_A_g1": 354, "H11_A_g2": 724}
# Beklenti eşikleri (H11 kartı "görülmemiş kadar iyi"; TUR4-PLAN §1)
B0_ONUCUS_ORT = round(sum(TUR1_ONUCUS[EBEVEYN]) / 2, 4)           # 0.694 (tur 1 k4-tur1 a3 s900/901)
H11_R_ESIK = {"C": 0.119, "B": 0.178, "A": 0.27}                  # r = Δ/err_B0(G) eşiği (1.5 × bileşen r toplamı)
H11_VEKIL = {"g05": (0.6147, 0.3853, "H03_ep0p5x 200–214"), "g1": (0.6956, 0.3048, "B0_ab94 n=20"),
             "g2": (0.7252, 0.2748, "H03_ep2x 200–214")}           # (vekil ort, err_B0(G) kartta, kaynak)
H11_B_ONUCUS_TAVAN = 0.748                                        # TUR4-PLAN §1: B ön-uçuş ort ≤ 0.694 + 5.4 pp
H11_B_ONUCUS_ALT_PP = 0.020                                       # H11: B vs B0 risk-düzeltilmiş alt +2.0 pp (E)
H11_INCELE, H11_TAVAN = 0.793, 0.816


def h11_ad(harf, g):
    return f"H11_{harf}_{g}"


def h11_coz(ad):
    """H11_B_g1 (ya da _duman ekli) → ('B', 'g1'); H11 değilse None."""
    p = ad.replace("_duman", "").split("_")
    if len(p) == 3 and p[0] == "H11" and p[1] in ADAY_SIRA and p[2] in dict(G4):
        return p[1], p[2]
    return None


def r_psi(K, bilesen):
    """Ψ_K — r_hyp_uret.psi'ye ince sarmalayıcı (bileşen kümesi → aday harfi). Mantık R'de; burada kopya YOK."""
    harf = next(h for h, b in ADAYLAR if tuple(b) == tuple(bilesen))
    return R.psi(K, harf)


def h11_r(harf, G, tablo):
    """R.r_hyp(cifar100, aday, T=G) — hyp, epoch, adım, min_adim kuralı TAM hassasiyetle R'den. RHatasi → Ret (DUR + şef, Ş6)."""
    try:
        x = R.r_hyp(R_VERI, harf, T=G, tablo=tablo)
    except R.RHatasi as e:
        raise K3.Ret(f"H11 {harf} @T={G}: r_hyp_uret/butce_doldurucu REDDETTİ → DUR + şef (Ş6; kart §4): {e}")
    if x["uygunluk"]["geri_cekilme"]:
        raise K3.Ret(f"H11 {harf}: {x['uygunluk']['geri_cekilme']} — kart §1a CIFAR-100 hücrelerini uygun sayıyor; uyuşmazlık → DUR + şef")
    if x["uyarilar"]:
        raise K3.Ret(f"H11 {harf}: r_hyp uyarısı {x['uyarilar']} → DUR + şef")
    return x


def kollar4(tablo):
    """B0_ab94 + H05_hl10 (tur 1 tanımı, sürüklenme) + H11 9 kol (hyp/E/min_adim R.r_hyp'ten). Ş6 dışı min_adim muafiyeti → Ret."""
    K, d = kollar(tablo)
    for harf, bil in ADAYLAR:
        for g, G in G4:
            ad = h11_ad(harf, g)
            x = h11_r(harf, G, tablo)
            ph, ma = x["phi"], x["min_adim"]
            if ma["muaf"] and ad not in MIN_ADIM_MUAF:
                raise K3.Ret(f"{ad}: R min_adim muafiyeti verdi ({ma['neden']}) ama Ş6 yalnız {MIN_ADIM_MUAF} → DUR + şef")
            if not ma["muaf"] and ad in MIN_ADIM_MUAF:
                raise K3.Ret(f"{ad}: Ş6 muafiyeti bekleniyordu, R vermedi ({ma}) → DUR + şef")
            E, w, B = ph["epoch"], x["uygunluk"]["etkin"]["genislik_carpani"], x["uygunluk"]["etkin"]["batch_size"]
            ps = x["psi"]
            K[ad] = {"hipotez": "H11", "hyp": x["hyp"], "varyant_dosya": x["varyant"], "B": B, "E": float(E),
                     "zamanlanan_sn": ph["beklenen_sure_sn"], "adim": ph["adim_toplam"], "ebeveyn": H11_EBEVEYN,
                     "ek_yuk": round(30.0 + EK_YUK_EP[w] * E, 3), "G": G, "aday": harf, "r": x, "min_adim": ma["kural"],
                     "min_adim_muaf": ma["muaf"], "min_adim_neden": ma["neden"],
                     "etiket": f"H11 aday {harf}={{{', '.join(bil)}}} @{G4_AD[g]} (G={G:g} s): m={ps['m']:g}, lr={ps['lr']:g}, B={B}, w={w:g}, "
                               f"E={E:.4f} ({ph['adim_toplam']} adım; R = r_hyp_uret, Φ_T ortak doldurucu); ε 0.2, TTA 2, cutout 0"}
    return K, d


def k4_satir4(K, ad, seed, asama, rol, py=PY_VARSAYILAN, ad_ek=""):
    j = k4_satir(K, ad, seed, asama, rol, py, ad_ek, tur="K4-tur4")
    k = K[ad]
    if "G" in k:
        j["kural"] = K3.mekanik_kural(k["min_adim"], {"val_acc": 0.05})     # R.min_adim.kural (Ş6 muaf → None → anahtar YOK)
        j["ek_yuk_tahmin_sn"] = k["ek_yuk"]
        j["butce_G_sn"] = k["G"]
        j["aday"] = k["aday"]
        if k["min_adim_muaf"]:
            j["min_adim_muaf"] = (f"{k['min_adim_neden']}. NOT: min_adim yokken kosum alt_sinir'i (val_acc < 0.05) İLK progress "
                                  "yazımından (epoch 1 sonu, adım 87) itibaren denetler")
    else:
        j["butce_G_sn"] = T94
    return j


def _dus4_dogrula(dus):
    for h in dus:
        if h not in ADAY_SIRA:
            raise K3.Ret(f"--dus {h}: H11 adayı değil ({list(ADAY_SIRA)}; harf)")
    if not [h for h in ADAY_SIRA if h not in dus]:
        raise K3.Ret("H11: bütün adaylar düştü → kart S0 sonrası aday yok; kuyruk elle yeniden tasarlanmalı (şef)")


def tur4_tam_kollari(dus=()):
    return tuple(h11_ad(h, g) for h in ADAY_SIRA if h not in dus for g, _ in G4)


def tur4_onucus_kollari(dus=()):
    return tuple(h11_ad(h, "g1") for h in ("A", "B") if h not in dus)


DUMAN4 = (h11_ad("A", "g05"), h11_ad("A", "g1"), h11_ad("B", "g1"), h11_ad("C", "g1"))


def q_tur4_duman(tablo, py=PY_VARSAYILAN):
    K, _ = kollar4(tablo)
    return [k4_satir4(K, a, DUMAN, 1, "duman", py, "_duman") for a in DUMAN4]


def q_tur4(tablo, dus=(), py=PY_VARSAYILAN):
    _dus4_dogrula(dus)
    K, _ = kollar4(tablo)
    out = [k4_satir4(K, EBEVEYN, DUMAN, 2, "surukleme", py, "_surukleme"),
           k4_satir4(K, H11_EBEVEYN, DUMAN, 2, "surukleme", py, "_surukleme")]
    if tur4_onucus_kollari(dus):
        out += [k4_satir4(K, a, s, 2, "onucus", py) for a, s in serpistir(tur4_onucus_kollari(dus), ONUCUS)]
    out += [k4_satir4(K, a, s, 3, "tam", py) for a, s in serpistir(tur4_tam_kollari(dus), TAM4)]
    return out


# ── beklenti (ÖN-KAYIT; koşumdan ÖNCE) ──
_VAL_INCELE4 = {"tur": "ikincil_aralik", "metrik": "val_acc", "alt": 0.0, "ust": H11_INCELE,
                "kaynak": "H11 kartı 'görülmemiş': herhangi bir koşumda val ≥ 0.793 (global İNCELE; airbench96 AYARSIZ CIFAR-100 79.27%, "
                          "Jordan 2024 Tablo 5) → DURDURUCU, beklenti-ihlali.md 5 hipotezli denetim + H05_hl10 s900 tekrarı. Kural HER "
                          "koşuma uygulanır (ort. değil)"}


def _sure_g4(G, sinif):
    return {"tur": "ikincil_aralik", "metrik": "egitim_sure_sn", "alt": round((1 - TOL) * G, 3), "ust": round((1 + TOL) * G, 3),
            "kaynak": f"H11 kartı öldürme satırı 'Süre: her koşum G ±%5' (butce_doldurucu.TOLERANS); bu aşamadaki BÜTÜN satırlar {sinif} "
                      f"sınıfında (G = {G:g} s; Φ_T doldurucu → beklenen ≈ G; sürüklenme kolları 9.9 ep = T_94 tanımı). P (M8) de: "
                      "genişlik/batch hyp'i yutulursa süre bandın çok dışına düşer (A@T w1 ≈ 20.7 s). İhlal → DUR + yeniden kalibrasyon"}


def _sure_denetimi4(K, adlar):
    out = {}
    for ad in adlar:
        k = K[ad]
        hedef = k.get("G", T94)
        out[ad] = {"beklenen_sn": round(hedef, 3), "kalibrasyon_ongorusu_sn": round(k["zamanlanan_sn"], 3), "adim": k["adim"],
                   "alt": round((1 - TOL) * hedef, 3), "ust": round((1 + TOL) * hedef, 3),
                   "seviye": ("KARAR ERTELENİR (H11 kartı: her koşum G ±%5; dışındaysa yeniden kalibrasyon)" if "G" in k else
                              "UYARI (sürüklenme kolu; tur 1 tanımı 9.9 ep = T_94)")}
    return {"kural": "HER koşum egitim_sure_sn ∈ G·[0.95, 1.05] (H11 kartı; sure_gecerli=1 olanlar) — `tur4-sure`; medyan da raporlanır",
            "komut": '"$PY" scripts/k4_kuyruk_uret.py tur4-sure [--kuyruk k4-tur4]',
            "kalibrasyon": "sonuclar/kalibrasyon/butce_kalibrasyon.json (sha 8671756e…; KAL2) + gömülü uygunluk (hucre_uygunluk.json 0b82e28a…)",
            "varyant": out}


def _r_blogu(K):
    r = {}
    for harf, _ in ADAYLAR:
        x = K[h11_ad(harf, "g1")]["r"]
        r[harf] = {"psi": x["psi"], "sabitler": x["sabitler"], "uygunluk": x["uygunluk"], "kaynak_sha256": x["kaynak_sha256"],
                   "hucre": {g: {"G": G, "epoch": K[h11_ad(harf, g)]["E"], "adim": K[h11_ad(harf, g)]["adim"],
                                 "beklenen_sure_sn": round(K[h11_ad(harf, g)]["zamanlanan_sn"], 3),
                                 "min_adim": K[h11_ad(harf, g)]["min_adim"], "kart_elle_epoch": H11_KART_E[h11_ad(harf, g)]}
                             for g, G in G4}}
    return {"tanim": "R = Ψ_K ∘ Φ_T (H11 §1; Ş1–Ş6) — scripts/r_hyp_uret.py::r_hyp(cifar100, aday, T=G) (hyp ELLE yazılmadı)",
            "K": K_HEDEF, "aday": r}


def beklenti_tur4_duman(tablo):
    K, _ = kollar4(tablo)
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    return {"_aciklama": "ÖN-KAYIT (2026-10-25, deney-yürütücü, K4 tur 4 = H11 DUMAN; koşumdan ÖNCE, sonra DEĞİŞTİRİLMEZ). Tek aşama → "
                         "kuyruk kapı koşmaz; şef: beklenti_kontrol --kuyruk k4-tur4-duman --asama 1 + `k4_kuyruk_uret.py tur4 --kuru` "
                         "(duman sonucunu okur). Satırlar iki süre sınıfında (A@½T G=26.21; diğerleri T_94) → ikincil_aralik varyant "
                         "süzmediği için süre G ±%5 denetimi `tur4` duman okumasında HER koşum için yapılır (dışı → DUR + kalibrasyon). "
                         "IRAKSAMA (rc=95 NaN/alt sınır ya da val < 0.02) → o ADAY tamamen düşer (kart S0; `tur4` düşeni dışarıda bırakır); "
                         "başka her sorun → DUR + teşhis. A@½T: E 1.93 < whiten_bias_epochs 3, 169 adım < min_adim 261 → Ş6 muafiyeti "
                         "(doldurucu reddetmedi; kural aynı biçim, alt_sinir bu satırda devreye girmez).",
            "metrik": "val_acc", "yon": "max", "_R": _r_blogu(K), "_sure_denetimi": _sure_denetimi4(K, DUMAN4),
            "asama": {"1": {"aciklama": "DUMAN s900 (N_dev dışı): H11_A_g05 (en kısa: E 1.93, doldurucu/min_adim), H11_A_g1 (w2×b512), "
                                        "H11_B_g1 (lr 23 × b512 × m10: etkileşim (i)/(ii), ıraksama), H11_C_g1 (ebeveyn yolu + doldurucu)",
                            "kurallar": mek + [dict(_VAL_INCELE4), dict(_SURE_MEK), dict(_KOLLAR), _min(4)]}}}


def _h11_tavan_a3(ad):
    harf, g = h11_coz(ad)
    v, err, kay = H11_VEKIL[g]
    ust = round(v + H11_R_ESIK[harf] * err, 4)
    return {"tur": "aralik", "varyant": ad, "alt": 0.0, "ust": ust,
            "kaynak": f"H11 kartı 'görülmemiş': aday {harf} r = Δ/err_B0(G) ≥ {H11_R_ESIK[harf]} (1.5 × bileşen r toplamı) → İNCELE; "
                      f"{G4_AD[g]} vekili {kay} ort {v} (eşleşmemiş, betimsel), err_B0 = {100 * err:.2f} pp (kartta) → ust = {v} + "
                      f"{H11_R_ESIK[harf]}·{err} = {ust}"}


def beklenti_tur4(tablo, dus=()):
    K, _ = kollar4(tablo)
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    on = tur4_onucus_kollari(dus)
    tam = tur4_tam_kollari(dus)
    sur = [surukleme_kurali(EBEVEYN, SURUKLENME[EBEVEYN], "TUR4-PLAN §1 a2; tur 2/3 deseni"),
           surukleme_kurali(H11_EBEVEYN, SURUKLENME[H11_EBEVEYN], "TUR4-PLAN §1 a2; tur 2 deseni")]
    on_k = []
    if h11_ad("B", "g1") in on:
        on_k += [_tavan_mutlak(h11_ad("B", "g1"), B0_ONUCUS_ORT, round(H11_B_ONUCUS_TAVAN - B0_ONUCUS_ORT, 4),
                               f"TUR4-PLAN §1 / H11 kartı 'görülmemiş' (B: r ≥ 0.178 ≈ T_94'te +5.4 pp): ön-uçuş ort ≤ tur 1 B0 ön-uçuş "
                               f"ort {B0_ONUCUS_ORT} (s900/901 = {TUR1_ONUCUS[EBEVEYN][0]}/{TUR1_ONUCUS[EBEVEYN][1]}) + 5.4 pp = "
                               f"{H11_B_ONUCUS_TAVAN} → İNCELE, DURDURUCU"),
                 {"tur": "aralik", "varyant": h11_ad("B", "g1"), "alt": round(B0_ONUCUS_ORT + H11_B_ONUCUS_ALT_PP - GURULTU_2SEED, 4),
                  "ust": 1.0,
                  "kaynak": f"E (M8): H11 kartı 'B vs B0 vekili @T_94 risk-düzeltilmiş alt +2.0 pp' (nominal [+2.41, +3.62]) → ön-uçuş ort ≥ "
                            f"tur 1 B0 ön-uçuş ort {B0_ONUCUS_ORT} + 0.020 − 2·SE(n=2) {GURULTU_2SEED} (σ_d 0.50 pp, hata-analizi §5); "
                            "ebeveyn bu aşamada yeniden koşmaz (yalnız s900 sürüklenme). Ters/çok zayıf → DUR (etkileşim (i)/(ii) teşhisi)"}]
    if h11_ad("A", "g1") in on:
        ust = round(B0_ONUCUS_ORT + H11_R_ESIK["A"] * H11_VEKIL["g1"][1], 4)
        on_k.append(_tavan_mutlak(h11_ad("A", "g1"), B0_ONUCUS_ORT, round(ust - B0_ONUCUS_ORT, 4),
                                  f"H11 kartı 'görülmemiş' (A: r ≥ 0.27 ≈ T_94'te +8.2 pp): ön-uçuş ort ≤ tur 1 B0 ön-uçuş ort "
                                  f"{B0_ONUCUS_ORT} + 0.27·0.3048 = {ust} → İNCELE. Yön kuralı YOK (TUR4-PLAN §1: A@T kaybetmesi öngörülüyor; "
                                  "P = süre bandı)"))
    n2, n3 = 2 + 2 * len(on), len(tam) * len(TAM4)
    return {
        "_aciklama": "ÖN-KAYIT (2026-10-25, deney-yürütücü, K4 tur 4 = H11; koşumdan ÖNCE, sonra DEĞİŞTİRİLMEZ). Kaynak: H11.md §1–§4, "
                     "TUR4-PLAN.md §1/§2/§6 (şef kararları Ş1–Ş7 onaylı). Duman ayrı kuyrukta (k4-tur4-duman). Düşen adaylar: "
                     + (", ".join(dus) if dus else "YOK") + ". B0 kolu 300–314'te YOK (Ş5); ebeveyn karşılaştırması C kolu ile "
                     "eşleştirilmiş (aynı seed). a2 bütün satırlar T_94 sınıfı → süre G ±%5 HER koşum kapıda. a3 kapısını kuyruk KOŞMAZ "
                     "(son aşama) → şef: beklenti_kontrol --asama 3 + `tur4-sure` (her koşum G ±%5) + tahlilci S0–S3. IRAKSAMA: aday "
                     "tamamen düşer (seed seçimi yok) — kuyruk `--ilk-hatada-dur` ile başlatılır; durunca `k4_kuyruk_uret.py tur4-devam` "
                     "kalan satırları (düşen aday hariç, aynı sıra) yeni kuyruğa yazar. kollar_farkli: aynı seed'de C/B/A ve sürüklenme "
                     "kolları farklı olmalı (plasebo yakalayıcı).",
        "metrik": "val_acc", "yon": "max", "_R": _r_blogu(K),
        "_sure_denetimi": _sure_denetimi4(K, (EBEVEYN, H11_EBEVEYN) + tur4_tam_kollari(())),
        "asama": {
            "2": {"aciklama": f"ÖN-UÇUŞ (900/901; N_dev dışı): SÜRÜKLENME s900 B0_ab94_surukleme [0.677, 0.707], H05_hl10_surukleme "
                              f"[0.706, 0.736] (±0.015) + {', '.join(on) if on else '(aday yok)'} × 900/901",
                  "kurallar": mek + [dict(_VAL_INCELE4), dict(_FARKLI), dict(_KOLLAR), _sure_g4(T94, "T_94")] + sur + on_k + [_min(n2)]},
            "3": {"aciklama": f"TAM ({n3} satır = {len(tam) // 3} aday × 3 G × 15 seed 300–314; N_dev'e girer), seed-öncelikli serpiştirme "
                              "(seed başına döndürülmüş). Kapı kuyrukta koşmaz",
                  "kurallar": mek + [dict(_VAL_INCELE4), dict(_FARKLI), dict(_KOLLAR), dict(_SURE_MEK)]
                  + [_h11_tavan_a3(a) for a in tam] + [_min(n3, "H11 kartı: 3 aday × 3 G × 15 seed (düşen aday hariç)")]},
        },
    }


# ── duman / devam / süre okuma ──
def _sure_g_ici(k, G):
    s = k["m"].get("egitim_sure_sn")
    return isinstance(s, (int, float)) and (1 - TOL) * G <= float(s) <= (1 + TOL) * G


def duman4_degerlendir(kok=WS, kuyruk=AD4_DUMAN):
    """Duman (k4-tur4-duman) + önceki k4-tur4* kuyruklarındaki H11 koşumları: ıraksayan aday → dus (kart S0); duman'da başka rc≠0 ya da
    süre G ±%5 dışı → hata (DUR). Duman yoksa None."""
    K = kosumlari_oku_tum(kok, lambda q: q == kuyruk)
    if not K:
        return None
    dus, hata, ok = [], [], []
    for k in K:
        taban = k["varyant"].replace("_duman", "")
        hc = h11_coz(taban)
        if hc is None:
            hata.append(f"{k['varyant']}: H11 duman satırı değil"); continue
        G = dict(G4)[hc[1]]
        if iraksadi_mi(k):
            dus.append(hc[0])
        elif k["rc"] != 0:
            hata.append(f"{taban}: rc={k['rc']} {k['neden']} → DUR + teşhis")
        elif not _sure_g_ici(k, G):
            hata.append(f"{taban}: egitim_sure_sn {k['m'].get('egitim_sure_sn')} G={G:g} ±%5 dışı → DUR (kalibrasyon/termal; kart)")
        else:
            ok.append(taban)
    eksik = [a for a in DUMAN4 if a not in ok and h11_coz(a)[0] not in dus and not any(h.startswith(a) for h in hata)]
    for k in kosumlari_oku_tum(kok, lambda q: q.startswith(AD4) and q != AD4_DUMAN):
        hc = h11_coz(k["varyant"])
        if hc and iraksadi_mi(k):
            dus.append(hc[0])
    return {"dus": sorted(set(dus), key=ADAY_SIRA.index), "hata": hata, "ok": ok, "eksik": eksik}


def tur4_hyp_metinleri(tablo):
    K, _ = kollar4(tablo)
    return {f"{a}.json": json.dumps(K[a]["hyp"], ensure_ascii=False, sort_keys=True, indent=2) + "\n" for a in tur4_tam_kollari(())}


H11_HYP_DIR = WS / "varyantlar" / "H11_birlesim" / "hyp"


def tur4_hyp_yaz(hedef=H11_HYP_DIR, kuru=False, kalibrasyon=KALIBRASYON):
    """varyantlar/H11_birlesim/hyp/<varyant>.json — kuyruktaki --hyp-json ile AYNI içerik (belgeleme + R üreticisi denetimi).
    Var olan dosya farklıysa ezilmez (Ret)."""
    hedef = Path(hedef)
    m = tur4_hyp_metinleri(tablo_yukle(kalibrasyon))
    plan, durum = [], {}
    for ad, metin in m.items():
        y = hedef / ad
        if y.exists():
            if y.read_text(encoding="utf-8") != metin:
                raise K3.Ret(f"{y} var ve üretilenden FARKLI — ezilmez (elle incele)")
            durum[ad] = "degismedi"
        else:
            durum[ad] = "yeni"
            plan.append((y, metin))
    if not kuru:
        for y, metin in plan:
            K3.atomik_yaz(y, metin)
    return durum


def tur4_duman(cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON):
    tablo = tablo_yukle(kalibrasyon)
    return _yaz(AD4_DUMAN, q_tur4_duman(tablo, py), beklenti_tur4_duman(tablo), cikti_dir, uzerine_yaz, kuru,
                {"kalibrasyon_sha256": tablo.sha256()})


def tur4(dus=None, cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON, ad=AD4, kok=WS):
    tablo = tablo_yukle(kalibrasyon)
    dd = duman4_degerlendir(kok)
    if dd is not None:
        if dd["hata"] or dd["eksik"]:
            raise K3.Ret(f"duman (k4-tur4-duman) temiz değil → DUR + teşhis: hata={dd['hata']} eksik={dd['eksik']}")
        if dus is not None and sorted(dus) != sorted(dd["dus"]):
            raise K3.Ret(f"--dus {sorted(dus)} duman/ön-uçuş sonucuyla ({dd['dus']}) uyuşmuyor (kart S0 mekanik; A'nın H04 geri "
                         "çekilmesi için önce şef kararı + yeni ad)")
        dus = dd["dus"]
    dus = tuple(sorted(dus or (), key=lambda h: ADAY_SIRA.index(h) if h in ADAY_SIRA else -1))
    not_ = ("duman sonucu: " + (f"düşen {list(dus)}" if dd is not None else
                                "YOK — varsayım: düşen aday yok; duman sonrası `tur4 --kuru` ile doğrula, aday düşerse `tur4 --ad k4-tur4-v2`"))
    return _yaz(ad, q_tur4(tablo, dus, py), beklenti_tur4(tablo, dus), cikti_dir, uzerine_yaz, kuru,
                {"dus": list(dus), "not": not_, "kalibrasyon_sha256": tablo.sha256()})


def beklenti_tur4_devam(tablo, satirlar, dus, kaynak_kuyruklar):
    mek = [dict(_SONLU), dict(_C100_ALT), dict(_C100_TAVAN), dict(_INCELE)]
    vs = sorted({j["varyant"] for j in satirlar}, key=lambda a: tur4_tam_kollari(()).index(a))
    return {"_aciklama": f"ÖN-KAYIT (K4 tur 4 DEVAM; üretim anı kalan koşumlardan ÖNCE): {', '.join(kaynak_kuyruklar)} kuyruğunun TAM "
                         f"aşamasının kalan {len(satirlar)} satırı, aynı sıra/komut. Düşen adaylar (kart S0, ıraksama; seed seçimi yok): "
                         f"{', '.join(dus) if dus else 'YOK'}. Tek aşama → kapı şef elle (beklenti_kontrol --asama 3 her iki kuyrukta + "
                         "tur4-sure).",
            "metrik": "val_acc", "yon": "max",
            "asama": {"3": {"aciklama": f"TAM DEVAM ({len(satirlar)} satır; N_dev'e girer)",
                            "kurallar": mek + [dict(_VAL_INCELE4), dict(_FARKLI), dict(_SURE_MEK)]
                            + ([dict(_KOLLAR)] if len(vs) > 1 else []) + [_h11_tavan_a3(a) for a in vs]
                            + [_min(len(satirlar), "kalan satır sayısı (H11 kartı 135'in düşen aday/biten koşum hariç kalanı)")]}}}


def tur4_devam(cikti_dir=WS / "kuyruk", uzerine_yaz=False, kuru=False, py=PY_VARSAYILAN, kalibrasyon=KALIBRASYON, ad=AD4_DEVAM, kok=WS):
    """Tam aşama durduğunda (--ilk-hatada-dur: ıraksama ya da başka rc≠0) KALAN a3 satırları: düşen aday (ıraksama) hariç, rc=0
    tamamlanmış (varyant, seed) hariç; rc≠0 ıraksama-dışı satırlar yeniden koşulur (tekrar; teşhis şefte). a2 tamamlanmamışsa → Ret."""
    tablo = tablo_yukle(kalibrasyon)
    dd = duman4_degerlendir(kok)
    if dd is None or dd["hata"] or dd["eksik"]:
        raise K3.Ret(f"duman (k4-tur4-duman) yok ya da temiz değil → devam üretilmez: {dd}")
    dus = tuple(dd["dus"])
    _dus4_dogrula(dus)
    R = kosumlari_oku_tum(kok, lambda q: q.startswith(AD4) and q != AD4_DUMAN)
    if not R:
        raise K3.Ret("k4-tur4* koşumu yok → devam değil, `tur4` kullan")
    a2 = {(k["varyant"], k["seed"]) for k in R if k["asama"] == 2 and k["rc"] == 0}
    eksik2 = [(j["varyant"], j["seed"]) for j in q_tur4(tablo, dus, py) if j["asama"] == 2 and (j["varyant"], int(j["seed"])) not in a2]
    if eksik2:
        raise K3.Ret(f"ön-uçuş (a2) tamamlanmamış: {eksik2} → devam değil; `tur4 --ad <yeni>` ile a2'den yeniden üret (tur 2 deseni)")
    bitti = {(k["varyant"], k["seed"]) for k in R if k["asama"] == 3 and k["rc"] == 0 and not iraksadi_mi(k)}
    tekrar = sorted({(k["varyant"], k["seed"]) for k in R if k["asama"] == 3 and k["rc"] != 0 and not iraksadi_mi(k)} - bitti)
    kalan = [j for j in q_tur4(tablo, (), py) if j["asama"] == 3 and j["aday"] not in dus
             and (j["varyant"], int(j["seed"])) not in bitti]          # ÖZGÜN sıra (k4-tur4) korunur; düşen aday süzülür
    if not kalan:
        raise K3.Ret("kalan satır yok (tam aşama bitmiş) → devam kuyruğu yazılmaz")
    kaynak = sorted({k["kuyruk"] for k in R})
    return _yaz(ad, kalan, beklenti_tur4_devam(tablo, kalan, dus, kaynak), cikti_dir, uzerine_yaz, kuru,
                {"dus": list(dus), "tekrar": [f"{v}/s{s}" for v, s in tekrar], "biten": len(bitti), "kaynak_kuyruklar": kaynak,
                 "not": f"düşen {list(dus)}; biten {len(bitti)}; yeniden koşulacak (rc≠0, ıraksama değil) {len(tekrar)}"})


def tur4_sure(kok=WS, kuyruk_sec=None):
    """H11 kartı: HER koşum egitim_sure_sn ∈ G ±%5 (rc=0). sure_gecerli=0 (termal askı) ayrıca işaretlenir."""
    kuyruk_sec = kuyruk_sec or (lambda q: q.startswith(AD4))
    out = []
    for k in kosumlari_oku_tum(kok, kuyruk_sec):
        if k["rc"] != 0:
            continue
        taban = k["varyant"].replace("_duman", "").replace("_surukleme", "")
        hc = h11_coz(taban)
        G = dict(G4)[hc[1]] if hc else T94
        out.append({"run": k["run"], "kuyruk": k["kuyruk"], "varyant": k["varyant"], "seed": k["seed"], "G": G,
                    "sure": k["m"].get("egitim_sure_sn"), "sure_gecerli": k["m"].get("sure_gecerli"), "gecerli": _sure_g_ici(k, G)})
    return out


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    u = sp.add_parser("uret")
    d = sp.add_parser("dogrulama")
    t2d = sp.add_parser("tur2-duman")
    t2 = sp.add_parser("tur2")
    d2 = sp.add_parser("dogrulama-tur2")
    t3d = sp.add_parser("tur3-duman")
    t3 = sp.add_parser("tur3")
    d3 = sp.add_parser("dogrulama-tur3")
    t4d = sp.add_parser("tur4-duman")
    t4 = sp.add_parser("tur4")
    t4v = sp.add_parser("tur4-devam")
    for x in (u, d, t2d, t2, d2, t3d, t3, d3, t4d, t4, t4v):
        x.add_argument("--kuru", action="store_true", help="hiçbir şey yazma; yalnız özet")
        x.add_argument("--uzerine-yaz", action="store_true")
        x.add_argument("--cikti-dir", default=str(WS / "kuyruk"))
        x.add_argument("--py", default=PY_VARSAYILAN)
        x.add_argument("--kalibrasyon", default=str(KALIBRASYON))
    d.add_argument("--h05-m", required=True, help="seçilen H05 seviyesi (0.25|0.5|2|4|10) ya da 'yok' (tarama ÖLDÜR)")
    d.add_argument("--h09-ablasyon", required=True, choices=["evet", "hayir"], help="evet yalnız H09 TUT ise (kart)")
    d.add_argument("--ad", default=AD_DOG)
    t2.add_argument("--dus", default=None, help="düşen seviyeler (virgüllü; duman sonucu varsa onunla AYNI olmalı)")
    t2.add_argument("--ad", default=AD2)
    d2.add_argument("--h05b-m", required=True, help="20|40|80|yok")
    d2.add_argument("--h08-lr", required=True, help="5.75|8.13|16.26|23|yok")
    d2.add_argument("--h02-ls", required=True, help="0|0.05|0.1|0.3|0.5|0.714|yok")
    d2.add_argument("--ad", default=AD2_DOG)
    t3.add_argument("--dus", default=None, help="düşen H04 seviyeleri (bellek; duman/ön-uçuş sonucu varsa onunla AYNI olmalı)")
    t3.add_argument("--ad", default=AD3)
    d3.add_argument("--h06-s", required=True, help="4|8|yok")
    d3.add_argument("--ad", default=AD3_DOG)
    t4.add_argument("--dus", default=None, help="düşen H11 adayları (harf, virgüllü: A,B,C; duman/ön-uçuş sonucu varsa onunla AYNI olmalı)")
    t4.add_argument("--ad", default=AD4)
    t4v.add_argument("--ad", default=AD4_DEVAM)
    t4h = sp.add_parser("tur4-hyp", help="varyantlar/H11_birlesim/hyp/*.json (kuyruk --hyp-json ile aynı) yaz/denetle")
    t4h.add_argument("--hedef", default=str(H11_HYP_DIR))
    t4h.add_argument("--kuru", action="store_true")
    t4s = sp.add_parser("tur4-sure", help="H11: HER koşum egitim_sure_sn ∈ G ±%5")
    t4s.add_argument("--kuyruk", default=None, help="tek kuyruk (varsayılan: k4-tur4* hepsi)")
    for kart in ("h05b", "h08", "h02", "h06"):
        sc = sp.add_parser(f"{kart}-sec")
        sc.add_argument("--dus", default="", help="kart kuralıyla önceden düşürülmüş seviyeler (virgüllü); seçimde yok sayılır, raporlanır")
    h = sp.add_parser("h05-sec")
    h.add_argument("--kuyruk", default=AD)
    s = sp.add_parser("sure-denetle")
    s.add_argument("--kuyruk", default=AD)
    s.add_argument("--asama", type=int, default=None)
    a = p.parse_args(argv)
    try:
        if a.komut == "uret":
            oz = uret(a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon)
        elif a.komut == "dogrulama":
            m = None if a.h05_m.lower() == "yok" else float(a.h05_m)
            oz = dogrulama(m, a.h09_ablasyon == "evet", a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon, a.ad)
        elif a.komut == "tur2-duman":
            oz = tur2_duman(a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon)
        elif a.komut == "tur2":
            dus = [x for x in a.dus.split(",") if x] if a.dus is not None else None
            oz = tur2(dus, a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon, a.ad)
            print(f"[tur2] {oz['not']}")
        elif a.komut == "dogrulama-tur2":
            secim = {k: (None if str(v).lower() == "yok" else seviye_ad(k, float(v)))
                     for k, v in (("H05b", a.h05b_m), ("H08", a.h08_lr), ("H02", a.h02_ls))}
            oz = dogrulama_tur2(secim, a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon, a.ad)
        elif a.komut == "tur3-duman":
            oz = tur3_duman(a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon)
        elif a.komut == "tur3":
            dus = [x for x in a.dus.split(",") if x] if a.dus is not None else None
            oz = tur3(dus, a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon, a.ad)
            print(f"[tur3] {oz['not']}")
        elif a.komut == "dogrulama-tur3":
            oz = dogrulama_tur3(None if a.h06_s.lower() == "yok" else seviye_ad3("H06", float(a.h06_s)), a.cikti_dir, a.uzerine_yaz,
                                a.kuru, a.py, a.kalibrasyon, a.ad)
        elif a.komut == "tur4-duman":
            oz = tur4_duman(a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon)
        elif a.komut == "tur4":
            dus = [x.strip().upper() for x in a.dus.split(",") if x.strip()] if a.dus is not None else None
            oz = tur4(dus, a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon, a.ad)
            print(f"[tur4] {oz['not']}")
        elif a.komut == "tur4-devam":
            oz = tur4_devam(a.cikti_dir, a.uzerine_yaz, a.kuru, a.py, a.kalibrasyon, a.ad)
            print(f"[tur4-devam] {oz['not']}" + (f"; tekrar: {oz['tekrar']}" if oz["tekrar"] else ""))
        elif a.komut == "tur4-hyp":
            for ad, dr in tur4_hyp_yaz(a.hedef, a.kuru).items():
                print(f"  {ad:<20} {dr}")
            print("KURU — hiçbir şey yazılmadı" if a.kuru else f"→ {a.hedef}")
            return 0
        elif a.komut == "tur4-sure":
            sec = (lambda q: q == a.kuyruk) if a.kuyruk else None
            r = tur4_sure(WS, sec)
            for x in r:
                print(f"  {x['varyant']:<22} s{x['seed']:<4} G={x['G']:<7g} süre={x['sure']}  sure_gecerli={x['sure_gecerli']}  "
                      f"{'GEÇERLİ' if x['gecerli'] else '±%5 DIŞI → yeniden kalibrasyon, karar ertelenir (H11)'}")
            dis = [x for x in r if not x["gecerli"]]
            print(f"{len(r)} koşum, {len(dis)} bant dışı")
            return 1 if dis else 0
        elif a.komut in ("h05b-sec", "h08-sec", "h02-sec", "h06-sec"):
            kart = {"h05b-sec": "H05b", "h08-sec": "H08", "h02-sec": "H02", "h06-sec": "H06"}[a.komut]
            dus = tuple(x for x in a.dus.split(",") if x)
            r = sec_tur3(kart, WS, dus) if kart == "H06" else sec_tur2(kart, WS, dus)
            karsi = (TUR3_KART if kart == "H06" else TUR2_KART)[kart][2]
            for ad, x, dlt, n in r["seviyeler"]:
                print(f"  {ad:<14} {x:<6g} D̄={100 * dlt:+.3f} pp  n={n}  (karşı kol {karsi})")
            if r["dusen"]:
                print(f"  düşen (kart kuralı; seçimde yok sayıldı): {r['dusen']}")
            print(f"KARAR {kart} (kart kuralı, mekanik): {r['karar']}" + (f"  eksik: {r['eksik']}" if r.get("eksik") else ""))
            return 0
        elif a.komut == "h05-sec":
            r = h05_sec(WS, a.kuyruk)
            for ad, m, dlt, n in r["seviyeler"]:
                print(f"  {ad:<12} m={m:<5g} Δ̄={100 * dlt:+.3f} pp  n={n}")
            print(f"KARAR (kart kuralı, mekanik): {r['karar']}" + (f"  eksik: {r['eksik']}" if r.get("eksik") else ""))
            if r.get("m") is not None:
                print(f'sonraki: "$PY" scripts/k4_kuyruk_uret.py dogrulama --h05-m {r["m"]:g} --h09-ablasyon <evet|hayir>')
            return 0
        else:
            for v, g in sure_denetle(WS, a.kuyruk, a.asama).items():
                print(f"  {v:<22} n={g['n']:<3} medyan={g['medyan']:.2f}  beklenen={g['beklenen_sn']:.2f} [{g['alt']:.2f}, {g['ust']:.2f}]"
                      f"  oran={g['oran']:.3f}  {'GEÇERLİ' if g['gecerli'] else '±%5 DIŞI → ' + g['seviye']}")
            return 0
    except (K3.Ret, BD.KalibrasyonHatasi, BD.ButceHatasi) as e:
        print(f"[k4_kuyruk_uret] REDDEDİLDİ (rc=2): {e}", file=sys.stderr)
        return 2
    for ad, v in oz["kuyruklar"].items():
        asa = ", ".join(f"a{k}={x['satir']}" for k, x in v["asama"].items())
        print(f"{ad:<18} {v['satir']:>3} satır ({asa})  N_dev katkısı {v['n_dev']}  ~{v['duvar_gpu_sa']:.2f} GPU-sa (duvar)  "
              f"kuyruk:{v['durum']}  beklenti:{v['beklenti_durum']}")
        for k, x in v["asama"].items():
            print(f"    a{k}: {x['satir']:>3} satır  N_dev {x['n_dev']:>3}  zamanlanan {x['zamanlanan_sa']:.3f} sa  duvar {x['duvar_gpu_sa']:.3f} GPU-sa")
    if "h09_hesapla" in oz:
        hh = oz["h09_hesapla"]
        print(f"H09 E (butce_doldurucu hesapla) = {hh['epoch']:.6f}, {hh['adim_toplam']} adım, beklenen {hh['beklenen_sure_sn']:.2f} s "
              f"(kart elle {H09_KART_E}; fark {hh['epoch'] - H09_KART_E:+.2e} ep, adım aynı mı: {math.ceil(87 * H09_KART_E) == hh['adim_toplam']})")
    print("KURU — hiçbir şey yazılmadı" if a.kuru else f"yazıldı → {a.cikti_dir} (BAŞLATILMADI)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

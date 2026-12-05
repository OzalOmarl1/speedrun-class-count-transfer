# -*- coding: utf-8 -*-
"""
n_dev_say.py — N_dev (geliştirme bütçesi) MEKANİK sayacı. ON-KAYIT-TASLAK §2.3 "N_dev sayım kuralı (şef, 2026-10-14,
B2-KURULUM §6-2)" birebir. torch İÇE AKTARILMAZ (yalnız stdlib); GPU'ya dokunmaz; runs/ salt-okunur taranır.

KURAL (sırayla uygulanır; bir koşum İLK takıldığı nedenle dışlanır, nedenler `dislanan`da sayılır):
  0. Tarama: WS/runs/* dizinleri (`kuyruklar/` hariç). Her dizin = bir (konfigürasyon × seed) değerlendirmesi; aynı varyant+seed'in
     tekrar dizinleri (`<kuyruk>-tekrar` kuyruğu; K3-PLAN §4 süre-geçersiz tekrarı) AYRI sayılır (tekrarlar DAHİL — tekilleştirme
     YOK). `tekrar` bayrağı yalnız bilgi içindir: kuyruk veya varyant adı `-tekrar` ile bitiyorsa.
  1. zaman      : başlangıç = config.json `baslangic` (yoksa dizin adının YYYYMMDD-HHMMSS öneki); [--baslangic, --bitis) dışında → hariç
                  (K3.5 başından mühüre kadar BAŞLAMIŞ koşumlar). Zaman okunamazsa `zaman_bilinmiyor`.
  2. ad deseni  : varyant ^KAL_ / ^KAL2_ (kalibrasyon), ^TES_ (K3 teşhis), ^B0_ab95v2 (K3 B0 yeniden), ^B2_ (B2'nin kendi koşumları),
                  ^R_FINAL (K5 final), ^B1_ (B1 = rakibin koşumu, bizim
                  geliştirmemiz değil; şef 2026-10-14) → hariç (--haric-varyant ile değişir). K3.5 sonrası başlamış diğer `k3-*` kuyruk
                  koşumları kural gereği SAYILIR ama uyarı basılır.
  3. ön-uçuş    : seed ∈ {900, 901} → hariç.
  4. K3 B0      : seed ∈ {0..4} VE (varyant ^B0_ VEYA kuyruk ^k3-b0) → hariç. Gerekçe: seed blokları ON-KAYIT §5'te çakışmaz
                  ("K3 B0 0–4 · ön-uçuş 900–901 · K4 tarama 100–104 · K4 doğrulama 200–214 · K4 ek/kural 300–399 · B2 3000+ ·
                  K5 1000+/2000+"); K3 B0 kolları K3-PLAN §2'de `B0_ab94|B0_ab94muon|B0_ab95|B0_ab96|B0_ab96faster` varyant
                  adlarıyla `k3-b0` kuyruğunda seed 0–4'te koşulur (kosum.py config.json: varyant/seed/kuyruk). K4 ebeveyn
                  koşumları AYNI varyant adını (`B0_ab94`) seed 100–104/200–214'te kullanır → ayırt edici seed bloğudur; varyant/
                  kuyruk koşulu, 0–4 seed'li ama B0 olmayan bir K4 koşumunu (blok ihlali; uyarı basılır) yanlışlıkla dışlamamak için
                  (kuyruk deseni ^k3-b0: k3-rep94/k3-b1 gibi diğer K3 kuyrukları B0 sayılmaz; onları zaman penceresi dışlar).
                  `k3-b0-tekrar` (K3 B0 süre tekrarı) da K3 B0'dır → hariç (ŞEF ONAYI 2026-10-14: K3 kalibrasyonu iki tarafa ortak
                  bilgi, tekrarları da öyle; "-tekrar DAHİL" kuralı YALNIZ K4 tekrarları içindir).
  5. damga      : .done yok → `damgasiz` (koşuyor/ölü; mühürde 0 olmalı — uyarı); .done rc ≠ 0 → `rc_sifir_degil` (çöken sayılmaz).
  6. meta       : meta.json `veri` = cifar100 ve `bolum` = val (rakip_kos/b1_kos biçimi: meta.veri = {"veri":..,"bolum":..};
                  düz biçim meta.veri="cifar100", meta.bolum="val" de kabul) → değilse `veri_degil` / `bolum_val_degil` / `meta_yok`.
  7. metrik     : metrics.json'da `val_acc` yoksa `val_acc_yok`.
  G ATAMASI     : (şef 2026-10-14) `sure_gecerli=0` (termal askı/başka süreç) koşumlar N_dev'e ve gpu_sa'ya SAYILIR ama G atamasından
                  (dev_sureler.json + --G dökümü) DIŞLANIR: askı süreyi şişirir, koşumu yanlış G'ye atar → oranlar yalnız geçerli
                  sürelerden. `sure_gecerli` alanı olmayan ve egitim_sure_sn'si olmayan/≤0 koşumlar da dışlanır. Dışlanan sayı/oran
                  `g_atama`'da; oran > %10 → uyarı. --G dökümünde `gpu_sa` = atanan koşumların duvarı; `gpu_sa_olcekli` = toplam gpu_sa'yı
                  G'lere atanan duvar oranında bölüştürür (toplamı N_dev GPU-saatine eşit; `ara --gpu-sa-hedef` için önerilen, B2 lehine).
  EK DAHİL     : (şef 2026-10-19, ON-KAYIT §2.3 "KAL2 bilgi asimetrisi"; cömertlik yönü) varyant ^KAL2_ koşumları (K3 KAL2 kalibrasyonu,
                  CIFAR-100 val doğrulukları K3.5'te okundu ve kart tasarımını etkiledi; B2 bu bilgiye erişmedi) zaman penceresinin
                  BAŞLANGICINDAN ve ad-deseni dışlamasından MUAF olarak SAYILIR (bitiş sınırı, ön-uçuş seed'i, damga, rc, meta
                  cifar100/val ve val_acc kuralları aynen uygulanır → Tiny/IN32 KAL2 satırları `veri_degil`, rc≠0 satırlar sayılmaz).
                  N_dev'e, gpu_sa'ya (.done:sure_sn) ve G atamasına (egitim_sure_sn, log-en yakın; sure_gecerli=1) sıradan koşum gibi
                  girer; `ek_dahil` bayrağı + `ek_dahil_n` / `ek_dahil_gpu_sa` raporlanır. K3 B0 seed (0–4) ve "K3.5 sonrası k3-*" uyarıları
                  bu koşumlar için basılmaz (seed 0, kuyruk k3-kal2 bilinen durum). --ek-dahil <regex> (tekrarlanabilir; varsayılanın
                  yerine geçer) / --ek-dahil-yok (eski kural). Varsayılan AÇIK: mühür sayımı bu eklemeyi unutamaz.
  TEST KİLİDİ   : zaman penceresindeki HER koşumun metrics.json'ında `test_*` anahtarı görülürse rc=3 (sayım yapılmaz). Tek istisna
                  CIFAR-10 resmî-test replikasyonu (meta veri=cifar10, bolum=test; K3-PLAN §1, kilitten muaf).

ÇIKTI: --cikti JSON (n_dev, gpu_sa = Σ .done:sure_sn / 3600, varyant dökümü, dışlananlar nedenleriyle, sayılan run_id'ler, kural
parametreleri, betik sha256, dev_sureler, g_atama) + --dev-sureler-cikti: DÜZ JSON liste [egitim_sure_sn, ...] (sayılan VE süresi
geçerli koşumların metrics.egitim_sure_sn'i; `b2_tpe.py pareto-pay --dev-sureler` girdisi biçimi). stdout: okunur özet.

  "$PY" $WS/scripts/n_dev_say.py --kok $WS --baslangic 2026-10-20T09:00:00 [--bitis <mühür ISO>] \
        [--G <½T94> <T94> <2T94>] [--cikti sonuclar/n_dev/n_dev.json] [--dev-sureler-cikti sonuclar/n_dev/dev_sureler.json]
  --G: G başına n + GPU-saati (pareto_pay ile aynı log-en-yakın atama) → `b2_tpe.py ara --gpu-sa-hedef` (G başına cömertlik).

Çıkış kodları: 0 tamam · 2 argüman/girdi hatası · 3 test metriği görüldü (kilit ihlali).
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
# 2026-10-19 (şef kararı #3): K3 kapanış koşumları açıkça dışlanır — KAL2_ (kalibrasyon v2), TES_ (K3-KAL-TESHIS), B0_ab95v2
# (B0_ab95 köprü-yapıntısı düzeltmesiyle yeniden; K3 B0 = ortak bilgi). Zaman penceresi zaten dışlar; bu, K3.5 sonrasına kayarsa emniyet.
VARSAYILAN_HARIC_VARYANT = (r"^KAL_", r"^B2_", r"^R_FINAL", r"^B1_", r"^KAL2_", r"^TES_", r"^B0_ab95v2")
# 2026-10-19 (şef kararı, K3.5 sonrası; ON-KAYIT §2.3): KAL2 CIFAR-100 val koşumları B2 lehine N_dev'e EKLENİR (pencere başı + ad
# deseninden muaf). ^KAL2_ dışlama listesinde KALIR: ek_dahil boşaltılırsa (--ek-dahil-yok) eski kural birebir geri gelir.
VARSAYILAN_EK_DAHIL = (r"^KAL2_",)
G_DISLAMA_UYARI_ORANI = 0.10   # G atamasından dışlanan pay bu oranı aşarsa uyarı (şef 2026-10-14)
VARSAYILAN_ONUCUS_SEED = (900, 901)
VARSAYILAN_K3B0_SEED = (0, 1, 2, 3, 4)
VARSAYILAN_K3B0_VARYANT = r"^B0_"
VARSAYILAN_K3B0_KUYRUK = r"^k3-b0"
NEDEN_SIRASI = ("config_yok", "zaman_bilinmiyor", "zaman_once", "zaman_sonra", "ad_deseni", "onucus_seed", "k3_b0",
                "damgasiz", "rc_sifir_degil", "meta_yok", "veri_degil", "bolum_val_degil", "val_acc_yok")


class SayimHatasi(Exception):
    def __init__(self, rc, neden):
        super().__init__(neden)
        self.rc = rc


def iso_oku(s, ad):
    """ISO zaman → saf (naive) yerel datetime. Saat dilimi verilmişse yerel saate çevrilir (config.json yerel saat yazar)."""
    try:
        d = datetime.fromisoformat(str(s).strip())
    except ValueError:
        raise SayimHatasi(2, f"{ad}: ISO zaman değil: {s!r} (ör. 2026-10-20T09:00:00)")
    if d.tzinfo is not None:
        d = d.astimezone().replace(tzinfo=None)
    return d


def json_oku(yol):
    try:
        return json.loads(Path(yol).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def kosum_zamani(d, cfg):
    if cfg and cfg.get("baslangic"):
        try:
            return iso_oku(cfg["baslangic"], "baslangic")
        except SayimHatasi:
            pass
    m = re.match(r"(\d{8}-\d{6})_", d.name)
    if m:
        return datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
    return None


def kosum_seed(d, cfg):
    s = (cfg or {}).get("seed")
    if s is None:
        m = re.search(r"_s(\d+)(?:-\d+)?$", d.name)
        s = m.group(1) if m else None
    try:
        return int(str(s))
    except (TypeError, ValueError):
        return None


def veri_bolum(meta):
    """meta.json → (veri, bolum). rakip_kos/b1_kos: meta['veri'] = {'veri','bolum',...}; düz biçim de kabul."""
    v = meta.get("veri")
    if isinstance(v, dict):
        return v.get("veri"), v.get("bolum", meta.get("bolum"))
    return v, meta.get("bolum")


def test_anahtarlari(m):
    return sorted(k for k in (m or {}) if isinstance(k, str) and k.startswith("test_"))


def say(kok, baslangic, bitis=None, haric_varyant=VARSAYILAN_HARIC_VARYANT, onucus_seed=VARSAYILAN_ONUCUS_SEED,
        k3b0_seed=VARSAYILAN_K3B0_SEED, k3b0_varyant=VARSAYILAN_K3B0_VARYANT, k3b0_kuyruk=VARSAYILAN_K3B0_KUYRUK, G=None,
        ek_dahil=VARSAYILAN_EK_DAHIL):
    """Sayım sözlüğü döndürür; test_* görülürse SayimHatasi(3). G verilirse G-nokta dökümü (g_dokum) eklenir.
    ek_dahil: varyant regex'leri — eşleşen koşumlar pencere BAŞLANGICI ve ad-deseni dışlamasından muaf sayılır (docstring EK DAHİL)."""
    kok = Path(kok)
    runs = kok / "runs"
    if not runs.is_dir():
        raise SayimHatasi(2, f"runs dizini yok: {runs}")
    t0 = iso_oku(baslangic, "--baslangic")
    t1 = iso_oku(bitis, "--bitis") if bitis else None
    if t1 is not None and t1 <= t0:
        raise SayimHatasi(2, f"--bitis ({t1}) --baslangic'tan ({t0}) sonra olmalı")
    haric_re = [re.compile(x) for x in haric_varyant]
    ek_re = [re.compile(x) for x in (ek_dahil or ())]
    k3v, k3k = re.compile(k3b0_varyant), re.compile(k3b0_kuyruk)
    onucus, k3s = set(int(x) for x in onucus_seed), set(int(x) for x in k3b0_seed)

    sayilan, dislanan, uyarilar, test_ihlal = [], {}, [], []

    def disla(neden, d, ek=""):
        dislanan.setdefault(neden, []).append(d.name + (f" ({ek})" if ek else ""))

    for d in sorted(p for p in runs.iterdir() if p.is_dir() and p.name != "kuyruklar"):
        cfg = json_oku(d / "config.json")
        if not isinstance(cfg, dict):
            disla("config_yok", d)
            continue
        varyant, kuyruk = str(cfg.get("varyant") or ""), str(cfg.get("kuyruk") or "")
        seed = kosum_seed(d, cfg)
        t = kosum_zamani(d, cfg)
        if t is None:
            disla("zaman_bilinmiyor", d)
            continue
        ek = any(r.search(varyant) for r in ek_re)
        if t < t0 and not ek:
            disla("zaman_once", d)
            continue
        if t1 is not None and t >= t1:
            disla("zaman_sonra", d)
            continue
        # --- pencere içi: test kilidi denetimi (adı/seed'i ne olursa olsun) ---
        meta = json_oku(d / "meta.json")
        met = json_oku(d / "metrics.json")
        done = json_oku(d / ".done")
        vb = veri_bolum(meta) if isinstance(meta, dict) else (None, None)
        tk = test_anahtarlari(met if isinstance(met, dict) else None)
        if isinstance(done, dict) and isinstance(done.get("metrics"), dict):
            tk = sorted(set(tk) | set(test_anahtarlari(done["metrics"])))
        if tk and not (vb == ("cifar10", "test")):
            test_ihlal.append(f"{d.name}: {tk} (meta veri/bolum={vb})")
        # --- dışlama kuralları (sırayla) ---
        hr = None if ek else next((r.pattern for r in haric_re if r.search(varyant)), None)
        if hr:
            disla("ad_deseni", d, hr)
            continue
        if seed is not None and seed in onucus:
            disla("onucus_seed", d)
            continue
        if seed is not None and seed in k3s and not ek:
            if k3v.search(varyant) or k3k.search(kuyruk):
                disla("k3_b0", d)
                continue
            uyarilar.append(f"{d.name}: seed {seed} K3 B0 bloğunda (0–4) ama varyant/kuyruk B0/k3 değil → SAYILDI (seed bloğu ihlali?)")
        if not isinstance(done, dict):
            disla("damgasiz", d)
            uyarilar.append(f"{d.name}: .done yok (koşuyor/ölü) — mühür sayımında olmamalı; `kosum.py durum --yetim-damgala`")
            continue
        if done.get("rc") != 0:
            disla("rc_sifir_degil", d, f"rc={done.get('rc')}")
            continue
        if not isinstance(meta, dict):
            disla("meta_yok", d)
            continue
        if vb[0] != "cifar100":
            disla("veri_degil", d, str(vb[0]))
            continue
        if vb[1] != "val":
            disla("bolum_val_degil", d, str(vb[1]))
            continue
        if not isinstance(met, dict) or "val_acc" not in met:
            disla("val_acc_yok", d)
            continue
        va = met.get("val_acc")
        if not (isinstance(va, (int, float)) and math.isfinite(float(va))):
            uyarilar.append(f"{d.name}: val_acc sonlu değil ({va!r}) — değerlendirme yapıldı, SAYILDI")
        if kuyruk.startswith("k3-") and not ek:
            uyarilar.append(f"{d.name}: K3 kuyruğu koşumu ({kuyruk}) K3.5 sonrası başlamış — şef denetlesin (kural gereği SAYILDI)")
        es = met.get("egitim_sure_sn")
        sayilan.append({"run_id": d.name, "varyant": varyant, "seed": seed, "kuyruk": kuyruk or None,
                        "tekrar": bool(kuyruk.endswith("-tekrar") or varyant.endswith("-tekrar")),
                        "baslangic": t.isoformat(timespec="seconds"), "duvar_sn": float(done.get("sure_sn") or 0.0),
                        "egitim_sure_sn": float(es) if isinstance(es, (int, float)) else None,
                        "sure_gecerli": met.get("sure_gecerli"), "ek_dahil": ek})

    if test_ihlal:
        raise SayimHatasi(3, "test_* metriği görüldü (K5 kilidi; N_dev sayımı yapılmadı):\n  " + "\n  ".join(test_ihlal))

    varyant_dokum = {}
    for s in sayilan:
        v = varyant_dokum.setdefault(s["varyant"], {"n": 0, "duvar_sn": 0.0, "seedler": [], "kuyruklar": [], "tekrar": 0})
        v["n"] += 1
        v["duvar_sn"] += s["duvar_sn"]
        v["seedler"].append(s["seed"])
        if s["kuyruk"] and s["kuyruk"] not in v["kuyruklar"]:
            v["kuyruklar"].append(s["kuyruk"])
        v["tekrar"] += int(s["tekrar"])
    for v in varyant_dokum.values():
        v["gpu_sa"] = v["duvar_sn"] / 3600.0
        v["seedler"].sort(key=lambda x: (x is None, x))
    g_neden = {"egitim_sure_yok": 0, "sure_gecersiz": 0, "sure_gecerli_yok": 0}
    for s in sayilan:
        s["g_uygun"] = g_uygunluk(s)
        if s["g_uygun"] != "uygun":
            g_neden[s["g_uygun"]] += 1
    dev_sureler = [s["egitim_sure_sn"] for s in sayilan if s["g_uygun"] == "uygun"]
    n_dis = len(sayilan) - len(dev_sureler)
    g_atama = {"uygun": len(dev_sureler), "dislanan": n_dis, **g_neden,
               "dislanan_oran": (n_dis / len(sayilan)) if sayilan else 0.0, "uyari_esigi": G_DISLAMA_UYARI_ORANI,
               "kural": "G atamasına yalnız sure_gecerli=1 ve egitim_sure_sn>0 koşumlar girer (N_dev/gpu_sa'ya hepsi sayılır)"}
    if n_dis:
        msg = (f"{n_dis}/{len(sayilan)} sayılan koşum (%{100 * g_atama['dislanan_oran']:.1f}) G atamasından dışlandı "
               f"(sure_gecersiz={g_neden['sure_gecersiz']}, sure_gecerli_yok={g_neden['sure_gecerli_yok']}, "
               f"egitim_sure_yok={g_neden['egitim_sure_yok']}); pareto oranları {len(dev_sureler)} geçerli süreden")
        if g_atama["dislanan_oran"] > G_DISLAMA_UYARI_ORANI:
            msg = f"G-ATAMA DIŞLAMA ORANI > %{100 * G_DISLAMA_UYARI_ORANI:.0f}: " + msg + " — termal/ölçüm sorunu, şef incelesin"
        uyarilar.append(msg)
    duvar = sum(s["duvar_sn"] for s in sayilan)
    ek_say = [s for s in sayilan if s["ek_dahil"]]
    g_dokum = g_ata(sayilan, G, duvar) if G else None
    return {
        "n_dev": len(sayilan),
        "gpu_sa": duvar / 3600.0,
        "duvar_sn_toplam": duvar,
        "tekrar_sayisi": sum(int(s["tekrar"]) for s in sayilan),
        "sure_gecersiz_sayisi": sum(1 for s in sayilan if s["sure_gecerli"] == 0),
        "ek_dahil_n": len(ek_say),
        "ek_dahil_gpu_sa": sum(s["duvar_sn"] for s in ek_say) / 3600.0,
        "varyant": dict(sorted(varyant_dokum.items())),
        "dislanan_sayi": {k: len(dislanan[k]) for k in NEDEN_SIRASI if k in dislanan},
        "dislanan": {k: dislanan[k] for k in NEDEN_SIRASI if k in dislanan},
        "uyarilar": uyarilar,
        "sayilan": sayilan,
        "dev_sureler": dev_sureler,
        "g_atama": g_atama,
        "g_dokum": g_dokum,
        "kural": {"kaynak": "ON-KAYIT-TASLAK §2.3 N_dev sayım kuralı (şef, 2026-10-14, B2-KURULUM §6-2)",
                  "kok": str(kok), "baslangic": t0.isoformat(timespec="seconds"),
                  "bitis": t1.isoformat(timespec="seconds") if t1 else None, "pencere": "[baslangic, bitis)",
                  "haric_varyant": list(haric_varyant), "onucus_seed": sorted(onucus), "k3b0_seed": sorted(k3s),
                  "k3b0_varyant": k3b0_varyant, "k3b0_kuyruk": k3b0_kuyruk, "neden_sirasi": list(NEDEN_SIRASI),
                  "ek_dahil": list(ek_dahil or ()),
                  "ek_dahil_kurali": "ek_dahil eşleşen koşumlar pencere başlangıcı ve ad-deseninden muaf; bitiş/ön-uçuş/damga/rc/"
                                     "meta(cifar100,val)/val_acc kuralları aynen; N_dev + gpu_sa + G atamasına girer (şef 2026-10-19)",
                  "gpu_sa_tanimi": "Σ .done:sure_sn (kosum.py duvar süresi) / 3600 — B2 ile aynı tanım"},
    }


def g_uygunluk(s):
    """G atamasına uygunluk: 'uygun' | 'egitim_sure_yok' | 'sure_gecersiz' (sure_gecerli=0) | 'sure_gecerli_yok' (alan yok/0-1 dışı)."""
    x = s.get("egitim_sure_sn")
    if x is None or not math.isfinite(x) or x <= 0:
        return "egitim_sure_yok"
    sg = s.get("sure_gecerli")
    if sg == 0 and not isinstance(sg, bool):
        return "sure_gecersiz"
    if sg != 1 or isinstance(sg, bool):
        return "sure_gecerli_yok"
    return "uygun"


def g_ata(sayilan, G, toplam_duvar=None):
    """G'ye UYGUN (g_uygunluk) her sayılan koşumu egitim_sure_sn'sine log-ölçekte EN YAKIN G noktasına atar (eşitlikte küçük
    bütçe) — b2_tpe.pareto_pay ile AYNI kural (test_n_dev bunu pareto-pay çıktısıyla karşılaştırır). G başına n, atanan duvarın
    GPU-saati (`gpu_sa`) ve toplam N_dev GPU-saatinin atanan-duvar oranında bölüşümü (`gpu_sa_olcekli`; dışlanan koşumların
    saatleri de B2'ye verilir) → `b2_tpe.py ara --gpu-sa-hedef` (G başına cömertlik) girdisi."""
    G = [float(g) for g in G]
    if sorted(G) != G or len(set(G)) != len(G) or G[0] <= 0:
        raise SayimHatasi(2, "--G kesin artan pozitif olmalı")
    out = [{"G": g, "n": 0, "duvar_sn": 0.0, "gpu_sa": 0.0} for g in G]
    atanamayan = 0
    for s in sayilan:
        if g_uygunluk(s) != "uygun":
            atanamayan += 1
            continue
        x = s["egitim_sure_sn"]
        uz = [abs(math.log(x) - math.log(g)) for g in G]
        i = min(range(len(G)), key=lambda j: (round(uz[j], 12), j))
        out[i]["n"] += 1
        out[i]["duvar_sn"] += s["duvar_sn"]
    atanan = sum(o["duvar_sn"] for o in out)
    top = atanan if toplam_duvar is None else float(toplam_duvar)
    for o in out:
        o["gpu_sa"] = o["duvar_sn"] / 3600.0
        o["gpu_sa_olcekli"] = (top * o["duvar_sn"] / atanan / 3600.0) if atanan > 0 else 0.0
    return {"noktalar": out, "atanamayan": atanamayan,
            "kural": "log-en yakın G, eşitlikte küçük (b2_tpe.pareto_pay ile aynı); yalnız sure_gecerli=1 koşumlar"}


def sha256(yol):
    return hashlib.sha256(Path(yol).read_bytes()).hexdigest()


def atomik_json(yol, veri):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, yol)


def ozet_yaz(r, cikti, ds_cikti):
    k = r["kural"]
    print(f"N_dev SAYIMI  pencere [{k['baslangic']}, {k['bitis'] or 'açık (mühür verilmedi — ARA sayım)'})  kök {k['kok']}")
    print(f"  N_dev = {r['n_dev']}   (tekrar dahil: {r['tekrar_sayisi']}; süre-geçersiz: {r['sure_gecersiz_sayisi']})")
    print(f"  geliştirme GPU-saati = {r['gpu_sa']:.3f} sa  (Σ .done:sure_sn = {r['duvar_sn_toplam']:.1f} sn)")
    print(f"  ek dahil ({', '.join(k['ek_dahil']) or 'YOK'}; şef 2026-10-19, B2 lehine): n={r['ek_dahil_n']}  "
          f"gpu_sa={r['ek_dahil_gpu_sa']:.3f}")
    if r["varyant"]:
        print("  varyant dökümü:")
        for v, d in r["varyant"].items():
            print(f"    {v:<40} n={d['n']:<4} gpu_sa={d['gpu_sa']:.3f}  tekrar={d['tekrar']}  kuyruk={','.join(d['kuyruklar'])}")
    if r["dislanan_sayi"]:
        print("  dışlanan: " + ", ".join(f"{a}={n}" for a, n in r["dislanan_sayi"].items()))
    for u in r["uyarilar"]:
        print(f"  UYARI: {u}")
    if r.get("g_dokum"):
        print("  G-nokta dökümü (egitim_sure_sn → log-en yakın G):")
        for o in r["g_dokum"]["noktalar"]:
            print(f"    G={o['G']:<8g} n={o['n']:<4} gpu_sa={o['gpu_sa']:.3f}  ölçekli={o['gpu_sa_olcekli']:.3f}   "
                  f"(→ ara --gpu-sa-hedef {o['gpu_sa_olcekli']:.3f})")
        if r["g_dokum"]["atanamayan"]:
            print(f"    atanamayan (süre geçersiz/yok; N_dev'e sayıldı): {r['g_dokum']['atanamayan']}")
    ga = r["g_atama"]
    print(f"  dev_sureler: {len(r['dev_sureler'])} değer (G atamasından dışlanan {ga['dislanan']}, %{100 * ga['dislanan_oran']:.1f}) "
          f"→ {ds_cikti}")
    print(f"  ayrıntı → {cikti}")
    print(f"  sonraki: b2_tpe.py pareto-pay --n-b2 {r['n_dev']} --dev-sureler {ds_cikti} --G <½T94> <T94> <2T94>")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=str(WS), help="deney workspace kökü ($WS)")
    p.add_argument("--baslangic", required=True, help="K3.5 başlangıcı (ISO; dahil)")
    p.add_argument("--bitis", default=None, help="mühür anı (ISO; hariç). Verilmezse açık uçlu ARA sayım")
    p.add_argument("--cikti", default=None, help="sayım JSON (varsayılan <kok>/sonuclar/n_dev/n_dev.json)")
    p.add_argument("--dev-sureler-cikti", default=None, help="pareto-pay girdisi (varsayılan <cikti dizini>/dev_sureler.json)")
    p.add_argument("--haric-varyant", action="append", default=None,
                   help=f"varyant regex (tekrarlanabilir; verilirse varsayılanın YERİNE geçer): {list(VARSAYILAN_HARIC_VARYANT)}")
    p.add_argument("--onucus-seed", type=int, nargs="+", default=list(VARSAYILAN_ONUCUS_SEED))
    p.add_argument("--k3b0-seed", type=int, nargs="+", default=list(VARSAYILAN_K3B0_SEED))
    p.add_argument("--k3b0-varyant", default=VARSAYILAN_K3B0_VARYANT)
    p.add_argument("--k3b0-kuyruk", default=VARSAYILAN_K3B0_KUYRUK)
    p.add_argument("--ek-dahil", action="append", default=None,
                   help=f"varyant regex (tekrarlanabilir; verilirse varsayılanın YERİNE): pencere başı + ad deseninden muaf SAYILIR "
                        f"(varsayılan {list(VARSAYILAN_EK_DAHIL)}; şef 2026-10-19)")
    p.add_argument("--ek-dahil-yok", action="store_true", help="ek dahil kuralını kapat (2026-10-19 öncesi kural; yalnız denetim)")
    p.add_argument("--G", type=float, nargs="+", default=None,
                   help="bütçe ızgarası sn (½T94 T94 2T94): G başına n ve geliştirme GPU-saati (--gpu-sa-hedef girdisi)")
    a = p.parse_args(argv)
    kok = Path(a.kok)
    cikti = Path(a.cikti) if a.cikti else kok / "sonuclar" / "n_dev" / "n_dev.json"
    ds_cikti = Path(a.dev_sureler_cikti) if a.dev_sureler_cikti else cikti.parent / "dev_sureler.json"
    if a.ek_dahil_yok and a.ek_dahil:
        print("[n_dev_say] DURDU rc=2: --ek-dahil ile --ek-dahil-yok birlikte verilemez", file=sys.stderr)
        return 2
    ek = () if a.ek_dahil_yok else tuple(a.ek_dahil or VARSAYILAN_EK_DAHIL)
    try:
        r = say(kok, a.baslangic, a.bitis, tuple(a.haric_varyant or VARSAYILAN_HARIC_VARYANT), a.onucus_seed,
                a.k3b0_seed, a.k3b0_varyant, a.k3b0_kuyruk, a.G, ek_dahil=ek)
    except SayimHatasi as e:
        print(f"[n_dev_say] DURDU rc={e.rc}: {e}", file=sys.stderr)
        return e.rc
    except re.error as e:
        print(f"[n_dev_say] DURDU rc=2: regex hatası: {e}", file=sys.stderr)
        return 2
    r["zaman"] = datetime.now().isoformat(timespec="seconds")
    r["betik_sha256"] = sha256(__file__)
    r["dev_sureler_dosya"] = str(ds_cikti)
    atomik_json(cikti, r)
    atomik_json(ds_cikti, r["dev_sureler"])   # düz liste = pareto-pay --dev-sureler biçimi
    ozet_yaz(r, cikti, ds_cikti)
    return 0


if __name__ == "__main__":
    sys.exit(main())

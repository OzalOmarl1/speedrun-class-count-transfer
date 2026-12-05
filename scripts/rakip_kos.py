# -*- coding: utf-8 -*-
"""
rakip_kos.py — airbench CIFAR-K portları için METRİK KÖPRÜSÜ (rakip koduna dokunmaz; R2).

Tek süreç = tek seed = tek ölçülen koşum (airbench issue #2: koşumlar arası durum sızıntısı yok). Akış:
  1) TEST KİLİDİ: --bolum test, veri ≠ cifar10 ve WS/sonuclar/TEST_KILIDI_ACIK yoksa REDDEDER (rc=3), veri okunmadan.
  2) Cihaz AÇIKÇA: --cihaz cuda → CUDA yoksa rc=4 (sessiz CPU düşüşü yok). --cihaz cpu → CUDA_VISIBLE_DEVICES=""
     torch importundan önce, torch.set_num_threads(--threads), Windows BelowNormal öncelik; sonda CUDA'ya
     dokunulmadığı doğrulanır (dokunulduysa rc=5).
  3) Port modülü (varyantlar/ortak/<betik>.py) içe aktarılır, hyp override (--hyp-json) uygulanır.
     --varyant <yol>: port yerine varyantlar/ altındaki bir varyant portu (ör. varyantlar/H05_headlr/airbench94_headlr.py)
     içe aktarılır; --betik ebeveyn ailesini/rakip dosyasını verir. Yol + sha256 metrics.json/meta.json'a yazılır.
  4) --isinma: rastgele etiketli ısınma koşusu (airbench'in `main('warmup')` yaklaşımı; cudnn.benchmark/derleme).
  5) Ölçülen koşum: rakibin main()'i aynen; süre = rakibin kendi CUDA-event toplamı (whitening init + eğitim
     epoch'ları + final TTA; epoch-içi değerlendirme hariç — rakip tanımı). CPU'da perf_counter, sure_gecerli=0.
  6) {RUN_DIR}/metrics.json (düz sözlük; standart koşum sözleşmesi), meta.json (metin alanları), preds.pt
     (test koşumunda preds_test.pt), progress.json (epoch başına; kosum.py --kural okur).

BELLEK ÖLÇÜMÜ ve TEŞHİS BAYRAKLARI (rakip/K3-KAL-TESHIS.md, 2026-10-19):
  · Her CUDA koşumunda metrics'e yalnız ÖLÇÜM alanları eklenir: gpu_bellek_ayrilan_tepe_mb (max_memory_reserved),
    gpu_bellek_tahsis_bas_mb / gpu_bellek_ayrilan_bas_mb (ölçülen koşum başında = ısınmadan kalan), gpu_bos_bas_mb /
    gpu_bos_son_mb / gpu_toplam_mb (cudaMemGetInfo), cudnn_benchmark (0/1). Hepsi zamanlanan bölgenin DIŞINDA okunur.
  · ISINMA BIRAKMA — VARSAYILAN AÇIK (şef kararı 2026-10-19 #2; ON-KAYIT §8). `--isinma-birak` geriye uyum için kabul edilir
    (etkisiz, zaten açık); eski köprü davranışını (tarihsel K3 kayıtlarının yeniden üretimi) yalnız `--isinma-tut` verir.
    Ne yapar: ısınmadan sonra port P6'nın tuttuğu ısınma yerellerini (_po.SON: ısınmanın
    train/test yükleyicileri = veri tensörleri, model, optimizatör, lookahead) bırakır + gc.collect(). Rakibin kendi
    __main__'inde main('warmup')'un yerelleri dönüşte serbest kalır; köprü P6 yüzünden ölçülen koşum boyunca GPU'da
    tutuyordu (CIFAR ~1.1 GiB, Tiny ~2.2 GiB). empty_cache ÇAĞRILMAZ (rakipte de yok: serbest bloklar önbellekte kalır).
  · --teshis-cudnn-benchmark {0,1}: port içe aktarıldıktan sonra torch.backends.cudnn.benchmark'ı ayarlar (yalnız teşhis).
  · --teshis-bellek-iz: (CUDA) epoch sonlarında {RUN_DIR}/bellek_iz.jsonl (allocated/reserved/tepe/mem_get_info) ve ölçülen
    koşum boyunca arka plan iş parçacığıyla {RUN_DIR}/donanim_iz.jsonl (typeperf: Windows 'GPU Process Memory' kendi
    PID'imiz Dedicated/Shared Usage + 'GPU Adapter Memory'; nvidia-smi: bellek, SM saati, güç, sıcaklık, saat-olay
    nedenleri, PCIe). Yalnız teşhis koşumları (TES_*) içindir; kalibrasyon/bütçe koşumlarında kullanılmaz.

HEDEF-VAL GİZLİLİĞİ `--dogruluk-gizle` (şef kararı 2026-10-19; ON-KAYIT §1 "hedef val'i hiçbir karar için okunmaz"):
  değerlendirme (epoch-içi + final TTA) AYNEN koşar (t_sabit ölçümü için şart; zamanlanan bölge değişmez), ama
  · metrics.json'a <on>_acc/_acc_notta/_nll/_ece, alt_grup, acc_preds_yeniden YAZILMAZ → "dogruluk_gizli": true +
    "saglik_ok": (TTA doğruluğu > 0.02 = şans üstü) — sayı yazılmaz; ölçüm-dışı infer/preds.pt ATLANIR;
  · progress.json'a doğruluk/kayıp yazılmaz; yerine "kayip_nan": 0.0 (eğitim kaybı sonlu) / NaN (değilse → kosum nan_kes keser);
  · stdout: rakibin epoch tablosunda (ısınma dahil) adında acc/loss geçen sütunlar '***'; epoch ve ZAMAN sütunları aynen
    (butce_doldurucu.epoch_sureleri ayrıştırmaya devam eder); köprünün son özet satırında doğruluklar '***'.
YALNIZ KONSOL MASKESİ `--konsol-maske` (B2-hedef Tiny, şef kararı 2026-10-19): doğruluk YALNIZ metrics.json'da (optuna sürücüsü
  okur); stdout/progress `--dogruluk-gizle` gibi maskeli, preds.pt yazılmaz; metrics'te ilk anahtarlar doğruluk-dışıdır
  ("dogruluk_konsol_maskeli", süre, adım …; val_* EN SONDA) → kosum.py'nin BİTTİ özeti (ilk 6 anahtar) doğruluk göstermez.

Örnek (kuyruk satırı; K3 GPU kapısı açılınca):
  python SK/kosum.py --kok WS --varyant rep94 --seed 0 -- \
     python WS/scripts/rakip_kos.py --betik airbench94 --veri cifar10 --bolum test --seed 0 \
       --cihaz cuda --isinma --cikti {RUN_DIR}
"""
import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
ORTAK = WS / "varyantlar" / "ortak"
RAKIP = WS / "rakip" / "cifar10-airbench"
KILIT = WS / "sonuclar" / "TEST_KILIDI_ACIK"
BETIKLER = {  # köprü adı → (port modülü, rakip dosyası, aile)
    "airbench94": ("airbench94", "legacy/airbench94.py", "legacy"),
    "airbench95": ("airbench95", "legacy/airbench95.py", "legacy"),
    "airbench96": ("airbench96", "legacy/airbench96.py", "legacy"),
    "airbench94_muon": ("airbench94_muon", "airbench94_muon.py", "muon"),
    "airbench96_faster": ("airbench96_faster", "airbench96_faster.py", "faster"),
}
VERILER = ["cifar10", "cifar100", "tinyimagenet32", "imagenet32_100"]
TTA_GORUNUM = {0: 1, 1: 2, 2: 6}  # infer(): basic / mirror / mirror+translate ileri geçiş sayısı


def simdi():
    return datetime.now().isoformat(timespec="seconds")


def atomik_json(yol, veri):
    yol = Path(yol)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, yol)


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rakip_commit():
    try:
        return (RAKIP / ".git" / "HEAD").read_text().strip()
    except OSError:
        return "?"


def dusuk_oncelik():
    if platform.system() == "Windows":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS


def arguman(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--betik", required=True, choices=sorted(BETIKLER))
    p.add_argument("--veri", required=True, choices=VERILER)
    p.add_argument("--bolum", required=True, choices=["val", "test"])
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--cihaz", required=True, choices=["cuda", "cpu"])
    p.add_argument("--cikti", required=True, help="RUN_DIR (kosum.py {RUN_DIR})")
    p.add_argument("--hyp-json", default=None, help="hyp override: JSON dosya yolu ya da satır içi JSON")
    p.add_argument("--varyant", default=None,
                   help="varyant portu: WS'ye göre (ya da mutlak) .py yolu, varyantlar/<H..>/ altında (ortak/ ve rakip/ "
                        "dışında); --betik ebeveynin ailesini/rakip dosyasını belirler. Verilmezse davranış aynı.")
    p.add_argument("--isinma", action="store_true", help="ölçümden önce rastgele etiketli ısınma koşusu")
    p.add_argument("--isinma-epoch", type=float, default=None,
                   help="ısınma koşusunun epoch'u (varsayılan: ölçülen koşumla aynı = rakip davranışı)")
    p.add_argument("--egitim-kumesi", choices=["split", "tam"], default=None,
                   help="test koşumunda eğitim kümesi (veri≠cifar10 için ZORUNLU; ön kayıtta sabitlenir)")
    p.add_argument("--norm", choices=["kaynak", "egitim"], default=None,
                   help="normalizasyon: kaynak=rakibin CIFAR-10 sabitleri; egitim=eğitim alt kümesinden "
                        "(varsayılan: her veri için kaynak — B0 naif port; egitim yalnız açıkça verilirse)")
    p.add_argument("--derle", action="store_true", help="torch.compile (muon/faster rakipte açık; Windows'ta triton gerekir)")
    p.add_argument("--veri-kok", default=None)
    p.add_argument("--split-json", default=None)
    p.add_argument("--threads", type=int, default=2, help="CPU yolunda torch iş parçacığı (hafif mod: 2)")
    p.add_argument("--termal-log", default=None)
    p.add_argument("--termal-bekle-sn", type=float, default=25.0)
    p.add_argument("--isinma-birak", action="store_true",
                   help="geriye uyum: ısınma yerellerini bırakmak artık VARSAYILAN (şef kararı 2026-10-19); bayrak etkisiz")
    p.add_argument("--isinma-tut", action="store_true",
                   help="ESKİ köprü davranışı: ısınma yerellerini (_po.SON) ölçülen koşum boyunca TUT (yalnız tarihsel K3 "
                        "kayıtlarının yeniden üretimi; --isinma-birak ile birlikte verilemez)")
    p.add_argument("--dogruluk-gizle", action="store_true",
                   help="hedef-val gizliliği: değerlendirme koşar ama doğruluk/kayıp hiçbir çıktıya yazılmaz (saglik_ok yazılır)")
    p.add_argument("--konsol-maske", action="store_true",
                   help="B2-hedef: doğruluk yalnız metrics.json'da (sonda); stdout/progress maskeli, preds.pt yok")
    p.add_argument("--teshis-cudnn-benchmark", type=int, choices=[0, 1], default=None,
                   help="TEŞHİS: torch.backends.cudnn.benchmark'ı port içe aktarıldıktan sonra ayarla (varsayılan: portun değeri)")
    p.add_argument("--teshis-bellek-iz", action="store_true",
                   help="TEŞHİS (CUDA): bellek_iz.jsonl (epoch sonu) + donanim_iz.jsonl (typeperf/nvidia-smi arka plan örneklemesi)")
    p.add_argument("--teshis-iz-aralik-sn", type=float, default=2.0)
    a = p.parse_args(argv)
    if a.isinma_birak and a.isinma_tut:
        p.error("--isinma-birak ile --isinma-tut birlikte verilemez")
    if a.dogruluk_gizle and a.konsol_maske:
        p.error("--dogruluk-gizle ile --konsol-maske birlikte verilemez (gizle zaten daha sıkı)")
    a.isinma_birak = not a.isinma_tut          # etkin değer (varsayılan AÇIK)
    return a


GIZLI = "***"


def gizli_degiskenler(variables, sutunlar):
    """--dogruluk-gizle: rakibin print_training_details'ine giden yerellerin KOPYASI; adında acc/loss geçen günlük sütunları
    '***' (str → rakip str() basar). Epoch/run/zaman sütunları dokunulmaz. Orijinal yereller değişmez."""
    v = dict(variables)
    for c in sutunlar:
        k = c.strip()
        if ("acc" in k or "loss" in k) and v.get(k) is not None:
            v[k] = GIZLI
    return v


def bellek_durumu(torch):
    """CUDA bellek anlık görüntüsü (MiB). Senkron/ayırma yapmaz; zamanlanan bölgenin dışında çağrılır."""
    c = torch.cuda
    bos, top = c.mem_get_info()
    return {"tahsis_mb": c.memory_allocated() / 2**20, "ayrilan_mb": c.memory_reserved() / 2**20,
            "tahsis_tepe_mb": c.max_memory_allocated() / 2**20, "ayrilan_tepe_mb": c.max_memory_reserved() / 2**20,
            "bos_mb": bos / 2**20, "toplam_mb": top / 2**20}


NVSMI_ALANLAR = ("memory.used,memory.total,clocks.sm,power.draw,temperature.gpu,utilization.gpu,"
                 "clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,"
                 "clocks_event_reasons.hw_slowdown,pcie.link.gen.gpucurrent,pcie.link.width.current")


def typeperf_ayristir(metin, pid):
    """typeperf -sc 1 CSV çıktısı → {'surec_ozel_mb','surec_paylasim_mb','adaptor': {luid: {'ozel_mb','paylasim_mb'}}}.
    Kendi PID'imizin bütün luid örnekleri toplanır. Ayrıştırılamazsa None."""
    import csv
    import io
    satirlar = [r for r in csv.reader(io.StringIO(metin)) if r]
    if len(satirlar) < 2:
        return None
    bas, deg = satirlar[0], satirlar[1]
    out = {"surec_ozel_mb": 0.0, "surec_paylasim_mb": 0.0, "adaptor": {}}
    for ad, v in zip(bas[1:], deg[1:]):
        try:
            x = float(v) / 2**20
        except ValueError:
            continue
        tur = "ozel" if ad.endswith("Dedicated Usage") else "paylasim" if ad.endswith("Shared Usage") else None
        if tur is None:
            continue
        if "GPU Process Memory(pid_%d_" % pid in ad:
            out[f"surec_{tur}_mb"] += x
        elif "GPU Adapter Memory(" in ad:
            luid = ad.split("GPU Adapter Memory(", 1)[1].split(")", 1)[0]
            out["adaptor"].setdefault(luid, {})[f"{tur}_mb"] = x
    return out


class DonanimIz:
    """TEŞHİS arka plan örnekleyicisi (--teshis-bellek-iz): her `aralik` sn'de typeperf (Windows GPU bellek sayaçları) +
    nvidia-smi sorgusu → donanim_iz.jsonl. Alt süreçler GPU'da hesap bağlamı açmaz; GIL'i yalnız ayrıştırmada tutar."""

    def __init__(self, yol, aralik=2.0):
        import threading
        self.yol, self.aralik, self.pid = Path(yol), float(aralik), os.getpid()
        self.dur = threading.Event()
        self.t = threading.Thread(target=self._dongu, daemon=True)

    def _ornek(self):
        kayit = {"zaman": time.time()}
        tp = [f"\\GPU Process Memory(pid_{self.pid}*)\\Dedicated Usage", f"\\GPU Process Memory(pid_{self.pid}*)\\Shared Usage",
              "\\GPU Adapter Memory(*)\\Dedicated Usage", "\\GPU Adapter Memory(*)\\Shared Usage"]
        try:
            r = subprocess.run(["typeperf", *tp, "-sc", "1"], capture_output=True, text=True, timeout=20)
            kayit["wddm"] = typeperf_ayristir("\n".join(s for s in r.stdout.splitlines() if s.startswith('"')), self.pid)
        except Exception as e:  # teşhis: sayaç yoksa koşum bozulmaz
            kayit["wddm_hata"] = str(e)[:200]
        try:
            r = subprocess.run(["nvidia-smi", f"--query-gpu={NVSMI_ALANLAR}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
            kayit["nvsmi"] = dict(zip(NVSMI_ALANLAR.split(","), [x.strip() for x in r.stdout.strip().split(",")]))
        except Exception as e:
            kayit["nvsmi_hata"] = str(e)[:200]
        return kayit

    def _dongu(self):
        while not self.dur.is_set():
            t0 = time.time()
            k = self._ornek()
            try:
                with open(self.yol, "a", encoding="utf-8") as f:
                    f.write(json.dumps(k, ensure_ascii=False) + "\n")
            except OSError:
                pass
            self.dur.wait(max(0.0, self.aralik - (time.time() - t0)))

    def baslat(self):
        self.t.start()
        return self

    def durdur(self):
        self.dur.set()
        self.t.join(timeout=30)


def hyp_oku(s):
    if not s:
        return {}
    s = s.strip()
    if s.startswith("{"):
        return json.loads(s)
    return json.loads(Path(s).read_text(encoding="utf-8"))


def varyant_yolu(s):
    """--varyant doğrulaması (torch importundan önce): .py, var, WS/varyantlar/<alt>/ altında, ortak/ değil; modül adı
    ortak port/yardımcı adlarıyla çakışmaz. Geçersizse ValueError."""
    y = Path(s)
    y = (y if y.is_absolute() else WS / y).resolve()
    kok = (WS / "varyantlar").resolve()
    if y.suffix != ".py" or not y.is_file():
        raise ValueError(f"varyant dosyası yok ya da .py değil: {y}")
    if kok not in y.parents or y.parent == kok or ORTAK.resolve() in y.parents or y.parent == ORTAK.resolve():
        raise ValueError(f"varyant WS/varyantlar/<varyant_dizini>/ altında olmalı (ortak/ portları --betik ile seçilir): {y}")
    yasak = {v[0] for v in BETIKLER.values()} | {p.stem for p in ORTAK.glob("*.py")}
    if y.stem in yasak:
        raise ValueError(f"varyant modül adı ortak modüllerle çakışıyor: {y.stem}")
    return y


def varyant_yukle(yol):
    """Varyant portunu dosya yolundan modül olarak yükler (ad = dosya kökü)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(yol.stem, yol)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[yol.stem] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(yol.stem, None)
        raise
    return mod


def gpu_baska_surecler(_cikti=None):
    """GPU'yu paylaşan başka HESAP süreçleri (kendi PID'imiz hariç). Sorgu/ayrıştırma başarısızsa None.

    nvidia-smi süreç tablosunun Type sütunu okunur. Windows WDDM'de masaüstü uygulamaları (Edge WebView, Terminal,
    SearchHost...) `C+G`/`G` olarak listelenir; ekran bileşimcisinin bağlamıdır, eğitim yükü değildir (K3 §0.2,
    2026-10-18: boşta 14 adet C+G, hepsi 'N/A' bellek). Rakip sayılan: Type `C` (saf CUDA bağlamı; ör. başka bir
    python eğitimi) ya da tipi ne olursa olsun adında python/kosum geçen süreç (muhafazakâr).
    `--query-compute-apps` tipi vermediği ve C+G'leri de döndürdüğü için kullanılmaz (eski davranış: her koşum
    sure_gecerli=0)."""
    if _cikti is None:
        try:
            r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        except Exception:
            return None
        if r.returncode != 0:
            return None
        _cikti = r.stdout
    satirlar = _cikti.splitlines()
    try:
        i = next(k for k, s in enumerate(satirlar) if "Processes:" in s)
    except StopIteration:
        return None
    digerleri, tablo_basladi = [], False
    for s in satirlar[i + 1:]:
        if s.startswith("|=="):
            tablo_basladi = True
            continue
        if not tablo_basladi or not s.startswith("|"):
            continue
        p = s.strip("| ").split()
        if len(p) < 6 or not p[3].isdigit():
            continue                                    # "No running processes found" vb.
        pid, tip, ad = int(p[3]), p[4], " ".join(p[5:-1] if len(p) > 6 else p[5:])
        if pid == os.getpid():
            continue
        if tip == "C" or "python" in ad.lower() or "kosum" in ad.lower():
            digerleri.append(f"{pid}, {tip}, {ad}")
    return digerleri


def tahmin_kaydet(mod, model, loader, tta, K, deger, a, rd, torch, kaydet=True):
    """Ölçüm-dışı tahminler (rakibin infer()'i) → (nll, ece, acc_preds, alt_grup) + preds dosyası. --dogruluk-gizle'de ÇAĞRILMAZ."""
    logit_tta = mod.infer(model, loader, tta_level=tta).float().cpu()
    logit_0 = mod.infer(model, loader, tta_level=0).float().cpu()
    y = loader.labels.cpu()
    olas = torch.softmax(logit_tta, 1)
    tahmin = logit_tta.argmax(1)
    acc_preds = float((tahmin == y).float().mean())
    nll = float(torch.nn.functional.cross_entropy(logit_tta, y))
    ece = ece_hesapla(olas, y)
    alt_grup = {}
    for c in range(K):
        m = y == c
        if m.any():
            alt_grup[f"sinif_{c}"] = round(float((tahmin[m] == c).float().mean()), 6)
    preds_ad = "preds.pt" if a.bolum == "val" else "preds_test.pt"
    if kaydet:
        torch.save({"logits_tta": logit_tta.half(), "logits_notta": logit_0.half(), "labels": y,
                    "idx": deger["idx"], "classes": deger["classes"], "betik": a.betik, "seed": a.seed,
                    "bolum": a.bolum, "veri": a.veri, "tta_level": tta}, rd / preds_ad)
    return nll, ece, acc_preds, alt_grup


def ece_hesapla(olas, etiket, kutu=15):
    import torch
    guven, tahmin = olas.max(1)
    dogru = (tahmin == etiket).float()
    sinir = torch.linspace(0, 1, kutu + 1)
    e = torch.zeros(())
    for lo, hi in zip(sinir[:-1], sinir[1:]):
        m = (guven > lo) & (guven <= hi)
        if m.any():
            e += m.float().mean() * (guven[m].mean() - dogru[m].mean()).abs()
    return float(e)


def flop_say(mod, aile, _po):
    """Örnek başına ileri ve ileri+geri FLOP'u torch.utils.flop_counter.FlopCounterMode ile, modelin CPU/float32
    kopyası üzerinde (batch=2) ölçer. Yalnız matmul/conv sayılır (eleman-bazlı işlemler hariç; standart uygulama).
    Mimari aynı olduğu için cihazdan bağımsızdır; CUDA'ya dokunmaz."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    def olc(m, cagir):
        m = m.float().train()
        x = torch.randn(2, 3, 32, 32).to(memory_format=torch.channels_last)
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                cagir(m, x)
        ileri = fc.get_total_flops() / 2
        with FlopCounterMode(display=False) as fc:
            cagir(m, x).float().sum().backward()
        return ileri, fc.get_total_flops() / 2

    sonuc = {}
    with _po.gecici_cihaz("cpu"):
        if aile == "legacy":
            sonuc["ana"] = olc(mod.make_net(), lambda m, x: m(x))
        elif aile == "muon":
            sonuc["ana"] = olc(mod.CifarNet(), lambda m, x: m(x))
        else:
            sonuc["ana"] = olc(mod.make_net(mod.hyp["net"]), lambda m, x: m(x))
            sonuc["proxy"] = olc(mod.make_net(mod.hyp["proxy"]), lambda m, x: m(x))
    return sonuc


def main(argv=None):
    a = arguman(argv)
    rd = Path(a.cikti)
    rd.mkdir(parents=True, exist_ok=True)

    # ---- 1) TEST KİLİDİ (veri okunmadan, torch import edilmeden) ----
    if a.bolum == "test" and a.veri != "cifar10":
        if not KILIT.exists():
            print(f"[rakip_kos] REDDEDİLDİ — TEST KİLİDİ: {a.veri} test kümesi kilitli ({KILIT} yok). "
                  f"Test yalnız K5'te, kilit açıldıktan sonra BİR KEZ koşulur.", file=sys.stderr)
            return 3
        if a.egitim_kumesi is None:
            print("[rakip_kos] HATA: test koşumunda --egitim-kumesi {split,tam} açıkça verilmeli (ön kayıt).", file=sys.stderr)
            return 2

    # ---- 1b) Varyant portu (isteğe bağlı; veri okunmadan, torch import edilmeden doğrulanır) ----
    vyol = None
    if a.varyant:
        try:
            vyol = varyant_yolu(a.varyant)
        except ValueError as e:
            print(f"[rakip_kos] HATA: VARYANT reddedildi — {e}", file=sys.stderr)
            return 2

    # ---- 2) Cihaz ----
    if a.cihaz == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        dusuk_oncelik()
    import torch
    if a.cihaz == "cpu":
        torch.set_num_threads(a.threads)
        cihaz_ad = f"cpu / {platform.processor() or platform.machine()} / threads={torch.get_num_threads()}"
    else:
        if not torch.cuda.is_available():
            print("[rakip_kos] HATA: --cihaz cuda ama CUDA yok; CPU'ya düşülmez.", file=sys.stderr)
            return 4
        cihaz_ad = f"cuda:0 / {torch.cuda.get_device_name(0)}"

    sys.path.insert(0, str(ORTAK))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import port_ortak as _po

    modad, rakip_dosya, aile = BETIKLER[a.betik]
    norm = a.norm or "kaynak"  # şef kararı 2026-10-12 21:25: B0 = tam naif port; "egitim" yalnız açık bayrakla (tek-değişkenli bileşen H01)
    _po.AYAR.update(veri=a.veri, bolum=a.bolum, egitim_kumesi=a.egitim_kumesi, veri_kok=a.veri_kok,
                    split_yolu=a.split_json, cihaz=a.cihaz, norm=norm, derle=a.derle, num_classes=None,
                    isinma_rastgele_etiket=False)
    egitim, deger, bilgi = _po.alt_kumeler()
    K = bilgi["num_classes"]

    # airbench94_muon modül düzeyinde `open(sys.argv[0]).read()` yapar (rakibin niyeti: kendi kaynağını loglamak);
    # içe aktarırken argv[0] = port dosyası (ASCII) → yerel kodlamadan bağımsız ve anlamca doğru.
    port_yol = vyol or ORTAK / f"{modad}.py"
    argv0, sys.argv[0] = sys.argv[0], str(port_yol)
    try:
        mod = varyant_yukle(vyol) if vyol else importlib.import_module(modad)
    finally:
        sys.argv[0] = argv0
    override = hyp_oku(a.hyp_json)
    hyp_etkin = _po.hyp_birlestir(mod.hyp, override)
    mod.hyp = hyp_etkin
    if a.teshis_cudnn_benchmark is not None:  # TEŞHİS: port modül düzeyinde benchmark=True yapar; burada üzerine yazılır
        torch.backends.cudnn.benchmark = bool(a.teshis_cudnn_benchmark)
    cudnn_bench = bool(torch.backends.cudnn.benchmark)
    bellek_iz = a.teshis_bellek_iz and a.cihaz == "cuda"

    # ---- progress.json yazıcı (rakibin epoch-sonu loguna kanca; rakip koduna dokunmaz) ----
    acc_anahtar = "val_acc" if a.bolum == "val" else "ara_acc"
    pr_durum = {"aktif": False}
    orj_print = mod.print_training_details
    gizle = bool(a.dogruluk_gizle)
    maske = gizle or bool(a.konsol_maske)    # konsol/progress/preds maskesi (gizle ⊂ maske)
    sutunlar = list(getattr(mod, "logging_columns_list", ["train_loss", "train_acc", "val_acc", "tta_val_acc"]))

    def kanca(variables, is_final_entry):
        orj_print(gizli_degiskenler(variables, sutunlar) if maske else variables, is_final_entry)
        ep = variables.get("epoch")
        if not pr_durum["aktif"] or is_final_entry or not isinstance(ep, int):
            return
        pr = {"adim": variables.get("current_steps", variables.get("step")), "epoch": ep + 1, "zaman": simdi()}
        if maske:   # doğruluk/kayıp YOK; yalnız NaN bayrağı (kosum.py nan_kes her float'ı denetler)
            tl = variables.get("train_loss")
            pr["kayip_nan"] = 0.0 if (tl is None or math.isfinite(float(tl))) else float("nan")
        else:
            pr[acc_anahtar] = variables.get("val_acc")
            if variables.get("train_loss") is not None:
                pr["loss"] = float(variables["train_loss"])
        try:
            atomik_json(rd / "progress.json", pr)
        except OSError:
            pass
        if bellek_iz:  # TEŞHİS: epoch sonu (zamanlanan bölge dışında: rakip bu kancayı ender.record()+senkron SONRA çağırır)
            try:
                with open(rd / "bellek_iz.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"epoch": ep + 1, "adim": pr["adim"], "zaman": time.time(),
                                        **bellek_durumu(torch)}) + "\n")
            except OSError:
                pass

    mod.print_training_details = kanca

    def tohumla(s):
        random.seed(s)
        torch.manual_seed(s)  # CUDA üreteçlerini de tohumlar (CUDA'yı başlatmaz)

    # Modeller rakibin __main__'indeki gibi bir kez kurulur (muon/faster); legacy her main()'de kurar.
    tohumla(a.seed)
    modeller = ()
    if aile == "muon":
        m = mod.CifarNet().to(_po.cihaz()).to(memory_format=torch.channels_last)
        if a.derle:
            m.compile(mode="max-autotune")
        modeller = (m,)
    elif aile == "faster":
        mp = mod.make_net(mod.hyp["proxy"]); mp[0].bias.requires_grad = False
        mt = mod.make_net(mod.hyp["net"])
        mf = mod.make_net(mod.hyp["net"]); mf[0].bias.requires_grad = False
        if a.derle:
            mp, mt, mf = (torch.compile(x, mode="max-autotune") for x in (mp, mt, mf))
        modeller = (mp, mt, mf)

    def kos(run):
        if aile == "legacy":
            return mod.main(run)
        if aile == "muon":
            return mod.main(run, *modeller)
        return mod.main(run, mod.hyp, *modeller)

    # ---- 4) Isınma ----
    isinma_sure = None
    if a.isinma:
        if a.isinma_epoch is not None:
            mod.hyp = _po.hyp_birlestir(hyp_etkin, {"opt": {"train_epochs": a.isinma_epoch}})
        _po.AYAR["isinma_rastgele_etiket"] = True
        tohumla(a.seed + 1_000_003)
        t = time.time()
        kos("warmup")
        isinma_sure = time.time() - t
        _po.AYAR["isinma_rastgele_etiket"] = False
        mod.hyp = hyp_etkin
    isinma_birakildi = False
    if a.isinma and a.isinma_birak:
        # Rakip __main__: main('warmup')'un yerelleri dönüşte serbest kalır. Köprüde P6 (_po.kaydet) onları SON'da tutar
        # → ölçülen koşum boyunca ısınmanın veri tensörleri/modeli GPU'da kalırdı. Bırak (önbellek boşaltılmaz; rakipte de yok).
        import gc
        _po.SON.clear()
        gc.collect()
        isinma_birakildi = True
    bellek_bas = None
    if a.cihaz == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        bellek_bas = bellek_durumu(torch)

    # ---- 5) Ölçülen koşum ----
    baska = gpu_baska_surecler() if a.cihaz == "cuda" else None
    tohumla(a.seed)  # ısınma olsa da olmasa da ölçülen koşum aynı RNG durumundan başlar
    iz = DonanimIz(rd / "donanim_iz.jsonl", a.teshis_iz_aralik_sn).baslat() if bellek_iz else None
    pr_durum["aktif"] = True
    bas_iso, bas = simdi(), time.time()
    try:
        acc_rapor = kos(a.seed)
    finally:
        if iz is not None:
            iz.durdur()
    bit, bit_iso = time.time(), simdi()
    pr_durum["aktif"] = False
    bellek_son = bellek_durumu(torch) if a.cihaz == "cuda" else None

    S = _po.SON
    model = S["model"]
    loader = S["test_loader"]
    sure = float(S.get("total_time_seconds", S.get("time_seconds")))
    adim = int(S.get("current_steps", S.get("step")))
    acc_notta_rapor = float(S["val_acc"])
    tta = int(mod.hyp["net"]["tta_level"])

    # ---- tahminler (ölçüm dışı; rakibin infer()'i) — --dogruluk-gizle'de ATLANIR (preds.pt yazılmaz) ----
    if gizle:
        nll = ece = acc_preds = alt_grup = None
    else:
        nll, ece, acc_preds, alt_grup = tahmin_kaydet(mod, model, loader, tta, K, deger, a, rd, torch, kaydet=not maske)

    # ---- ölçek: örnek-geçiş, FLOP, parametre ----
    B = int(mod.hyp["opt"]["batch_size"])
    n_eg = bilgi["n_egitim"]
    ornek_gecis = adim * B
    fl = flop_say(mod, aile, _po)
    f_ileri, f_ig = fl["ana"]
    if aile == "faster":
        Bm = int(mod.hyp["opt"]["batch_size_masked"])
        p_ileri, p_ig = fl["proxy"]
        ornek_geri = adim * Bm
        flop_egitim = adim * Bm * f_ig + adim * B * p_ileri + math.ceil(adim / 4) * B * (p_ig - p_ileri)
    else:
        ornek_geri = ornek_gecis
        flop_egitim = adim * B * f_ig
    flop_tta = bilgi["n_deger"] * TTA_GORUNUM[tta] * f_ileri
    param = sum(p.numel() for p in _po.ham(model).parameters())

    # ---- süre geçerliliği ----
    sure_neden = []
    termal = None
    if a.cihaz == "cpu":
        sure_neden.append("cpu yolu (CUDA event yok)")
    else:
        if baska is None:
            sure_neden.append("nvidia-smi sorgusu başarısız")
        elif baska:
            sure_neden.append(f"GPU'da başka süreç: {baska}")
        import termal_denetim
        termal = termal_denetim.denetle(bas, bit, a.termal_log or termal_denetim.VARSAYILAN_CSV,
                                        bekle_sn=a.termal_bekle_sn)
        if not termal["sure_gecerli"]:
            sure_neden.append(f"termal: {termal['termal_durum']} ({termal['neden']})")
    sure_gecerli = 0 if sure_neden else 1

    on = "val" if a.bolum == "val" else "test"
    dogruluk = {} if gizle else {
        f"{on}_acc": float(acc_rapor),               # betiğin raporladığı (TTA, tta_level)
        f"{on}_acc_notta": acc_notta_rapor,          # son epoch, TTA'sız (betiğin raporladığı)
        f"{on}_nll": nll,
        f"{on}_ece": ece}
    bas_alan = ({"dogruluk_gizli": True, "saglik_ok": bool(math.isfinite(float(acc_rapor)) and float(acc_rapor) > 0.02)} if gizle
                else {"dogruluk_konsol_maskeli": True} if maske else dogruluk)
    metrics = {
        **bas_alan,
        "egitim_sure_sn": sure,
        "sure_gecerli": sure_gecerli,
        "epoch": ornek_gecis / n_eg,
        "epoch_hyp": float(mod.hyp["opt"]["train_epochs"]),
        "adim": adim,
        "ornek_gecis": ornek_gecis,
        "ornek_gecis_geri": ornek_geri,
        "flop_tahmini": float(flop_egitim + flop_tta),
        "flop_egitim": float(flop_egitim),
        "flop_tta": float(flop_tta),
        "flop_ileri_ornek": float(f_ileri),
        "param_sayisi": int(param),
        "num_classes": K,
        "n_egitim": n_eg,
        "n_deger": bilgi["n_deger"],
        "seed": a.seed,
        "tta_level": tta,
        "cihaz": cihaz_ad,
        "baslangic_iso": bas_iso,
        "bitis_iso": bit_iso,
        "baslangic_epoch": bas,
        "bitis_epoch": bit,
    }
    if maske and not gizle:          # doğruluk anahtarları EN SONA (kosum BİTTİ özeti ilk 6 anahtarı basar)
        metrics.update(dogruluk)
    if not gizle:
        metrics["alt_grup"] = alt_grup
    if a.cihaz == "cuda":
        metrics["gpu_bellek_tepe_mb"] = torch.cuda.max_memory_allocated() / 2**20
        # ÖLÇÜM alanları (davranış değiştirmez; K3-KAL-TESHIS): tepe = ölçülen koşum (ısınma sonrası reset), _son = tahminler öncesi
        metrics["gpu_bellek_ayrilan_tepe_mb"] = bellek_son["ayrilan_tepe_mb"]
        metrics["gpu_bellek_tahsis_bas_mb"] = bellek_bas["tahsis_mb"]
        metrics["gpu_bellek_ayrilan_bas_mb"] = bellek_bas["ayrilan_mb"]
        metrics["gpu_bos_bas_mb"] = bellek_bas["bos_mb"]
        metrics["gpu_bos_son_mb"] = bellek_son["bos_mb"]
        metrics["gpu_toplam_mb"] = bellek_bas["toplam_mb"]
        metrics["cudnn_benchmark"] = int(cudnn_bench)
    if isinma_birakildi:  # ısınma koşup bırakıldıysa (2026-10-19'dan beri varsayılan)
        metrics["isinma_birak"] = 1
    if not gizle and abs(acc_preds - float(acc_rapor)) > 1e-6:
        metrics["acc_preds_yeniden"] = acc_preds  # cudnn/fp16 belirsizliği izi; preds dosyası bununla tutarlı
    if vyol:  # iz sürülebilirlik (yalnız --varyant verilince; varsayılan şema değişmez)
        metrics["varyant_dosya"] = vyol.relative_to(WS).as_posix()
        metrics["varyant_sha256"] = sha256(vyol)

    meta = {
        "betik": a.betik, "port": str(port_yol), "port_sha256": sha256(port_yol),
        "rakip_dosya": rakip_dosya, "rakip_commit": rakip_commit(),
        "rakip_sha256": sha256(RAKIP / rakip_dosya) if (RAKIP / rakip_dosya).exists() else None,
        "argv": sys.argv, "hyp_override": override, "hyp_etkin": hyp_etkin, "veri": bilgi, "norm": norm,
        "derle": a.derle, "isinma": a.isinma, "isinma_epoch": a.isinma_epoch, "isinma_duvar_sn": isinma_sure,
        "olcum_duvar_sn": bit - bas, "sure_gecersiz_neden": sure_neden, "termal": termal, "gpu_baska_surec": baska,
        "flop_yontemi": "torch.utils.flop_counter.FlopCounterMode, CPU float32 kopya, batch=2, train modu; "
                        "matmul/conv (eleman-bazlı hariç). flop_egitim = adım×B×F(ileri+geri) "
                        "[faster: adım×B_masked×F_ana(i+g) + adım×B×F_proxy(i) + ⌈adım/4⌉×B×F_proxy(g)]; "
                        "flop_tta = n_deger×görünüm(tta)×F(ileri). Whitening init, Newton–Schulz ve epoch-içi "
                        "değerlendirme dahil DEĞİL.",
        "sure_tanimi": "rakibin CUDA-event toplamı: whitening init + eğitim epoch'ları (+faster: proxy) + final TTA; "
                       "epoch-içi TTA'sız değerlendirme hariç",
        "torch": torch.__version__, "python": sys.version.split()[0], "makine": platform.node(),
        "isinma_birak": isinma_birakildi, "isinma_tut": bool(a.isinma_tut), "dogruluk_gizli": gizle,
        "konsol_maske": bool(a.konsol_maske),
        "cudnn_benchmark": cudnn_bench,
        "teshis": {"cudnn_benchmark_bayrak": a.teshis_cudnn_benchmark, "bellek_iz": bool(bellek_iz),
                   "bellek_bas": bellek_bas, "bellek_son": bellek_son},
    }
    if a.cihaz == "cpu" and torch.cuda.is_initialized():
        print("[rakip_kos] HATA: CPU yolunda CUDA başlatıldı (hafif mod ihlali).", file=sys.stderr)
        return 5
    meta["cuda_baslatildi"] = bool(torch.cuda.is_initialized()) if a.cihaz == "cpu" else True
    if vyol:
        meta.update(varyant=metrics["varyant_dosya"], ebeveyn_port=str(ORTAK / f"{modad}.py"),
                    ebeveyn_port_sha256=sha256(ORTAK / f"{modad}.py"))
    atomik_json(rd / "meta.json", meta)
    atomik_json(rd / "metrics.json", metrics)
    if maske:
        print(f"[rakip_kos] {a.betik} {a.veri}/{a.bolum} seed={a.seed} {on}_acc={GIZLI} notta={GIZLI} "
              + (f"saglik_ok={metrics['saglik_ok']} " if gizle else "")
              + f"sure={sure:.2f}s gecerli={sure_gecerli} cihaz={cihaz_ad}")
    else:
        print(f"[rakip_kos] {a.betik} {a.veri}/{a.bolum} seed={a.seed} {on}_acc={metrics[f'{on}_acc']:.4f} "
              f"notta={acc_notta_rapor:.4f} sure={sure:.2f}s gecerli={sure_gecerli} cihaz={cihaz_ad}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

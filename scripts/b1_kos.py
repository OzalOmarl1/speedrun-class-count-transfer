# -*- coding: utf-8 -*-
"""
b1_kos.py — B1 (ResNet-18 standart CIFAR-K eğitimi; uoguelph-mlrg/Cutout@287f934e) METRİK KÖPRÜSÜ.

rakip_kos.py ile AYNI sözleşme ve yardımcılar (test kilidi, açık cihaz, gpu_baska_surecler, termal_denetim, ECE,
atomik JSON, metrics.json şeması); model rakip dosyasından doğrudan içe aktarılır (varyantlar/b1/b1_model.py),
eğitim döngüsü varyantlar/b1/b1_egitim.py (reçete birebir; B1'i güçlendiren değişiklikler varyantlar/b1/YAMALAR.md).

Akış (tek süreç = tek seed = tek ölçülen koşum):
  1) TEST KİLİDİ: --bolum test, veri ≠ cifar10 ve WS/sonuclar/TEST_KILIDI_ACIK yoksa rc=3 (veri/torch okunmadan).
  2) Cihaz AÇIKÇA (--cihaz cuda: CUDA yoksa rc=4; cpu: CUDA_VISIBLE_DEVICES="", BelowNormal, threads; sonda CUDA'ya
     dokunulduysa rc=5).
  3) Veri: port_ortak.alt_kumeler() (airbench köprüsüyle aynı okuyucu); normalizasyon --norm (varsayılan egitim =
     eğitim alt kümesinden, ON-KAYIT §2.2; kaynak = Cutout train.py sabitleri).
  4) Model seed'le kurulur, başlangıç durumu saklanır. Isınma (--isinma; sabit kipte ZORUNLU): rastgele etiketli
     --isinma-adim adım (+ son kısmi batch şekli) + bir değerlendirme geçişi (cudnn.benchmark seçimi / derleme).
     sabit kip: --kalibrasyon-adim adımla t̂ (CUDA event; denetim senkronları dahil) ve bir değerlendirme geçişiyle
     t_eval ölçülür → N = ⌊(T − t_eval)/t̂⌋. Sonra model başlangıç durumuna, optimizatör/ölçekleyici/RNG sıfırlanır.
  5) Ölçülen koşum. Süre = CUDA event: eğitim adımları (shuffle + GPU augmentation + ileri/geri/adım) + final
     değerlendirme; epoch-içi değerlendirme (uzun kip, yalnız progress) HARİÇ — rakip_kos.py/airbench tanımı.
  6) {RUN_DIR}/metrics.json (düz sözlük), meta.json, preds.pt (test: preds_test.pt), progress.json.
     Test metriği yalnız --bolum test ile (K5, kilit açıkken) ve yalnız test_ anahtarlarıyla yazılır.

Kuyruk satırı örnekleri: rakip/K3-PLAN.md §3, kuyruk/k3-b1.jsonl.
"""
import argparse
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
ORTAK = WS / "varyantlar" / "ortak"
B1DIR = WS / "varyantlar" / "b1"
for _p in (str(HERE),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rakip_kos as _rk  # noqa: E402  (torch import ETMEZ; ortak yardımcılar: aynı mantık)

KILIT = _rk.KILIT
VERILER = _rk.VERILER


def arguman(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kip", required=True, choices=["uzun", "sabit"],
                   help="uzun = 200 epoch kaynak reçete (yalnız doğruluk); sabit = B1@T (sabit-saniye)")
    p.add_argument("--veri", required=True, choices=VERILER)
    p.add_argument("--bolum", required=True, choices=["val", "test"])
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--cihaz", required=True, choices=["cuda", "cpu"])
    p.add_argument("--cikti", required=True, help="RUN_DIR (kosum.py {RUN_DIR})")
    p.add_argument("--sure-butcesi-sn", type=float, default=None, help="sabit kip: T_k (sn, CUDA-event tanımı)")
    p.add_argument("--t-kaynak", default=None, help="sabit kip: T_k'nin kaynağı (ör. 'B0_ab94 medyan, kuyruk k3-b0')")
    p.add_argument("--cizelge", choices=["lineer", "multistep"], default="lineer",
                   help="sabit kip lr çizelgesi: lineer (birincil, Li+ 2020) | multistep ([0.3,0.6,0.8]·N, ikincil)")
    p.add_argument("--cutout", type=int, default=0, help="Cutout kenarı (0=kapalı; kaynak CIFAR-100: 8)")
    p.add_argument("--norm", choices=["kaynak", "egitim"], default="egitim",
                   help="egitim = eğitim alt kümesinden (varsayılan, ON-KAYIT §2.2); kaynak = Cutout train.py sabitleri")
    p.add_argument("--egitim-kumesi", choices=["split", "tam"], default=None,
                   help="test koşumunda eğitim kümesi (veri≠cifar10 için ZORUNLU; ön kayıtta sabitlenir)")
    p.add_argument("--isinma", action="store_true", help="ölçümden önce rastgele etiketli ısınma (sabit kipte zorunlu)")
    p.add_argument("--isinma-adim", type=int, default=20)
    p.add_argument("--kalibrasyon-adim", type=int, default=50)
    p.add_argument("--kontrol-her", type=int, default=10, help="sabit kip: bütçe denetimi her kaç adımda")
    p.add_argument("--derle", action="store_true", help="torch.compile (K3 kararı bütün kollara aynı)")
    p.add_argument("--amp", type=int, choices=[0, 1], default=None, help="fp16 autocast (cuda varsayılan 1; cpu 0)")
    p.add_argument("--deger-batch", type=int, default=500)
    # Yalnız test / duman: kaynaktan sapma → metrics.kisaltilmis=1 (tam koşum olarak SUNULAMAZ)
    p.add_argument("--epoch-sayisi", type=int, default=None, help="uzun kip epoch (varsayılan 200 = kaynak)")
    p.add_argument("--batch", type=int, default=None, help="eğitim batch (varsayılan 128 = kaynak)")
    p.add_argument("--veri-kok", default=None)
    p.add_argument("--split-json", default=None)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--termal-log", default=None)
    p.add_argument("--termal-bekle-sn", type=float, default=25.0)
    return p.parse_args(argv)


def main(argv=None):
    a = arguman(argv)
    rd = Path(a.cikti)
    rd.mkdir(parents=True, exist_ok=True)

    # ---- 1) TEST KİLİDİ (veri okunmadan, torch import edilmeden) — rakip_kos.py ile aynı ----
    if a.bolum == "test" and a.veri != "cifar10":
        if not KILIT.exists():
            print(f"[b1_kos] REDDEDİLDİ — TEST KİLİDİ: {a.veri} test kümesi kilitli ({KILIT} yok). "
                  f"Test yalnız K5'te, kilit açıldıktan sonra BİR KEZ koşulur.", file=sys.stderr)
            return 3
        if a.egitim_kumesi is None:
            print("[b1_kos] HATA: test koşumunda --egitim-kumesi {split,tam} açıkça verilmeli (ön kayıt).", file=sys.stderr)
            return 2
    if a.kip == "sabit":
        if a.sure_butcesi_sn is None or not (a.sure_butcesi_sn > 0):
            print("[b1_kos] HATA: --kip sabit için --sure-butcesi-sn > 0 zorunlu.", file=sys.stderr)
            return 2
        if a.epoch_sayisi is not None:
            print("[b1_kos] HATA: --epoch-sayisi yalnız uzun kipte (sabit kipte adım sayısını bütçe belirler).", file=sys.stderr)
            return 2
    elif a.sure_butcesi_sn is not None:
        print("[b1_kos] HATA: --sure-butcesi-sn yalnız sabit kipte.", file=sys.stderr)
        return 2

    # ---- 2) Cihaz ----
    if a.cihaz == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        _rk.dusuk_oncelik()
    import torch
    if a.cihaz == "cpu":
        torch.set_num_threads(a.threads)
        cihaz_ad = f"cpu / {platform.processor() or platform.machine()} / threads={torch.get_num_threads()}"
    else:
        if not torch.cuda.is_available():
            print("[b1_kos] HATA: --cihaz cuda ama CUDA yok; CPU'ya düşülmez.", file=sys.stderr)
            return 4
        cihaz_ad = f"cuda:0 / {torch.cuda.get_device_name(0)}"
        torch.backends.cudnn.benchmark = True  # kaynak train.py
    amp = bool(a.amp if a.amp is not None else (a.cihaz == "cuda"))
    if amp and a.cihaz == "cpu":
        print("[b1_kos] HATA: --amp 1 yalnız cuda'da (CPU fp16 autocast desteklenmez/anlamsız).", file=sys.stderr)
        return 2

    for p in (str(ORTAK), str(B1DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import port_ortak as _po
    import b1_egitim as E
    import b1_model as M

    _po.AYAR.update(veri=a.veri, bolum=a.bolum, egitim_kumesi=a.egitim_kumesi, veri_kok=a.veri_kok,
                    split_yolu=a.split_json, cihaz=a.cihaz, norm=a.norm, derle=False, num_classes=None,
                    isinma_rastgele_etiket=False)
    egitim, deger, bilgi = _po.alt_kumeler()
    K = bilgi["num_classes"]
    mean, std = _po.norm_istat(torch.tensor(M.KAYNAK_MEAN), torch.tensor(M.KAYNAK_STD))
    dev = _po.cihaz()

    B = int(a.batch or E.KAYNAK["batch"])
    E_ep = int(a.epoch_sayisi or E.KAYNAK["epoch"])
    kisaltilmis = int(B != E.KAYNAK["batch"] or (a.kip == "uzun" and E_ep != E.KAYNAK["epoch"]))

    def tohumla(s):
        random.seed(s)
        torch.manual_seed(s)  # CUDA üreteçlerini de tohumlar (CUDA'yı başlatmaz)

    def ureteç(s):
        g = torch.Generator(device=dev)
        g.manual_seed(s)
        return g

    # ---- 3) Model + başlangıç durumu ----
    tohumla(a.seed)
    model = M.resnet18(K).to(dev).to(memory_format=torch.channels_last)
    ilk_durum = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ag = torch.compile(model) if a.derle else model
    veri = E.GpuVeri(egitim, deger, mean, std, dev, cutout=a.cutout)
    n = veri.n
    adim_epoch = math.ceil(n / B)

    def yeni_opt():
        return E.optimizator(model), torch.amp.GradScaler(dev.type, enabled=amp)

    # ---- 4) Isınma + (sabit) kalibrasyon — ölçüm dışı, rastgele etiket, aynı model nesnesi ----
    isinma = bool(a.isinma or a.kip == "sabit")
    isinma_duvar = kal = None
    if isinma:
        t0 = time.time()
        g_is = ureteç(a.seed + 1_000_003)
        y_rast = torch.randint(0, K, (n,), generator=g_is, device=dev, dtype=torch.int64)
        opt, sc = yeni_opt()
        adim_is = E.adim_fabrikasi(ag, opt, sc, veri, g_is, amp, dev, y=y_rast)
        perm = torch.randperm(n, generator=g_is, device=dev)
        for i in range(a.isinma_adim):
            adim_is(perm[(i * B) % max(1, n - B + 1):][:B], E.KAYNAK["lr"])
        if n % B:
            adim_is(perm[: n % B], E.KAYNAK["lr"])  # son kısmi batch şekli (drop_last yok)
        E.degerlendir(ag, veri, amp, a.deger_batch)
        if a.kip == "sabit":
            kr = E.Kronometre(dev.type)
            kr.bas()
            E.dongu(n, B, a.kalibrasyon_adim, lambda s, ep: E.KAYNAK["lr"], adim_is, g_is, dev,
                    saat=kr, limit_ms=float("inf"), kontrol_her=a.kontrol_her)
            t_adim = kr.dur() / 1e3 / a.kalibrasyon_adim
            kr2 = E.Kronometre(dev.type)
            kr2.bas()
            E.degerlendir(ag, veri, amp, a.deger_batch)
            t_eval = kr2.dur() / 1e3
            kal = {"t_adim_sn": t_adim, "t_eval_sn": t_eval}
        del opt, sc, adim_is, y_rast
        isinma_duvar = time.time() - t0
        model.load_state_dict(ilk_durum)  # yerinde kopya → derlenmiş grafik geçerli kalır

    # ---- plan ----
    if a.kip == "uzun":
        N = E_ep * adim_epoch
        lr_fn = (lambda s, ep: E.lr_uzun(ep, E_ep))
        limit_ms = None
        cizelge = f"multistep_epoch{list(E.kilometre_taslari(E_ep))}_g0.2"
    else:
        T = float(a.sure_butcesi_sn)
        try:
            N = E.planla_adim(T, kal["t_eval_sn"], kal["t_adim_sn"])
        except ValueError as e:
            print(f"[b1_kos] HATA: sabit-saniye planı: {e}", file=sys.stderr)
            return 6
        limit_ms = (T - kal["t_eval_sn"]) * 1e3
        if a.cizelge == "lineer":
            lr_fn = (lambda s, ep: E.lr_lineer(s, N))
            cizelge = "lineer_0.1_to_0"
        else:
            lr_fn = (lambda s, ep: E.lr_multistep_adim(s, N))
            cizelge = f"multistep_adim{[int(round(f * N)) for f in E.ORANLAR]}_g0.2"

    opt, sc = yeni_opt()
    tohumla(a.seed)
    g = ureteç(a.seed)
    adim_fn = E.adim_fabrikasi(ag, opt, sc, veri, g, amp, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # ---- progress.json yazıcı ----
    on = "val" if a.bolum == "val" else "test"
    pr_son = {"t": 0.0}

    def progress(d, zorla=False):
        if not zorla and time.time() - pr_son["t"] < 5.0:
            return
        pr_son["t"] = time.time()
        d = dict(d, zaman=_rk.simdi())
        try:
            _rk.atomik_json(rd / "progress.json", d)
        except OSError:
            pass

    kr = E.Kronometre(dev.type)

    def kanca_epoch(ep, s, kayip):
        if a.kip != "uzun" or ep == E_ep - 1:
            return
        kr.dur()  # epoch-içi değerlendirme ZAMANLANMAZ (rakip_kos/airbench tanımı)
        pr = {"adim": s, "epoch": ep + 1, "loss": float(kayip), "lr": lr_fn(s - 1, ep)}
        if a.bolum == "val":  # test koşumunda ara değerlendirme YOK (kilitli küme bir kez okunur)
            lg = E.degerlendir(ag, veri, amp, a.deger_batch)
            pr["val_acc"] = float((lg.argmax(1) == veri.dy).float().mean())
        progress(pr, zorla=True)
        kr.bas()

    def kanca_kontrol(s, ms, kayip):
        progress({"adim": s, "loss": float(kayip), "gecen_sn": ms / 1e3})

    # ---- 5) Ölçülen koşum ----
    baska = _rk.gpu_baska_surecler() if dev.type == "cuda" else None
    progress({"adim": 0, "durum": "basladi"}, zorla=True)
    bas_iso, bas = _rk.simdi(), time.time()
    kr.bas()
    sonuc = E.dongu(n, B, N, lr_fn, adim_fn, g, dev, saat=kr, limit_ms=limit_ms, kontrol_her=a.kontrol_her,
                    kanca_epoch=kanca_epoch, kanca_kontrol=kanca_kontrol)
    t_ev0 = kr.anlik_ms() if a.kip == "sabit" else None
    logit_d = E.degerlendir(ag, veri, amp, a.deger_batch)
    sure = kr.dur() / 1e3
    bit, bit_iso = time.time(), _rk.simdi()
    t_eval_gercek = (sure * 1e3 - t_ev0) / 1e3 if t_ev0 is not None else None
    son_kayip = float(sonuc["son_kayip"]) if sonuc["son_kayip"] is not None else float("nan")
    pr_bitti = {"adim": sonuc["adim"], "loss": son_kayip, "durum": "bitti"}
    if a.bolum == "val":
        pr_bitti["val_acc"] = float((logit_d.argmax(1) == veri.dy).float().mean())
    progress(pr_bitti, zorla=True)

    # ---- tahminler / metrikler (ölçüm dışı) ----
    logit = logit_d.float().cpu()
    y = deger["labels"].cpu()
    olas = torch.softmax(logit, 1)
    tahmin = logit.argmax(1)
    acc = float((tahmin == y).float().mean())
    nll = float(torch.nn.functional.cross_entropy(logit, y))
    ece = _rk.ece_hesapla(olas, y)
    alt_grup = {}
    for c in range(K):
        m = y == c
        if m.any():
            alt_grup[f"sinif_{c}"] = round(float((tahmin[m] == c).float().mean()), 6)
    preds_ad = "preds.pt" if a.bolum == "val" else "preds_test.pt"
    torch.save({"logits_tta": logit.half(), "logits_notta": logit.half(), "labels": y, "idx": deger["idx"],
                "classes": deger["classes"], "betik": "b1_resnet18", "kip": a.kip, "seed": a.seed,
                "bolum": a.bolum, "veri": a.veri, "tta_level": 0}, rd / preds_ad)

    with torch.no_grad():
        fark2 = sum(float((p.detach().float().cpu() - ilk_durum[k].float().cpu()).pow(2).sum())
                    for k, p in model.named_parameters())  # yalnız öğrenilen parametreler (BN tamponları hariç)
    f_ileri, f_ig = M.flop_say(K)
    ornek = sonuc["ornek_gecis"]
    flop_egitim = ornek * f_ig
    flop_tta = bilgi["n_deger"] * f_ileri
    param = sum(p.numel() for p in model.parameters())

    # ---- süre geçerliliği (rakip_kos.py ile aynı mantık) ----
    sure_neden, termal = [], None
    if dev.type == "cpu":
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

    metrics = {
        f"{on}_acc": acc,
        f"{on}_acc_notta": acc,                       # B1'de TTA yok (kaynak test()) → aynı
        f"{on}_nll": nll,
        f"{on}_ece": ece,
        "egitim_sure_sn": sure,
        "sure_gecerli": sure_gecerli,
        "sure_rapor_disi": int(a.kip == "uzun"),      # uzun bütçe: yalnız doğruluk (K3-PLAN §3)
        "epoch": ornek / n,
        "epoch_hyp": float(E_ep) if a.kip == "uzun" else N / adim_epoch,
        "adim": sonuc["adim"],
        "adim_plan": N,
        "ornek_gecis": ornek,
        "ornek_gecis_geri": ornek,
        "flop_tahmini": float(flop_egitim + flop_tta),
        "flop_egitim": float(flop_egitim),
        "flop_tta": float(flop_tta),
        "flop_ileri_ornek": float(f_ileri),
        "param_sayisi": int(param),
        "num_classes": K,
        "n_egitim": n,
        "n_deger": bilgi["n_deger"],
        "seed": a.seed,
        "tta_level": 0,
        "kip": a.kip,
        "cizelge": cizelge,
        "batch": B,
        "kisaltilmis": kisaltilmis,
        "amp": int(amp),
        "cutout": a.cutout,
        "cihaz": cihaz_ad,
        "baslangic_iso": bas_iso,
        "bitis_iso": bit_iso,
        "baslangic_epoch": bas,
        "bitis_epoch": bit,
        "alt_grup": alt_grup,
    }
    if a.kip == "sabit":
        metrics.update({
            "sure_butcesi_sn": float(a.sure_butcesi_sn),
            "butce_kullanim": sure / float(a.sure_butcesi_sn),
            "butce_kesildi": int(sonuc["kesildi"]),
            "kalibrasyon_t_adim_sn": kal["t_adim_sn"],
            "kalibrasyon_t_eval_sn": kal["t_eval_sn"],
            "t_eval_olculen_sn": t_eval_gercek,
        })
    if dev.type == "cuda":
        metrics["gpu_bellek_tepe_mb"] = torch.cuda.max_memory_allocated() / 2**20

    meta = {
        "betik": "b1_resnet18", "kip": a.kip, "cizelge": cizelge, "norm": a.norm,
        "norm_mean": [float(x) for x in mean], "norm_std": [float(x) for x in std],
        "rakip": "uoguelph-mlrg/Cutout", "rakip_commit": M.rakip_commit(), "rakip_dosya": "model/resnet.py",
        "rakip_sha256": M.sha256(M.RESNET_YOL) if M.RESNET_YOL.exists() else None,
        "egitim_modul_sha256": M.sha256(B1DIR / "b1_egitim.py"), "kopru_sha256": M.sha256(Path(__file__)),
        "argv": sys.argv, "veri": bilgi, "derle": a.derle, "amp": amp, "channels_last": True,
        "kaynak_recete": {k: (list(v) if isinstance(v, tuple) else v) for k, v in E.KAYNAK.items()},
        "isinma": isinma, "isinma_adim": a.isinma_adim if isinma else 0, "isinma_duvar_sn": isinma_duvar,
        "kalibrasyon": kal, "kalibrasyon_adim": a.kalibrasyon_adim if a.kip == "sabit" else 0,
        "t_kaynak": a.t_kaynak, "kontrol_her": a.kontrol_her, "deger_batch": a.deger_batch,
        "olcum_duvar_sn": bit - bas, "sure_gecersiz_neden": sure_neden, "termal": termal, "gpu_baska_surec": baska,
        "agirlik_fark_l2": math.sqrt(fark2), "son_egitim_kaybi": son_kayip,
        "flop_yontemi": "torch.utils.flop_counter.FlopCounterMode, CPU float32 kopya, batch=2, train modu, channels_last; "
                        "matmul/conv. flop_egitim = ornek_gecis×F(ileri+geri); flop_tta = n_deger×F(ileri) "
                        "(final değerlendirme, TTA yok). Isınma/kalibrasyon/epoch-içi değerlendirme dahil DEĞİL.",
        "sure_tanimi": "CUDA event: eğitim adımları (shuffle + GPU augmentation + ileri/geri/SGD) + final değerlendirme; "
                       "epoch-içi değerlendirme (uzun kip progress) hariç; ısınma/kalibrasyon ölçüm öncesi",
        "torch": torch.__version__, "python": sys.version.split()[0], "makine": platform.node(),
    }
    if dev.type == "cpu" and torch.cuda.is_initialized():
        print("[b1_kos] HATA: CPU yolunda CUDA başlatıldı (hafif mod ihlali).", file=sys.stderr)
        return 5
    meta["cuda_baslatildi"] = bool(torch.cuda.is_initialized()) if dev.type == "cpu" else True
    _rk.atomik_json(rd / "meta.json", meta)
    _rk.atomik_json(rd / "metrics.json", metrics)
    print(f"[b1_kos] {a.kip} {a.veri}/{a.bolum} seed={a.seed} {on}_acc={acc:.4f} adim={sonuc['adim']}/{N} "
          f"sure={sure:.2f}s gecerli={sure_gecerli} kisaltilmis={kisaltilmis} cihaz={cihaz_ad}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

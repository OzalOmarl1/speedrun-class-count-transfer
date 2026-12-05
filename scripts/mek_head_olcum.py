# -*- coding: utf-8 -*-
"""
mek_head_olcum.py — post-hoc MEKANİZMA ÖLÇÜMÜ (makale için sonradan eklendi — deney-gelistirici, 2026-10-27).

Soru: airbench94 reçetesinde son katman (head) K büyüdükçe neden yetersiz eğitiliyor ve head-lr ∝ K (m = K/10) bunu
neden telafi ediyor? Öngörüler ve yanlışlama ölçütleri ÖLÇÜMDEN ÖNCE `sonuclar/mekanizma/ONCEDEN.md`'de.

NE YAPAR (mevcut hiçbir dosyayı DEĞİŞTİRMEZ; mühürlü port/varyant/köprü aynen kullanılır):
  · Köprü `scripts/rakip_kos.py:main()` AYNEN çağrılır (ısınma, --isinma-birak, progress.json, metrics.json, preds.pt,
    termal, FLOP — K4 koşumlarıyla aynı protokol). Model kodu = mühürlü H05 varyantı
    `varyantlar/H05_headlr/airbench94_headlr.py` (sha ceb3ce53…; m=1 ↔ ebeveyn B0 bit-bit, H05 kartı); bütün kollar aynı dosya,
    kollar YALNIZ `head_lr_mult` (m) ile ayrılır.
  · Ölçüm kancası yalnız ÇALIŞMA ZAMANINDA, içe aktarılmış modül nesnesine takılır (dosyaya yazılmaz):
      - `rk.varyant_yukle` sarılır → yüklenen modülde `make_net` (modeli yakalar), `CifarLoader` (alt sınıf: eğitim
        batch'inin etiketini saklar; aynı RNG tüketimi), `main` (ısınma koşusunda kanca KAPALI) sarılır;
      - head'e (model[7], nn.Linear) ve modele ileri-kanca (yalnız train modunda referans saklar, kopya yok);
      - torch.optim küresel step pre/post kancaları: her `--olcum-aralik` adımda (ve adım 1'de) ||g||, ||w||,
        ||Δw|| (optimizer adımının kendi güncellemesi: pre-snapshot → post), pencere hareketi (lookahead dahil),
        head satır (sınıf) başına gradyan/güncelleme dağılımı ve gradyanın kendi-sınıf (pozitif) / diğer-sınıf (negatif)
        ayrışımı G = (s·(softmax(z·s) − ỹ_LS))ᵀ h; ayrışımın gerçek autograd gradyanını yeniden kurma hatası
        (`kanca_rec_hata`) kancanın head'i doğru yakaladığının mekanik kanıtıdır.
  · Kanca eğitimi DEĞİŞTİRMEZ: yalnız okur (detach/clone), RNG tüketmez, ağırlık/gradyan yazmaz. Kancanın ek süresi
    zamanlanan bölgeye girer → bu bir SÜRE deneyi DEĞİLDİR; adım sayısı sabittir (epoch tabanlı: reçete 9.9 epoch;
    `--hedef-adim N` ile aynı-adım rejimi). `egitim_sure_sn` raporlanır ama süre olarak YORUMLANMAZ.
  · Değerlendirme YALNIZ val (train'den ayrılmış split) + eğitim alt kümesi; `--bolum test` yoktur (test.pt okunmaz).

Çıktılar (RUN_DIR): metrics.json (köprünün alanları + `mek_*` özetleri), olcum_adim.csv (uzun: adim, varlik, olcut,
deger), olcum_son.csv (uzun: kume, varlik, olcut, deger), olcum_sinif.csv (uzun: sinif, olcut, deger), mek_meta.json.

Kullanım (Git Bash; source env/env.sh):
  "$PY" scripts/mek_head_olcum.py kos --veri cifar100 --kol RC --seed 100 --cikti {RUN_DIR} [--hedef-adim 426] [--epoch E]
  "$PY" scripts/mek_head_olcum.py topla [--kuyruk mek-head] [--cikti-dir sonuclar/mekanizma]     # GPU'suz
  "$PY" scripts/mek_head_olcum.py kuyruk-yaz [--ad mek-head]                                     # GPU'suz; kuyruk.py ekle
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
SCRIPTS = WS / "scripts"
ORTAK = WS / "varyantlar" / "ortak"
VARYANT = "varyantlar/H05_headlr/airbench94_headlr.py"
VARYANT_SHA_ON = "ceb3ce53"                       # H05 kartı / manifest (önek)
VERI_K = {"cifar10": 10, "cifar100": 100, "tinyimagenet32": 200}
VERI_KISA = {"cifar10": "c10", "cifar100": "c100", "tinyimagenet32": "tiny"}
KOLLAR = ("B0", "RC")                             # B0: m=1 (kaynak) · RC: R'nin yalnız head bileşeni (aday C Ψ_K) m = min(K/10, 40·11.5/lr)
LS_EPS = 0.2                                      # airbench94 hyp.opt.label_smoothing (mühür: sabit)
CIKTI_VARSAYILAN = WS / "sonuclar" / "mekanizma"
KUYRUK_AD = "mek-head"
SEEDLER = (100, 101, 102)                         # geliştirme seed bloğu (K4 tarama 100–104 ile aynı blok; K5 1000+/2000+ ile çakışmaz)


def simdi():
    return datetime.now().isoformat(timespec="seconds")


def sha256(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomik_json(yol, veri):
    yol = Path(yol)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, yol)


def m_hesapla(veri, kol):
    """Kolun head-lr çarpanı. RC: mühürlü kuralın TEK uygulama noktası `r_hyp_uret.psi(K, 'C')` (aday C = yalnız H05;
    lr = 11.5 kaynak, B 1024) — yeniden yazılmaz."""
    if kol == "B0":
        return 1.0
    sys.path.insert(0, str(SCRIPTS))
    import r_hyp_uret as R  # GPU'suz; torch import etmez
    p = R.psi(VERI_K[veri], "C")
    assert abs(p["lr"] - 11.5) < 1e-12 and p["batch_size"] == 1024, p   # aday C: yalnız m değişir
    return float(p["m"])


def ls_marj_opt(K, eps=LS_EPS):
    """LS ε altında CE'nin optimum doğru−diğer logit farkı: log(K(1−ε)/ε + 1) (H05b kartı; K=100 → 5.99)."""
    return math.log(K * (1 - eps) / eps + 1)


# ════════════════════════════════════════ ÖLÇÜM KANCASI ════════════════════════════════════════
class Olcer:
    def __init__(self, torch, aralik, K, eps, m):
        self.t = torch
        self.aralik, self.K, self.eps, self.m = int(aralik), int(K), float(eps), float(m)
        self.aktif = False          # yalnız ölçülen koşum (ısınma koşusunda False)
        self.main_icinde = False
        self.model = None
        self.opt = None
        self.adim = 0               # tamamlanan optimizer adımı (ölçülen koşum)
        self.adim_toplam = None
        self.satir = []             # (adim, varlik, olcut, deger)
        self._bekleyen = None       # pre-hook → post-hook arası ölçüm durumu
        self._h = self._z = self._out = None
        self.son_y = None
        self.w0 = None              # adım-1 öncesi ağırlıklar (float32)
        self.pencere_onceki = None  # bir önceki ölçüm anındaki ağırlıklar (lookahead dahil pencere hareketi)
        self.rec_hata = []
        self.sinif_rel_dw_top = None
        self.sinif_g_top = None
        self.sinif_n = 0
        self.lr_oran = []
        self.sonlu_degil = 0
        self.hooks = []

    # ── model bağlama ──
    def bagla(self, model):
        self.model = model
        isimler = dict(model.named_parameters())
        assert isinstance(model[7], self.t.nn.Linear) and model[7].bias is None, "head = model[7] nn.Linear(bias=False) bekleniyordu"
        assert isimler["7.weight"] is model[7].weight
        self.isim = isimler
        self.varlik = {
            "head": ["7.weight"],
            "blok1": ["2.conv1.weight", "2.conv2.weight"],
            "blok2": ["3.conv1.weight", "3.conv2.weight"],
            "blok3": ["4.conv1.weight", "4.conv2.weight"],
            "bn_bias": [k for k in isimler if "norm" in k and k.endswith(".bias")],
            "beyaz_bias": ["0.bias"],
        }
        self.varlik["govde"] = self.varlik["blok1"] + self.varlik["blok2"] + self.varlik["blok3"]
        for v, ad in self.varlik.items():
            for k in ad:
                assert k in isimler, f"{v}: parametre yok {k}"
        self.izlenen = sorted({k for ad in self.varlik.values() for k in ad})
        self.hooks.append(model[7].register_forward_hook(self._head_ileri))
        self.hooks.append(model.register_forward_hook(self._model_ileri))

    def _head_ileri(self, mod, inp, out):
        if self.aktif and mod.training:
            self._h, self._z = inp[0].detach(), out.detach()

    def _model_ileri(self, mod, inp, out):
        if self.aktif and mod.training:
            self._out = out.detach()

    def olcum_adimi(self, k):
        return k == 1 or k % self.aralik == 0 or (self.adim_toplam is not None and k == self.adim_toplam)

    def _ekle(self, k, varlik, olcut, deger):
        self.satir.append((k, varlik, olcut, deger))

    def _norm2(self, tensorler):
        t = self.t
        if not tensorler:
            return t.zeros((), device="cuda")
        return t.stack([x.float().pow(2).sum() for x in tensorler]).sum()

    # ── optimizer kancaları ──
    def pre(self, opt, args, kwargs):
        if not self.aktif or self.model is None:
            return
        if self.opt is None:
            self.opt = opt
            self._grup_bul()
        k = self.adim + 1
        if self.w0 is None:
            self.w0 = {n: self.isim[n].detach().float().clone() for n in self.izlenen}
        if not self.olcum_adimi(k):
            return
        t = self.t
        P = self.isim
        once = {n: P[n].detach().float().clone() for n in self.izlenen}
        sk = {}                                  # ad → 0-boyutlu tensör
        for v, ad in self.varlik.items():
            g = [P[n].grad for n in ad if P[n].grad is not None]
            sk[(v, "g_norm")] = self._norm2(g).sqrt()
            sk[(v, "w_norm")] = self._norm2([once[n] for n in ad]).sqrt()
            sk[(v, "grad_var")] = t.tensor(float(len(g) > 0), device="cuda")
            if self.pencere_onceki is not None:
                sk[(v, "pencere_dw_norm")] = self._norm2([once[n] - self.pencere_onceki[n] for n in ad]).sqrt()
        self.pencere_onceki = once
        # head sınıf (satır) başına gradyan ve pozitif/negatif ayrışım
        W = once["7.weight"]                                   # K×d
        G = P["7.weight"].grad.float()                         # K×d (autograd, fp16 → fp32)
        g_sat = G.norm(dim=1)                                  # K
        sk[("head", "sinif_g_ort")] = g_sat.mean()
        q = t.quantile(g_sat, t.tensor([0.1, 0.5, 0.9], device=g_sat.device))
        sk[("head", "sinif_g_p10")], sk[("head", "sinif_g_med")], sk[("head", "sinif_g_p90")] = q[0], q[1], q[2]
        sk[("head", "sinif_w_ort")] = W.norm(dim=1).mean()
        if self._h is not None and self._out is not None and self.son_y is not None and len(self.son_y) == len(self._h):
            h = self._h.float()                                # B×d
            out = self._out.float()                            # B×K (ölçek çarpanı sonrası, CE'ye giden)
            z = self._z.float()                                # B×K (ölçek öncesi)
            s = float(self.model[8].scale)                     # Mul(scaling_factor) = hyp.net.scaling_factor (1/9)
            y = self.son_y.long()
            B, K = out.shape
            Mh = t.nn.functional.one_hot(y, K).float()
            ytil = (1 - self.eps) * Mh + self.eps / K          # PyTorch LS hedefi
            pr = t.softmax(out, 1)
            D = s * (pr - ytil)                                # dL/dz (loss = toplam; reduction='none'.sum())
            Gpos = (D * Mh).T @ h
            Gneg = (D * (1 - Mh)).T @ h
            Grec = Gpos + Gneg
            sk[("head", "kanca_rec_hata")] = (Grec - G).norm() / G.norm().clamp_min(1e-30)
            gp, gn = Gpos.norm(dim=1), Gneg.norm(dim=1)
            sk[("head", "sinif_gpos_ort")] = gp.mean()
            sk[("head", "sinif_gneg_ort")] = gn.mean()
            sk[("head", "sinif_pos_pay_ort")] = (gp / (gp + gn).clamp_min(1e-30)).mean()
            sayi = Mh.sum(0)
            sk[("head", "sinif_batchta_yok_orani")] = (sayi == 0).float().mean()
            sk[("head", "sinif_batch_ornek_ort")] = sayi.mean()
            sk[("head", "olcek_tutarlilik")] = (z * s - out).norm() / out.norm().clamp_min(1e-30)   # ≈0: out = s·z
            # batch logit istatistikleri (CE'ye giden ölçekli çıktı)
            dog = out.gather(1, y[:, None]).squeeze(1)
            diger = out.masked_fill(Mh.bool(), float("-inf")).max(1).values
            sk[("batch", "dogru_logit_ort")] = dog.mean()
            sk[("batch", "maxdiger_logit_ort")] = diger.mean()
            sk[("batch", "marj_ort")] = (dog - diger).mean()
            sk[("batch", "p_dogru_ort")] = pr.gather(1, y[:, None]).mean()
            sk[("batch", "acc")] = (out.argmax(1) == y).float().mean()
            sk[("batch", "logit_norm_ort")] = out.norm(dim=1).mean()
        # lr'ler (bu adımda kullanılacak)
        g = self.opt.param_groups
        lr_g, lr_h, lr_b = g[self.gi_govde]["lr"], g[self.gi_head]["lr"], g[self.gi_bn]["lr"]
        self._bekleyen = {"k": k, "once": once, "sk": sk, "g_sat": g_sat,
                          "lr": {"lr_govde": lr_g, "lr_head": lr_h, "lr_bn": lr_b}}

    def post(self, opt, args, kwargs):
        if not self.aktif or self.model is None:
            return
        self.adim += 1
        b, self._bekleyen = self._bekleyen, None
        if b is None:
            return
        assert b["k"] == self.adim
        t = self.t
        P = self.isim
        sk = b["sk"]
        dw = {n: P[n].detach().float() - b["once"][n] for n in self.izlenen}
        for v, ad in self.varlik.items():
            sk[(v, "dw_norm")] = self._norm2([dw[n] for n in ad]).sqrt()
        W = b["once"]["7.weight"]
        r = dw["7.weight"].norm(dim=1) / W.norm(dim=1).clamp_min(1e-30)     # sınıf başı ||Δw_c||/||w_c||
        sk[("head", "sinif_rel_dw_ort")] = r.mean()
        q = t.quantile(r, t.tensor([0.1, 0.5, 0.9], device=r.device))
        sk[("head", "sinif_rel_dw_p10")], sk[("head", "sinif_rel_dw_med")], sk[("head", "sinif_rel_dw_p90")] = q[0], q[1], q[2]
        if b["k"] > 1:   # sınıf başı koşum ortalamaları (adım 1 hariç: momentum tamponu boş)
            self.sinif_rel_dw_top = r if self.sinif_rel_dw_top is None else self.sinif_rel_dw_top + r
            self.sinif_g_top = b["g_sat"] if self.sinif_g_top is None else self.sinif_g_top + b["g_sat"]
            self.sinif_n += 1
        anahtar = list(sk)
        degerler = t.stack([sk[a].float().reshape(()) for a in anahtar]).cpu().tolist()   # TEK senkron
        d = dict(zip(anahtar, degerler))
        for v in self.varlik:
            w = d[(v, "w_norm")]
            d[(v, "rel_dw")] = d[(v, "dw_norm")] / w if w > 0 else float("nan")
            d[(v, "rel_g")] = d[(v, "g_norm")] / w if w > 0 else float("nan")
            if (v, "pencere_dw_norm") in d:
                d[(v, "pencere_rel_dw")] = d[(v, "pencere_dw_norm")] / w if w > 0 else float("nan")
        for a, x in b["lr"].items():
            d[("opt", a)] = float(x)
        d[("opt", "lr_head_govde_orani")] = b["lr"]["lr_head"] / b["lr"]["lr_govde"]
        self.lr_oran.append(d[("opt", "lr_head_govde_orani")])
        if ("head", "kanca_rec_hata") in d:
            self.rec_hata.append(d[("head", "kanca_rec_hata")])
        for (v, o), x in d.items():
            sifir_baslangic = o.startswith(("rel_", "pencere_rel")) and d.get((v, "w_norm"), 1.0) == 0.0  # sıfır-başlatılmış bias (adım 1)
            if not math.isfinite(x) and not sifir_baslangic:
                self.sonlu_degil += 1
            self._ekle(b["k"], v, o, x)

    def _grup_bul(self):
        g = self.opt.param_groups
        hid = id(self.model[7].weight)
        self.gi_head = next(i for i, gr in enumerate(g) if any(id(p) == hid for p in gr["params"]))
        c1 = id(self.isim["2.conv1.weight"])
        self.gi_govde = next(i for i, gr in enumerate(g) if any(id(p) == c1 for p in gr["params"]))
        bn = id(self.isim[self.varlik["bn_bias"][0]])
        self.gi_bn = next(i for i, gr in enumerate(g) if any(id(p) == bn for p in gr["params"]))
        assert len(g[self.gi_head]["params"]) == 1, "head grubu yalnız head ağırlığını içermeli (H05 varyantı)"


def kancalari_tak(rk, olc, torch, n_egitim_adim_epoch, epochs):
    """rk.varyant_yukle'yi sarar: yüklenen modüle çalışma-zamanı sarmalayıcıları takar (dosya değişmez)."""
    orj_yukle = rk.varyant_yukle

    def yukle(yol):
        mod = orj_yukle(yol)
        orj_make, orj_main, OrjLoader = mod.make_net, mod.main, mod.CifarLoader

        def make_net(*a, **k):
            net = orj_make(*a, **k)
            if olc.main_icinde and olc.aktif:
                olc.bagla(net)
            return net

        class IzliLoader(OrjLoader):
            def __iter__(self):
                for x, y in OrjLoader.__iter__(self):
                    if self.shuffle:          # eğitim yükleyicisi
                        olc.son_y = y
                    yield x, y

        def main(run, *a, **k):
            olc.aktif = (run != "warmup")
            olc.main_icinde = True
            try:
                return orj_main(run, *a, **k)
            finally:
                olc.main_icinde = False
                if run != "warmup":
                    olc.aktif = False

        mod.make_net, mod.main, mod.CifarLoader = make_net, main, IzliLoader
        return mod

    rk.varyant_yukle = yukle
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook
    h1 = register_optimizer_step_pre_hook(olc.pre)
    h2 = register_optimizer_step_post_hook(olc.post)
    olc.adim_toplam = math.ceil(n_egitim_adim_epoch * epochs)
    return (h1, h2)


# ════════════════════════════════════════ SON DEĞERLENDİRME ════════════════════════════════════════
def logit_istat(torch, logit, y, K):
    logit = logit.float()
    y = y.long()
    pr = torch.softmax(logit, 1)
    Mh = torch.nn.functional.one_hot(y, K).bool()
    dog = logit.gather(1, y[:, None]).squeeze(1)
    diger = logit.masked_fill(Mh, float("-inf")).max(1).values
    marj = dog - diger
    pd = pr.gather(1, y[:, None]).squeeze(1)
    return {"acc": float((logit.argmax(1) == y).float().mean()),
            "p_dogru_ort": float(pd.mean()), "p_dogru_med": float(pd.median()),
            "marj_ort": float(marj.mean()), "marj_med": float(marj.median()),
            "marj_ls_orani": float(marj.mean()) / ls_marj_opt(K),
            "dogru_logit_ort": float(dog.mean()), "maxdiger_logit_ort": float(diger.mean()),
            "logit_norm_ort": float(logit.norm(dim=1).mean()),
            "nll": float(torch.nn.functional.cross_entropy(logit, y))}, pd, marj


# ════════════════════════════════════════ kos ════════════════════════════════════════
def cmd_kos(a):
    if a.veri not in VERI_K or a.kol not in KOLLAR:
        print("HATA: veri/kol geçersiz", file=sys.stderr)
        return 2
    rd = Path(a.cikti)
    rd.mkdir(parents=True, exist_ok=True)
    import torch
    print(f"[mek] torch {torch.__version__} cuda_mevcut={torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():   # sessiz CPU düşüşü YOK (hesaplama-kaynagi.md)
        print("[mek] HATA: CUDA yok — bu ölçüm GPU'da koşar; CPU'ya düşülmez.", file=sys.stderr)
        return 4
    print(f"[mek] cihaz: cuda:0 / {torch.cuda.get_device_name(0)}", flush=True)
    vyol = WS / VARYANT
    vsha = sha256(vyol)
    if not vsha.startswith(VARYANT_SHA_ON):
        print(f"[mek] HATA: varyant sha {vsha[:12]} ≠ mühür {VARYANT_SHA_ON}", file=sys.stderr)
        return 2
    K = VERI_K[a.veri]
    m = m_hesapla(a.veri, a.kol)
    split = json.loads((WS / "data" / "splits" / f"{a.veri}_val.json").read_text(encoding="utf-8"))
    n_eg = int(split["n_train_split"])
    B = 1024
    adim_epoch = n_eg // B                           # drop_last (CifarLoader.__len__)
    hyp_opt = {"head_lr_mult": m}
    if a.hedef_adim is not None and a.epoch is not None:
        print("HATA: --hedef-adim ile --epoch birlikte verilemez", file=sys.stderr)
        return 2
    if a.hedef_adim is not None:
        epochs = (a.hedef_adim - 0.5) / adim_epoch
        hyp_opt["train_epochs"] = epochs
        rejim = f"esit_adim_{a.hedef_adim}"
    elif a.epoch is not None:
        epochs = float(a.epoch)
        hyp_opt["train_epochs"] = epochs
        rejim = f"epoch_{epochs:g}"
    else:
        epochs = 9.9
        rejim = "recete_9.9ep"
    adim_beklenen = math.ceil(adim_epoch * epochs)
    if a.hedef_adim is not None:
        assert adim_beklenen == a.hedef_adim, (adim_beklenen, a.hedef_adim)

    sys.path.insert(0, str(SCRIPTS))
    import rakip_kos as rk
    olc = Olcer(torch, a.olcum_aralik, K, LS_EPS, m)
    kancalar = kancalari_tak(rk, olc, torch, adim_epoch, epochs)
    argv = ["--betik", "airbench94", "--varyant", VARYANT, "--veri", a.veri, "--bolum", "val", "--seed", str(a.seed),
            "--cihaz", "cuda", "--norm", "kaynak", "--hyp-json", json.dumps({"opt": hyp_opt}), "--cikti", str(rd)]
    if a.isinma_epoch > 0:
        argv += ["--isinma", "--isinma-epoch", str(a.isinma_epoch), "--isinma-birak"]
    print(f"[mek] veri={a.veri} K={K} kol={a.kol} m={m:g} rejim={rejim} epoch={epochs:.6g} adim_beklenen={adim_beklenen} "
          f"olcum_aralik={a.olcum_aralik} seed={a.seed}", flush=True)
    rc = rk.main(argv)
    for h in kancalar:
        h.remove()
    if rc != 0:
        print(f"[mek] köprü rc={rc}", file=sys.stderr)
        return rc

    # ── son değerlendirme (ölçüm dışı; model = köprünün ölçülen koşumu, P6) ──
    import port_ortak as _po
    S = _po.SON
    model = S["model"]
    mod = sys.modules[Path(VARYANT).stem]
    metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    adim = int(metrics["adim"])
    son_satir = []
    sinif_satir = []
    ozet = {}
    model.eval()
    with torch.no_grad():
        vl = S["test_loader"]
        yv = vl.labels
        ist0, pd0, mj0 = logit_istat(torch, mod.infer(model, vl, tta_level=0), yv, K)
        ist2, _, _ = logit_istat(torch, mod.infer(model, vl, tta_level=int(mod.hyp["net"]["tta_level"])), yv, K)
        tl = S["train_loader"]
        N = len(tl.labels)
        n_alt = min(10000, N)
        idx_alt = torch.arange(n_alt, device=tl.labels.device) * (N // n_alt)   # adımlı alt küme (Tiny train.pt sınıf-sıralı)
        alt = type("Alt", (), {})()
        alt.images, alt.labels, alt.normalize = tl.images[idx_alt], tl.labels[idx_alt], tl.normalize
        iste, pde, mje = logit_istat(torch, mod.infer(model, alt, tta_level=0), alt.labels, K)
        for kume, ist in (("val_notta", ist0), ("val_tta", ist2), ("egitim_alt_notta", iste)):
            for o, x in ist.items():
                son_satir.append((kume, "model", o, x))
        # ağırlık hareketi (adım-1 öncesi → son; lookahead son güncellemesi dahil)
        P = dict(model.named_parameters())
        for v, ad in olc.varlik.items():
            w0 = math.sqrt(sum(float(olc.w0[n].pow(2).sum()) for n in ad))
            wT = math.sqrt(sum(float(P[n].detach().float().pow(2).sum()) for n in ad))
            dT = math.sqrt(sum(float((P[n].detach().float() - olc.w0[n]).pow(2).sum()) for n in ad))
            son_satir += [("agirlik", v, "w_norm_bas", w0), ("agirlik", v, "w_norm_son", wT),
                          ("agirlik", v, "toplam_rel_hareket", dT / w0 if w0 > 0 else float("nan"))]
        W0, WT = olc.w0["7.weight"], P["7.weight"].detach().float()
        rel_c = ((WT - W0).norm(dim=1) / W0.norm(dim=1)).cpu().tolist()
        w0c, wTc = W0.norm(dim=1).cpu().tolist(), WT.norm(dim=1).cpu().tolist()
        acc_c, pd_c, mj_c, pde_c = [], [], [], []
        yvc, yec = yv.cpu(), alt.labels.cpu()
        pd0c, mj0c, pdec = pd0.cpu(), mj0.cpu(), pde.cpu()
        tah0 = mod.infer(model, vl, tta_level=0).float().argmax(1).cpu()
        for c in range(K):
            mv, me = yvc == c, yec == c
            acc_c.append(float((tah0[mv] == c).float().mean()) if mv.any() else float("nan"))
            pd_c.append(float(pd0c[mv].mean()) if mv.any() else float("nan"))
            mj_c.append(float(mj0c[mv].mean()) if mv.any() else float("nan"))
            pde_c.append(float(pdec[me].mean()) if me.any() else float("nan"))
        ort_rel = (olc.sinif_rel_dw_top / max(1, olc.sinif_n)).cpu().tolist()
        ort_g = (olc.sinif_g_top / max(1, olc.sinif_n)).cpu().tolist()
        for c in range(K):
            for o, x in (("val_acc_notta", acc_c[c]), ("val_p_dogru", pd_c[c]), ("val_marj", mj_c[c]),
                         ("egitim_alt_p_dogru", pde_c[c]), ("w_norm_bas", w0c[c]), ("w_norm_son", wTc[c]),
                         ("toplam_rel_hareket", rel_c[c]), ("kosum_ort_rel_dw", ort_rel[c]), ("kosum_ort_g", ort_g[c])):
                sinif_satir.append((c, o, x))

    # ── koşum özetleri (adım 1 hariç ölçüm adımlarının ortalaması) ──
    def kosum_ort(v, o):
        xs = [x for (k, vv, oo, x) in olc.satir if vv == v and oo == o and k > 1 and math.isfinite(x)]
        return sum(xs) / len(xs) if xs else float("nan")

    for v in ("head", "blok1", "blok2", "blok3", "govde"):
        ozet[f"mek_{v}_rel_dw_ort"] = kosum_ort(v, "rel_dw")
        ozet[f"mek_{v}_rel_g_ort"] = kosum_ort(v, "rel_g")
        ozet[f"mek_{v}_pencere_rel_dw_ort"] = kosum_ort(v, "pencere_rel_dw")
    ozet["mek_head_govde_rel_dw_orani"] = ozet["mek_head_rel_dw_ort"] / ozet["mek_govde_rel_dw_ort"]
    for o in ("sinif_g_ort", "sinif_rel_dw_ort", "sinif_gpos_ort", "sinif_gneg_ort", "sinif_pos_pay_ort", "sinif_w_ort",
              "sinif_batchta_yok_orani"):
        ozet[f"mek_{o}"] = kosum_ort("head", o)
    for o in ("marj_ort", "p_dogru_ort", "acc", "logit_norm_ort"):
        ozet[f"mek_batch_{o}"] = kosum_ort("batch", o)
    sd = {(k, v, o): x for (k, v, o, x) in son_satir}
    for kume in ("val_notta", "val_tta", "egitim_alt_notta"):
        for o in ("p_dogru_ort", "marj_ort", "marj_ls_orani", "acc", "nll", "logit_norm_ort"):
            ozet[f"mek_{kume}_{o}"] = sd[(kume, "model", o)]
    for v in ("head", "govde"):
        ozet[f"mek_{v}_toplam_rel_hareket"] = sd[("agirlik", v, "toplam_rel_hareket")]
    n_olcum = len({k for (k, *_r) in olc.satir})
    ozet.update({
        "mek_veri": a.veri, "mek_K": K, "mek_kol": a.kol, "mek_m": m, "mek_rejim": rejim, "mek_epoch_hyp": epochs,
        "mek_adim_beklenen": adim_beklenen, "mek_adim_olculen_kanca": olc.adim, "mek_olcum_sayisi": n_olcum,
        "mek_olcum_aralik": a.olcum_aralik,
        "mek_olcum_sonlu": int(olc.sonlu_degil == 0), "mek_sonlu_degil_sayisi": olc.sonlu_degil,
        "mek_kanca_rec_hata_maks": max(olc.rec_hata) if olc.rec_hata else float("nan"),
        "mek_kanca_rec_hata_med": sorted(olc.rec_hata)[len(olc.rec_hata) // 2] if olc.rec_hata else float("nan"),
        "mek_head_lr_orani_hata": max(abs(x - m) / m for x in olc.lr_oran) if olc.lr_oran else float("nan"),
        "mek_adim_tutarli": int(olc.adim == adim == adim_beklenen),
        "mek_ls_marj_opt": ls_marj_opt(K),
    })
    # ── yaz ──
    with open(rd / "olcum_adim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["adim", "varlik", "olcut", "deger"])
        for k, v, o, x in olc.satir:
            w.writerow([k, v, o, repr(float(x))])
    with open(rd / "olcum_son.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kume", "varlik", "olcut", "deger"])
        for r in son_satir:
            w.writerow([r[0], r[1], r[2], repr(float(r[3]))])
    with open(rd / "olcum_sinif.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sinif", "olcut", "deger"])
        for r in sinif_satir:
            w.writerow([r[0], r[1], repr(float(r[2]))])
    meta = {"betik": "scripts/mek_head_olcum.py", "betik_sha256": sha256(Path(__file__)), "varyant": VARYANT,
            "varyant_sha256": vsha, "veri": a.veri, "K": K, "kol": a.kol, "m": m, "rejim": rejim, "epoch": epochs,
            "adim_epoch": adim_epoch, "seed": a.seed, "olcum_aralik": a.olcum_aralik, "isinma_epoch": a.isinma_epoch,
            "ls_eps": LS_EPS, "bolum": "val", "test_okundu": False, "zaman": simdi(),
            "not": "post-hoc mekanizma ölçümü (makale için sonradan eklendi — deney-gelistirici); süre deneyi DEĞİL"}
    atomik_json(rd / "mek_meta.json", meta)
    metrics.update(ozet)
    atomik_json(rd / "metrics.json", metrics)
    print(f"[mek] BİTTİ val_acc={metrics.get('val_acc'):.4f} head_rel_dw={ozet['mek_head_rel_dw_ort']:.4g} "
          f"govde_rel_dw={ozet['mek_govde_rel_dw_ort']:.4g} sinif_g={ozet['mek_sinif_g_ort']:.4g} "
          f"val_p_dogru={ozet['mek_val_notta_p_dogru_ort']:.4f} rec_hata_maks={ozet['mek_kanca_rec_hata_maks']:.3g} "
          f"olcum={n_olcum} adim={olc.adim}/{adim_beklenen} sonlu={ozet['mek_olcum_sonlu']}", flush=True)
    if not ozet["mek_adim_tutarli"]:
        print("[mek] HATA: adım sayısı tutarsız (kanca/köprü/beklenen)", file=sys.stderr)
        return 6
    return 0


# ════════════════════════════════════════ kuyruk-yaz ════════════════════════════════════════
KUYRUK_KOLLARI = [  # (varyant, veri, kol, hedef_adim)
    ("MEK_B0_c10", "cifar10", "B0", None),
    ("MEK_B0_c100", "cifar100", "B0", None),
    ("MEK_RC_c100", "cifar100", "RC", None),
    ("MEK_B0_tiny", "tinyimagenet32", "B0", None),
    ("MEK_RC_tiny", "tinyimagenet32", "RC", None),
    ("MEK_B0_tinyES", "tinyimagenet32", "B0", 426),   # CIFAR reçetesinin adım sayısı: ceil(⌊45000/1024⌋·9.9) = 426
    ("MEK_RC_tinyES", "tinyimagenet32", "RC", 426),
]


def cmd_kuyruk_yaz(a):
    py = (WS / "env" / ".venv" / "Scripts" / "python.exe").as_posix()
    sk = Path(os.environ.get("SK", "E:/yzmakaleuretimskill/.claude/skills/konudan-makale/scripts"))
    if str(sk).startswith("/e/"):
        sk = Path("E:/" + str(sk)[3:])
    jsonl = WS / "kuyruk" / f"{a.ad}.jsonl"
    if jsonl.exists():
        print(f"HATA: {jsonl} zaten var (üzerine yazılmaz)", file=sys.stderr)
        return 2
    n = 0
    for asama, seedler in ((2, (SEEDLER[0],)), (3, SEEDLER[1:])):
        for s in seedler:
            for v, veri, kol, hadim in KUYRUK_KOLLARI:
                m = m_hesapla(veri, kol)
                kom = [py, (SCRIPTS / "mek_head_olcum.py").as_posix(), "kos", "--veri", veri, "--kol", kol,
                       "--seed", str(s), "--cikti", "{RUN_DIR}"]
                if hadim:
                    kom += ["--hedef-adim", str(hadim)]
                min_adim = 3 * (int(json.loads((WS / "data" / "splits" / f"{veri}_val.json").read_text(encoding="utf-8"))["n_train_split"]) // 1024)
                kural = json.dumps({"nan_kes": True, "min_adim": min_adim, "alt_sinir": {"val_acc": 0.02}, "sabit_sn": 600},
                                   separators=(",", ":"))
                etiket = (f"MEKANİZMA (post-hoc, val): {veri} K={VERI_K[veri]} kol={kol} m={m:g} "
                          f"{'eşit-adım 426' if hadim else 'reçete 9.9 ep'}; ölçüm kancası, süre deneyi değil")
                cmd = [sys.executable, str(sk / "kuyruk.py"), "--kok", str(WS), "ekle", a.ad, "--varyant", v, "--seed", str(s),
                       "--etiket", etiket, "--hipotez", "MEK", "--ebeveyn", "MEK_B0_c10" if v != "MEK_B0_c10" else "",
                       "--gpu-zorunlu", "--zaman-siniri-dk", "30", "--asama", str(asama), "--kural", kural, "--"] + kom
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    print(r.stdout, r.stderr, file=sys.stderr)
                    return r.returncode
                n += 1
    print(f"yazıldı: {jsonl} ({n} satır)")
    return 0


# ════════════════════════════════════════ topla ════════════════════════════════════════
def _ort_sd(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return float("nan"), float("nan"), 0
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else float("nan")
    return mu, sd, len(xs)


def cmd_topla(a):
    out = Path(a.cikti_dir)
    out.mkdir(parents=True, exist_ok=True)
    kos = []
    for d in sorted((WS / "runs").glob("*/")):
        cfg, done = d / "config.json", d / ".done"
        if not (cfg.exists() and done.exists() and (d / "mek_meta.json").exists()):
            continue
        c = json.loads(cfg.read_text(encoding="utf-8"))
        if c.get("kuyruk") != a.kuyruk:
            continue
        j = json.loads(done.read_text(encoding="utf-8"))
        if j.get("rc") != 0:
            print(f"[topla] atlandı (rc={j.get('rc')}): {d.name}")
            continue
        mm = json.loads((d / "mek_meta.json").read_text(encoding="utf-8"))
        met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        kos.append({"run_id": d.name, "dir": d, "varyant": c["varyant"], "veri": mm["veri"], "K": mm["K"], "kol": mm["kol"],
                    "m": mm["m"], "rejim": mm["rejim"], "seed": mm["seed"], "met": met})
    if not kos:
        print("[topla] koşum yok")
        return 3
    bas = ["run_id", "varyant", "veri", "K", "kol", "m", "rejim", "seed"]
    adim_sat = []
    with open(out / "olcum_adim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(bas + ["adim", "adim_toplam", "t_oran", "varlik", "olcut", "deger"])
        for k in kos:
            T = int(k["met"]["adim"])
            with open(k["dir"] / "olcum_adim.csv", encoding="utf-8") as g:
                for r in csv.DictReader(g):
                    sat = [k[x] for x in bas] + [r["adim"], T, f"{int(r['adim']) / T:.6f}", r["varlik"], r["olcut"], r["deger"]]
                    w.writerow(sat)
                    adim_sat.append((k["varyant"], k["veri"], k["K"], k["kol"], k["m"], k["rejim"], int(r["adim"]) / T,
                                     r["varlik"], r["olcut"], float(r["deger"])))
    with open(out / "olcum_son.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(bas + ["kume", "varlik", "olcut", "deger"])
        for k in kos:
            with open(k["dir"] / "olcum_son.csv", encoding="utf-8") as g:
                for r in csv.DictReader(g):
                    w.writerow([k[x] for x in bas] + [r["kume"], r["varlik"], r["olcut"], r["deger"]])
    with open(out / "olcum_sinif.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(bas + ["sinif", "olcut", "deger"])
        for k in kos:
            with open(k["dir"] / "olcum_sinif.csv", encoding="utf-8") as g:
                for r in csv.DictReader(g):
                    w.writerow([k[x] for x in bas] + [r["sinif"], r["olcut"], r["deger"]])
    # eğri (figür verisi): t/T 20 kutu × kol × (varlık, ölçüt), seed'ler üzerinden ortalama
    kutu = {}
    for (v, veri, K, kol, m, rej, to, var, olc_, x) in adim_sat:
        if not math.isfinite(x):
            continue
        b = min(19, int(to * 20))
        kutu.setdefault((v, veri, K, kol, m, rej, b, var, olc_), []).append(x)
    with open(out / "olcum_egri.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["varyant", "veri", "K", "kol", "m", "rejim", "t_kutu_orta", "varlik", "olcut", "ort", "n_nokta"])
        for key in sorted(kutu, key=lambda z: tuple(str(t) for t in z)):
            xs = kutu[key]
            w.writerow(list(key[:6]) + [f"{(key[6] + 0.5) / 20:.3f}", key[7], key[8], repr(sum(xs) / len(xs)), len(xs)])
    # özet: koşum-düzeyi mek_* ve doğruluk alanları, seed'ler üzerinden
    alanlar = sorted({x for k in kos for x, v in k["met"].items() if (x.startswith("mek_") and isinstance(v, (int, float))
                                                                        and not isinstance(v, bool))}
                     | {"val_acc", "val_acc_notta", "val_nll", "val_ece", "egitim_sure_sn", "adim"})
    gruplar = {}
    for k in kos:
        gruplar.setdefault((k["varyant"], k["veri"], k["K"], k["kol"], k["m"], k["rejim"]), []).append(k)
    ozet = {}
    with open(out / "ozet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["varyant", "veri", "K", "kol", "m", "rejim", "olcut", "n", "ort", "sd", "min", "maks", "seedler"])
        for g, ks in sorted(gruplar.items(), key=lambda z: (z[0][2], z[0][5], z[0][3])):
            for al in alanlar:
                xs = [k["met"].get(al) for k in ks]
                xs = [float(x) for x in xs if isinstance(x, (int, float))]
                mu, sd, n = _ort_sd(xs)
                ozet[(g[0], al)] = (mu, {k["seed"]: k["met"].get(al) for k in ks})
                w.writerow(list(g) + [al, n, repr(mu), repr(sd), repr(min(xs)) if xs else "", repr(max(xs)) if xs else "",
                                      " ".join(str(k["seed"]) for k in ks)])
    ongoru_yaz(out, ozet)
    print(f"[topla] {len(kos)} koşum → {out} (olcum_adim/olcum_son/olcum_sinif/olcum_egri/ozet/ongoru .csv)")
    return 0


def ongoru_yaz(out, ozet):
    """ONCEDEN.md'deki öngörülerin MEKANİK değerlendirmesi (ölçütler orada, ölçümden önce yazıldı). n=3 seed → betimsel."""
    def o(v, al):
        return ozet.get((v, al), (float("nan"), {}))[0]

    def esli_fark(v1, v2, al):
        a_, b_ = ozet.get((v1, al), (None, {}))[1], ozet.get((v2, al), (None, {}))[1]
        ss = sorted(set(a_) & set(b_))
        d = [float(a_[s]) - float(b_[s]) for s in ss if a_[s] is not None and b_[s] is not None]
        return (sum(d) / len(d) if d else float("nan")), len(d), sum(1 for x in d if x > 0)

    sat = []

    def ekle(pid, aciklama, deger, esik, ok, rejim="recete", bilesen=None):
        eksik = any(not math.isfinite(x) for x in (bilesen or []))
        durum = "VERİ_YOK" if (eksik or deger is None or (isinstance(deger, float) and not math.isfinite(deger))) else (
            "BETİMSEL" if esik == "—" else ("DESTEK" if ok else "YANLIŞLANDI"))
        sat.append([pid, rejim, aciklama, deger, esik, durum])

    for suf, rej in (("tiny", "recete"), ("tinyES", "esit_adim_426")):
        H = {k: o(f"MEK_B0_{k}", "mek_head_rel_dw_ort") for k in ("c10", "c100", suf)}
        Gv = {k: o(f"MEK_B0_{k}", "mek_govde_rel_dw_ort") for k in ("c10", "c100", suf)}
        Sg = {k: o(f"MEK_B0_{k}", "mek_sinif_g_ort") for k in ("c10", "c100", suf)}
        if rej == "recete":
            ekle("P1a-1", "B0 head rel_dw: c10 > c100", H["c100"] / H["c10"], "oran < 1", H["c100"] < H["c10"], rej)
            ekle("P1b", "B0 head rel_dw oranı c100/c10 ≤ 0.8", H["c100"] / H["c10"], "≤ 0.8", H["c100"] / H["c10"] <= 0.8, rej)
            r_h, r_g = H["c100"] / H["c10"], Gv["c100"] / Gv["c10"]
            ekle("P1c-100", "B0 (head oranı)/(gövde oranı) c100/c10 ≤ 0.6", r_h / r_g, "≤ 0.6", r_h / r_g <= 0.6, rej)
            ekle("P1d-1", "B0 sınıf-başı ort. gradyan normu: c10 > c100", Sg["c100"] / Sg["c10"], "oran < 1", Sg["c100"] < Sg["c10"], rej)
            Rg = {k: o(f"MEK_B0_{k}", "mek_head_rel_g_ort") for k in ("c10", "c100")}
            Rgg = {k: o(f"MEK_B0_{k}", "mek_govde_rel_g_ort") for k in ("c10", "c100")}
            ekle("P1e", "(ikincil) B0 head ||g||/||w|| oranı c100/c10 ≤ 0.8", Rg["c100"] / Rg["c10"], "≤ 0.8",
                 Rg["c100"] / Rg["c10"] <= 0.8, rej)
            ekle("P1e-govde", "(ikincil, betimsel) B0 gövde ||g||/||w|| oranı c100/c10", Rgg["c100"] / Rgg["c10"], "—", True, rej)
        ekle("P1a-2", f"B0 head rel_dw: c100 > {suf}", H[suf] / H["c100"], "oran < 1", H[suf] < H["c100"], rej)
        r_h, r_g = H[suf] / H["c10"], Gv[suf] / Gv["c10"]
        ekle("P1c-200", f"B0 (head oranı)/(gövde oranı) {suf}/c10 ≤ 0.6", r_h / r_g, "≤ 0.6", r_h / r_g <= 0.6, rej)
        ekle("P1d-2", f"B0 sınıf-başı ort. gradyan normu: c100 > {suf}", Sg[suf] / Sg["c100"], "oran < 1", Sg[suf] < Sg["c100"], rej)
        for kk in (["c100", suf] if rej == "recete" else [suf]):
            b0, rc, ref = H[kk], o(f"MEK_RC_{kk}", "mek_head_rel_dw_ort"), H["c10"]
            kap = 1 - abs(math.log(rc / ref)) / abs(math.log(b0 / ref)) if all(map(math.isfinite, (b0, rc, ref))) and b0 != ref else float("nan")
            ekle(f"P2-{kk}", f"RC head rel_dw log-açığı kapama ({kk} vs B0_c10) ≥ 0.5", kap, "≥ 0.5", kap >= 0.5, rej)
            b0t, rct, reft = (o(f"MEK_B0_{kk}", "mek_head_toplam_rel_hareket"), o(f"MEK_RC_{kk}", "mek_head_toplam_rel_hareket"),
                              o("MEK_B0_c10", "mek_head_toplam_rel_hareket"))
            kapt = 1 - abs(math.log(rct / reft)) / abs(math.log(b0t / reft)) if all(map(math.isfinite, (b0t, rct, reft))) and b0t != reft else float("nan")
            ekle(f"P2t-{kk}", f"(ikincil) RC head toplam hareket log-açığı kapama ({kk}) ≥ 0.5", kapt, "≥ 0.5", kapt >= 0.5, rej)
        Pd = {k: o(f"MEK_B0_{k}", "mek_val_notta_p_dogru_ort") for k in ("c10", "c100", suf)}
        Mr = {k: o(f"MEK_B0_{k}", "mek_val_notta_marj_ls_orani") for k in ("c10", "c100", suf)}
        if rej == "recete":
            ekle("P3a", f"B0 val ort. p(doğru): c10 > c100 > {suf}", f"{Pd['c10']:.4f} / {Pd['c100']:.4f} / {Pd[suf]:.4f}",
                 "azalan", Pd["c10"] > Pd["c100"] > Pd[suf], rej, bilesen=list(Pd.values()))
            ekle("P3b", f"B0 val marj/LS-opt: c10 > c100 > {suf}", f"{Mr['c10']:.4f} / {Mr['c100']:.4f} / {Mr[suf]:.4f}",
                 "azalan", Mr["c10"] > Mr["c100"] > Mr[suf], rej, bilesen=list(Mr.values()))
        for kk in (["c100", suf] if rej == "recete" else [suf]):
            for al, ad in (("mek_val_notta_p_dogru_ort", "val p(doğru)"), ("mek_val_notta_marj_ort", "val marj"),
                           ("mek_egitim_alt_notta_p_dogru_ort", "(ikincil) eğitim-alt p(doğru)")):
                d, n, npoz = esli_fark(f"MEK_RC_{kk}", f"MEK_B0_{kk}", al)
                ekle(f"P3c-{kk}-" + {"mek_val_notta_p_dogru_ort": "p", "mek_val_notta_marj_ort": "marj",
                                         "mek_egitim_alt_notta_p_dogru_ort": "egitim_p"}[al],
                     f"RC − B0 {ad} ({kk}; seed-eşli ort, n={n}, pozitif {npoz}/{n}) > 0", d, "> 0", d > 0, rej)
            kismi = o(f"MEK_RC_{kk}", "mek_val_notta_p_dogru_ort") < Pd["c10"]
            ekle(f"P3d-{kk}", f"'kısmen' toparlanma: RC_{kk} val p(doğru) < B0_c10", o(f"MEK_RC_{kk}", "mek_val_notta_p_dogru_ort"),
                 f"< {Pd['c10']:.4f}", kismi, rej)
    with open(out / "ongoru.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "rejim", "aciklama", "deger", "esik", "durum"])
        for r in sat:
            w.writerow(r)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    k = sp.add_parser("kos")
    k.add_argument("--veri", required=True, choices=sorted(VERI_K))
    k.add_argument("--kol", required=True, choices=KOLLAR)
    k.add_argument("--seed", required=True, type=int)
    k.add_argument("--cikti", required=True)
    k.add_argument("--hedef-adim", type=int, default=None, help="aynı-adım rejimi: train_epochs = (N−0.5)/⌊n/B⌋")
    k.add_argument("--epoch", type=float, default=None, help="yalnız duman (kısaltılmış)")
    k.add_argument("--olcum-aralik", type=int, default=5)
    k.add_argument("--isinma-epoch", type=float, default=1.0, help="K4 protokolü: 1 (0 → ısınma yok)")
    t = sp.add_parser("topla")
    t.add_argument("--kuyruk", default=KUYRUK_AD)
    t.add_argument("--cikti-dir", default=str(CIKTI_VARSAYILAN))
    q = sp.add_parser("kuyruk-yaz")
    q.add_argument("--ad", default=KUYRUK_AD)
    a = p.parse_args(argv)
    return {"kos": cmd_kos, "topla": cmd_topla, "kuyruk-yaz": cmd_kuyruk_yaz}[a.komut](a)


if __name__ == "__main__":
    sys.exit(main())

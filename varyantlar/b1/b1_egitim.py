# -*- coding: utf-8 -*-
"""
b1_egitim.py — B1 eğitim döngüsü (rakip DIŞI; rakibin train.py reçetesinin GPU-yerleşik yeniden yazımı).

Reçete (rakip/Cutout/train.py @287f934e, birebir): SGD lr 0.1, momentum 0.9, Nesterov, wd 5e-4 (bütün parametreler),
batch 128, shuffle, drop_last YOK (DataLoader varsayılanı), 200 epoch, MultiStepLR [60,120,160] γ=0.2 (yazarın
"PyTorch >=1.4" satırı: epoch sonunda scheduler.step()), CrossEntropyLoss (ortalama), RandomCrop(32, padding=4; sıfır
dolgu PİKSEL uzayında) + RandomHorizontalFlip(0.5) + ToTensor + Normalize, isteğe bağlı Cutout (normalizasyondan SONRA,
merkez [0,32) düzgün, kutu [c−L//2, c+L//2) kırpılır, değer 0). Değerlendirme: eval modu, TTA yok.

B1'i güçlendiren / hız değişiklikleri (YAMALAR.md B1-1…B1-8): veri GPU'da (uint8, dolgulu) + augmentation GPU'da
(aynı dağılım), AMP fp16 autocast + GradScaler, channels_last, değerlendirme batch'i 500, isteğe bağlı torch.compile.

İki kip:
  uzun  — 200 epoch, epoch-bazlı MultiStep (kaynak). Süre ölçülür ama RAPORLANMAZ (yalnız doğruluk).
  sabit — B1@T: ısınma → kalibrasyon (CUDA event) → N = ⌊(T − t_eval)/t̂⌋ adım → çizelge N'e ölçeklenir
          (birincil: lineer 0.1→0, Li-Yumer-Ramanan 2020; ikincil: MultiStep oranları [0.3,0.6,0.8]·N, γ=0.2);
          her `kontrol_her` adımda CUDA-event birikimi denetlenir, T − t_eval aşılırsa kesilir; final değerlendirme
          zamanlanan bölgede.
"""
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.append(_SCRIPTS)  # sona: mevcut modül çözümlemesini gölgelemez
import butce_doldurucu as _BD  # noqa: E402  (Φ_T ORTAK çekirdek + ortak süre tanımı; torch import etmez)

KAYNAK = {
    "lr": 0.1, "momentum": 0.9, "nesterov": True, "weight_decay": 5e-4, "batch": 128, "epoch": 200,
    "milestones": (60, 120, 160), "gamma": 0.2, "pad": 4, "cutout_cifar100": 8,
}
ORANLAR = tuple(m / KAYNAK["epoch"] for m in KAYNAK["milestones"])  # (0.3, 0.6, 0.8)


# ───────────────────────── LR çizelgeleri ─────────────────────────
def kilometre_taslari(E):
    """Epoch sayısı E için MultiStep kilometre taşları; E=200'de kaynağın (60,120,160)'ı (oran × E, yuvarlanmış)."""
    if E == KAYNAK["epoch"]:
        return KAYNAK["milestones"]
    return tuple(int(round(f * E)) for f in ORANLAR)


def lr_uzun(epoch, E=KAYNAK["epoch"], lr0=KAYNAK["lr"], gamma=KAYNAK["gamma"]):
    """Epoch `epoch` (0-tabanlı) boyunca lr: lr0·γ^#{m ≤ epoch}. = torch MultiStepLR + epoch sonunda scheduler.step()
    (yazarın PyTorch>=1.4 satırı). Yazar dönemi (PyTorch 0.4, step(epoch)) bir epoch geç düşürür (61/121/161) — not."""
    return lr0 * gamma ** sum(1 for m in kilometre_taslari(E) if m <= epoch)


def lr_lineer(s, N, lr0=KAYNAK["lr"]):
    """Bütçe-farkında lineer azalma (Li, Yumer, Ramanan 2020): adım s∈[0,N) → lr0·(1 − s/N)."""
    return lr0 * (1.0 - s / N)


def lr_multistep_adim(s, N, lr0=KAYNAK["lr"], gamma=KAYNAK["gamma"]):
    """İkincil kol: kaynağın MultiStep'i N adıma oranlanmış (taşlar round([0.3,0.6,0.8]·N))."""
    return lr0 * gamma ** sum(1 for f in ORANLAR if int(round(f * N)) <= s)


# ───────────────────────── sabit-saniye planı ─────────────────────────
def planla_adim(T_sn, t_eval_sn, t_adim_sn):
    """N = ⌊(T − t_eval) / t̂⌋ = butce_doldurucu.adim_doldur(T, t_sabit=t_eval, t_adim=t̂) — Φ_T ORTAK çekirdeği (tek
    formül kaynağı; T'nin kapsamı butce_doldurucu.py "ORTAK SÜRE TANIMI"). Geçersiz girdi ya da N<1 → ValueError
    (ButceHatasi ⊂ ValueError; sessiz düzeltme yok)."""
    for ad, v in (("T_sn", T_sn), ("t_eval_sn", t_eval_sn), ("t_adim_sn", t_adim_sn)):
        if not (isinstance(v, (int, float)) and math.isfinite(v)):
            raise ValueError(f"{ad} sonlu sayı olmalı: {v}")
    if t_adim_sn <= 0 or t_eval_sn < 0 or T_sn <= 0:
        raise ValueError(f"T={T_sn}, t_eval={t_eval_sn}, t_adim={t_adim_sn}: pozitif olmalı")
    N = _BD.adim_doldur(T_sn, t_eval_sn, t_adim_sn)
    if N < 1:
        raise ValueError(f"bütçe yetersiz: (T − t_eval)/t̂ = ({T_sn} − {t_eval_sn})/{t_adim_sn} < 1 adım")
    return N


# ───────────────────────── zamanlayıcı ─────────────────────────
class Kronometre:
    """Parçalı süre birikimi. cuda: torch.cuda.Event (rakip_kos/airbench ile aynı tanım); cpu: perf_counter
    (CPU süresi GEÇERSİZ sayılır). anlik_ms(): açık parça dahil birikim (senkronize eder)."""

    def __init__(self, cihaz):
        self.cuda = cihaz == "cuda"
        self.birikmis_ms = 0.0
        self._bas = None

    def _olay(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def _fark_ms(self, a, b):
        if self.cuda:
            b.synchronize()
            return a.elapsed_time(b)
        return (b - a) * 1e3

    def bas(self):
        assert self._bas is None, "kronometre zaten çalışıyor"
        self._bas = self._olay()

    def dur(self):
        assert self._bas is not None, "kronometre çalışmıyor"
        self.birikmis_ms += self._fark_ms(self._bas, self._olay())
        self._bas = None
        return self.birikmis_ms

    def anlik_ms(self):
        if self._bas is None:
            return self.birikmis_ms
        return self.birikmis_ms + self._fark_ms(self._bas, self._olay())


# ───────────────────────── veri (GPU-yerleşik) ─────────────────────────
class GpuVeri:
    """Eğitim görüntüleri uint8 NCHW, 4 piksel SIFIR dolgulu (RandomCrop(padding=4) dolgusu piksel uzayında 0),
    cihazda; değerlendirme görüntüleri uint8 NCHW. Batch başına: kırp → float/255 → Normalize → çevir → Cutout →
    channels_last. Dağılım torchvision dönüşümleriyle aynı (kırpma ofseti {0..8}², çevirme p=0.5, Cutout merkezi
    {0..31}²); RNG = cihazdaki torch.Generator (seed'e bağlı)."""

    def __init__(self, egitim, deger, mean, std, cihaz, cutout=0, pad=KAYNAK["pad"], channels_last=True):
        self.cihaz = torch.device(cihaz)
        self.pad = int(pad)
        self.cutout = int(cutout)
        self.channels_last = channels_last
        tr = egitim["images"].permute(0, 3, 1, 2).contiguous()
        self.x_pad = F.pad(tr, (self.pad,) * 4, value=0).contiguous().to(self.cihaz)
        self.y = egitim["labels"].to(self.cihaz)
        self.dx = deger["images"].permute(0, 3, 1, 2).contiguous().to(self.cihaz)
        self.dy = deger["labels"].to(self.cihaz)
        self.mean = torch.as_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1).to(self.cihaz)
        self.std = torch.as_tensor(std, dtype=torch.float32).view(1, 3, 1, 1).to(self.cihaz)
        self.n = int(self.y.shape[0])
        self.n_deger = int(self.dy.shape[0])
        self._ar = torch.arange(32, device=self.cihaz)

    def _norm(self, x_u8):
        x = (x_u8.float().div_(255.0) - self.mean) / self.std
        return x.contiguous(memory_format=torch.channels_last) if self.channels_last else x

    def kirp(self, idx, oy, ox):
        """Dolgulu görüntülerden B×3×32×32 uint8 pencere (ofset oy, ox ∈ [0, 2·pad])."""
        B = idx.shape[0]
        sat = (oy[:, None] + self._ar)[:, :, None]          # B×32×1
        sut = (ox[:, None] + self._ar)[:, None, :]          # B×1×32
        x = self.x_pad[idx[:, None, None], :, sat, sut]     # B×32×32×3 (gelişmiş indeksleme boyut düzeni)
        return x.permute(0, 3, 1, 2)

    def cutout_maske(self, B, gen):
        """Kaynak util/cutout.py: merkez (y,x) ~ U{0..31}, kutu [c−L//2, c+L//2) ∩ [0,32), değer 0. B×1×32×32 float."""
        L2 = self.cutout // 2
        cy = torch.randint(0, 32, (B,), generator=gen, device=self.cihaz)
        cx = torch.randint(0, 32, (B,), generator=gen, device=self.cihaz)
        iy = (self._ar[None, :] >= (cy - L2).clamp(0, 32)[:, None]) & (self._ar[None, :] < (cy + L2).clamp(0, 32)[:, None])
        ix = (self._ar[None, :] >= (cx - L2).clamp(0, 32)[:, None]) & (self._ar[None, :] < (cx + L2).clamp(0, 32)[:, None])
        return (~(iy[:, :, None] & ix[:, None, :]))[:, None].float()

    def egitim_batch(self, idx, gen, y=None):
        B = idx.shape[0]
        oy = torch.randint(0, 2 * self.pad + 1, (B,), generator=gen, device=self.cihaz)
        ox = torch.randint(0, 2 * self.pad + 1, (B,), generator=gen, device=self.cihaz)
        x = self._norm(self.kirp(idx, oy, ox))
        cev = torch.rand(B, generator=gen, device=self.cihaz) < 0.5
        x = torch.where(cev[:, None, None, None], x.flip(3), x)
        if self.cutout > 0:
            x = x * self.cutout_maske(B, gen)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x, (self.y if y is None else y)[idx]

    def deger_batch(self, a, b):
        return self._norm(self.dx[a:b])


# ───────────────────────── adım / döngü / değerlendirme ─────────────────────────
def optimizator(model):
    k = KAYNAK
    return torch.optim.SGD(model.parameters(), lr=k["lr"], momentum=k["momentum"], nesterov=k["nesterov"],
                           weight_decay=k["weight_decay"])


def adim_fabrikasi(model, opt, scaler, veri, gen, amp, cihaz, y=None):
    """Tek SGD adımı (lr adım başında atanır). Kayıp tensörü döner (.item() YOK → senkronizasyon yok)."""
    dtip = "cuda" if str(cihaz).startswith("cuda") else "cpu"

    def adim(idx, lr):
        for g in opt.param_groups:
            g["lr"] = lr
        x, hedef = veri.egitim_batch(idx, gen, y)
        with torch.autocast(device_type=dtip, dtype=torch.float16, enabled=amp):
            out = model(x)
            kayip = F.cross_entropy(out, hedef)
        opt.zero_grad(set_to_none=True)
        scaler.scale(kayip).backward()
        scaler.step(opt)
        scaler.update()
        return kayip.detach()

    return adim


def dongu(n, batch, N, lr_fn, adim_fn, gen, cihaz, saat=None, limit_ms=None, kontrol_her=10,
          kanca_epoch=None, kanca_kontrol=None):
    """N adım (ya da limit_ms aşılınca) eğitim. Her epoch başında cihazda randperm (shuffle), drop_last YOK.
    lr_fn(s, epoch). limit_ms verilirse her `kontrol_her` adımda saat.anlik_ms() ≥ limit_ms → kes.
    kanca_epoch(epoch, s, son_kayip): tam biten her epoch sonunda. kanca_kontrol(s, ms, son_kayip): her denetimde."""
    s = epoch = ornek = 0
    kesildi = False
    son_kayip = None
    while s < N and not kesildi:
        perm = torch.randperm(n, generator=gen, device=cihaz)
        tam = True
        for i in range(0, n, batch):
            if s >= N:
                tam = False
                break
            idx = perm[i:i + batch]
            son_kayip = adim_fn(idx, lr_fn(s, epoch))
            s += 1
            ornek += int(idx.shape[0])
            if limit_ms is not None and s % kontrol_her == 0 and s < N:
                ms = saat.anlik_ms()
                if kanca_kontrol is not None:
                    kanca_kontrol(s, ms, son_kayip)
                if ms >= limit_ms:
                    kesildi = True
                    tam = i + batch >= n
                    break
        if tam and kanca_epoch is not None:
            kanca_epoch(epoch, s, son_kayip)
        epoch += 1
    return {"adim": s, "ornek_gecis": ornek, "kesildi": kesildi, "son_kayip": son_kayip}


@torch.no_grad()
def degerlendir(model, veri, amp, batch=500):
    """eval modu, TTA yok (kaynak test()); logit (float32, cihazda) döner, model train moduna geri alınır."""
    dtip = "cuda" if veri.cihaz.type == "cuda" else "cpu"
    model.eval()
    parca = []
    for a in range(0, veri.n_deger, batch):
        with torch.autocast(device_type=dtip, dtype=torch.float16, enabled=amp):
            parca.append(model(veri.deger_batch(a, a + batch)).float())
    model.train()
    return torch.cat(parca)

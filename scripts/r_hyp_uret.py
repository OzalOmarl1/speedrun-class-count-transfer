# -*- coding: utf-8 -*-
"""
r_hyp_uret.py — uyarlama kuralı R = Ψ_K ∘ Φ_T'nin hyp JSON ÜRETİCİSİ (H11 §1/§1a/§1b; TUR4-PLAN §3 mühür adımı 2; ON-KAYIT §3).
HİÇBİR ŞEY KOŞMAZ (torch import edilmez, GPU'ya dokunulmaz). R'yi kuran parametre mantığının TEK yeri burasıdır: kuyruk üreticileri
(k4_kuyruk_uret tur 4, K5 final, B2-hedef kapsama) `r_hyp(...)`'i içe aktarıp kullanmalıdır (elle hyp yazmak yerine).

Girdi: veri, K (sınıf), n_c (sınıf başına eğitim örneği; R'de TERİM YOK — yalnız kayıt + atama-değiştirme kontrolü), N (eğitim),
n_deger (val; TTA t_sabit'i bunla ölçeklenir), T (s; verilmezse yalnız Ψ + Φ_T formülü — "T'ye bağlı fonksiyon" biçimi), aday ∈ {C,B,A}.

Kural (H11 §1, ŞEF Ş1–Ş6, KULLANICI ÖN-ONAYI 2026-10-19 — TUR4-PLAN §6):
  Kaynak çıpası (K=10) airbench94: lr 11.5, B 1024, m 1, w 1 (64/256/256), ε 0.2, TTA 2, cutout 0, translate 2, wd 0.0153, norm kaynak.
  m  (head lr çarpanı; A,B,C) = (K/10)^1  (H05 TUT + H05b ÖLDÜR → a=1)
       Ş1 ekstrapolasyon koruması ETKİN çarpan üzerinde: m·lr/11.5 ≤ m_kararlı = 40 (= m_max_test, H05b) → aşılırsa m = 40·11.5/lr.
  lr (A,B)  = 11.5·(K/10)^a_lr,  a_lr = log10(23/11.5) = 0.30103 (H08 TUT, lr×2);  C: 11.5.
  B  (A,B)  = 512 ⇔ K ≥ K_b = √(10·100) = 31.62 (Ş3), aksi 1024;  C: 1024.
  w  (yalnız A) = clip_ızgara((K/10)^a_w), a_w = log10 2 (H04 TUT, w*=2); ızgara {0.75, 1, 1.5, 2}; üstü → 2 (Ş4), altı → 0.75;
       ara değerler LOG-EN-YAKIN ızgara noktasına (ön-kayıtlı üç veride (K=10/100/200) ara değer oluşmaz → sonucu etkilemez; bu
       yuvarlama tanımı r_hyp_uret'te sabitlendi, mühürde yazılır).  C, B: 1.
  bellek-uygunluk: (w, B) → KalibrasyonTablosu.geri_cekil(veri, w, B) (ön-kayıtlı: aynı B'de alt genişlik, yoksa B=1024) — IN32 B/A → 0.75×512.
  epoch Φ_T: butce_doldurucu.epoch_doldur(T, tablo, w', B', tta 2, N, n_deger, veri=...) — B0/B2/kartlar ile AYNI fonksiyon.
  Ş6: adım < min_adim kuralı (3·⌊N/B⌋, k4_kuyruk_uret B0 satırıyla aynı) → satır için min_adim MUAF (`min_adim.kural` = None);
       doldurucu reddederse (T ≤ t_sabit ya da uygun hücre yok) → RHataHatası, CLI rc=2 = DUR + şef.
  ε 0.2, TTA 2, cutout 0 (H05 varyantında cutout anahtarı yok = 0), translate/wd/momentum/bias_scaler/whitening/BN = reçete.
  Varyant: varyantlar/H05_headlr/airbench94_headlr.py (sha ceb3ce53…), `--norm kaynak`.

Çıktı JSON (`uret`): girdi, kural sabitleri, psi (m_literal, m, koruma_bagladi, m_etkin, lr, B, w), uygunluk (istenen/etkin/geri çekilme),
  phi (E(T) = (T − t_sabit)/t_epoch formülü + T verilmişse epoch, adım, beklenen süre), min_adim, hyp (rakip_kos --hyp-json; H11 §1a
  biçimi), hyp_etkin (varyant tabanıyla birleşik; port_ortak.hyp_birlestir semantiği), params (b2_tpe UZAY'ının 15 anahtarı →
  `b2_tpe.py uzay --kapsama/--hedef-genislet`), atama_degistirme (n_c ataması öngörüleri; koşulmaz), sha256'lar.

Komutlar (GPU'suz, saniyeler):
  "$PY" scripts/r_hyp_uret.py uret --veri tinyimagenet32 --aday B [--T 106.78] [--K 200 --n-c 450 --N 90000 --n-deger 10000] [--cikti x.json]
  "$PY" scripts/r_hyp_uret.py hepsi --aday B --cikti-dir <dizin>     # R_cifar100/R_tiny/R_in32_params.json (T-parametrik; mühür adımı 3)
  "$PY" scripts/r_hyp_uret.py tablo [--T-cifar100 52.42 --T-tiny 106.78 --T-in32 143.23]   # C/B/A × veri özet tablosu (markdown)
Çıkış kodları: 0 · 2 ayar hatası / doldurucu reddi (DUR + şef).
"""
import argparse
import ast
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
sys.path.insert(0, str(HERE))
import butce_doldurucu as BD  # noqa: E402

KALIBRASYON = WS / "sonuclar" / "kalibrasyon" / "butce_kalibrasyon.json"
UYGUNLUK_DOSYA = WS / "sonuclar" / "kalibrasyon" / "hucre_uygunluk.json"
VARYANT = "varyantlar/H05_headlr/airbench94_headlr.py"
NORM = "kaynak"

# ── ön-kayıtlı sabitler (H11 §1; ŞEF Ş1–Ş6) ──
K_SRC, NC_SRC = 10, 5000.0
LR_SRC, B_SRC, W_SRC, M_SRC = 11.5, 1024, 1.0, 1.0
A_M = 1.0                                     # H05 TUT (m*=10) + H05b ÖLDÜR → a = log10(10) = 1
M_KARARLI = 40.0                              # m_max_test (H05b: m40 kararlı, m80 çöktü) — Ş1 etkin çarpana uygulanır
A_LR = math.log10(23.0 / 11.5)                # H08 TUT lr×2 → 0.30103
A_W = math.log10(2.0)                         # H04 TUT w*=2 → 0.30103
K_B = math.sqrt(10.0 * 100.0)                 # Ş3: 31.62
B_KUCUK = 512
IZGARA_W = tuple(BD.GENISLIK_SIRASI)          # (0.75, 1.0, 1.5, 2.0) — kalibre ızgara (Ş4: üstü → 2)
LS, TTA, CUTOUT = 0.2, 2, 0
WHITEN_BIAS_EPOCHS = 3
MIN_ADIM_EPOCH = 3                            # k4_kuyruk_uret: min_adim = 3·⌊N/B⌋ (B0 satırı; b512 → 261)
ADAYLAR = ("C", "B", "A")
ADAY_BILESEN = {"C": ("H05",), "B": ("H05", "H09", "H08"), "A": ("H05", "H09", "H08", "H04")}

# veri → (K, n_c, N, n_deger, uygunluk tablosundaki veri adı) — ON-KAYIT §1, data_manifest; VERI_BOYUT ile tutarlı
VERI_TANIM = {
    "cifar10": (10, 4500.0, 45000, 5000, "cifar100"),   # yalnız sınır koşulu (K5'te R hedefi değil); uygunluk VEKİLİ cifar100:
                                                      # aynı tensör şekli ve N (45k×32×32×3) → aynı bellek; CIFAR-10 hücresi ölçülmedi
    "cifar100": (100, 450.0, 45000, 5000, "cifar100"),
    "tinyimagenet32": (200, 450.0, 90000, 10000, "tinyimagenet32"),
    "imagenet32_100": (100, 121689 / 100, 121689, 5000, "imagenet32_100"),
}
KISA = {"cifar100": "cifar100", "tiny": "tinyimagenet32", "in32": "imagenet32_100"}


class RHatasi(ValueError):
    """Kural uygulanamadı (doldurucu reddi / uygun hücre yok / geçersiz girdi) → DUR + şef."""


def _sha(yol):
    try:
        return hashlib.sha256(Path(yol).read_bytes()).hexdigest()
    except OSError:
        return None


def varyant_hyp(yol=None):
    """Varyant dosyasındaki modül düzeyi `hyp = {...}` sözlüğü (torch import edilmeden; ast ile; yalnız sabit + aritmetik)."""
    yol = Path(yol) if yol else WS / VARYANT
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    for n in agac.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "hyp" for t in n.targets):
            for alt in ast.walk(n.value):
                if not isinstance(alt, (ast.Dict, ast.Constant, ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop,
                                        ast.expr_context)):
                    raise RHatasi(f"varyant hyp'i sabit olmayan ifade içeriyor: {ast.dump(alt)[:80]}")
            return eval(compile(ast.Expression(n.value), str(yol), "eval"), {"__builtins__": {}}, {})
    raise RHatasi(f"varyant dosyasında hyp sözlüğü yok: {yol}")


def hyp_birlestir(taban, override, _yol="hyp"):
    """port_ortak.hyp_birlestir ile AYNI semantik (bilinmeyen anahtar → KeyError) — torch'suz kopya (test eşdeğerliği sınar)."""
    sonuc = copy.deepcopy(taban)
    for k, v in (override or {}).items():
        if k not in sonuc:
            raise KeyError(f"bilinmeyen hyp anahtarı: {_yol}.{k} (mevcut: {sorted(sonuc)})")
        if isinstance(sonuc[k], dict):
            if not isinstance(v, dict):
                raise TypeError(f"{_yol}.{k} sözlük olmalı")
            sonuc[k] = hyp_birlestir(sonuc[k], v, f"{_yol}.{k}")
        else:
            sonuc[k] = copy.deepcopy(v)
    return sonuc


def izgara_kirp(w):
    """Ş4: ızgara üstü → 2, altı → 0.75; ara değer → log-en-yakın ızgara noktası (eşitlikte küçük olan)."""
    w = float(w)
    if not (math.isfinite(w) and w > 0):
        raise RHatasi(f"geçersiz genişlik {w}")
    if w >= IZGARA_W[-1]:
        return IZGARA_W[-1]
    if w <= IZGARA_W[0]:
        return IZGARA_W[0]
    return min(IZGARA_W, key=lambda g: (abs(math.log(w / g)), g))


def psi(K, aday):
    """Ψ_K (veri katmanı): ham (bellek-uygunluk öncesi) değerler + koruma kaydı."""
    if aday not in ADAYLAR:
        raise RHatasi(f"aday {aday!r} ∉ {ADAYLAR}")
    K = float(K)
    if not (math.isfinite(K) and K >= 2):
        raise RHatasi(f"geçersiz K {K}")
    oran = K / K_SRC
    lr = LR_SRC * oran ** A_LR if aday in ("B", "A") else LR_SRC
    B = (B_KUCUK if K >= K_B else B_SRC) if aday in ("B", "A") else B_SRC
    w_ham = oran ** A_W if aday == "A" else W_SRC
    w = izgara_kirp(w_ham) if aday == "A" else W_SRC
    m_lit = oran ** A_M
    m_tavan = M_KARARLI * LR_SRC / lr                  # Ş1: m·lr/11.5 ≤ 40
    m = min(m_lit, m_tavan)
    return {"m_literal": m_lit, "m": m, "koruma_bagladi": m_lit > m_tavan + 1e-12, "m_tavan": m_tavan,
            "m_etkin_carpan": m * lr / LR_SRC, "m_etkin_literal": m_lit * lr / LR_SRC,
            "head_lr_mutlak": m * lr, "lr": lr, "batch_size": B, "genislik_ham": w_ham, "genislik_izgara": w,
            "genislik_kirpildi": aday == "A" and abs(w - w_ham) > 1e-9,
            "label_smoothing": LS, "tta_level": TTA, "cutout": CUTOUT, "norm": NORM}


def atama_degistirme(n_c, aday):
    """ON-KAYIT §3.2 atama-değiştirme kontrolü (KOŞULMAZ; mühürde yazılır): bileşenler n_c'ye atansaydı
    a' = log(θ̂/θ_src)/log(n_c^{C100}/n_c^{src}) = log(θ̂/θ_src)/log(0.09)."""
    l09 = math.log(450.0 / NC_SRC)
    r = float(n_c) / NC_SRC
    m_lit = r ** (math.log(10.0) / l09)
    lr = LR_SRC * r ** (math.log(2.0) / l09) if aday in ("B", "A") else LR_SRC
    m = min(m_lit, M_KARARLI * LR_SRC / lr)
    out = {"m": m, "m_literal": m_lit, "lr": lr,
           "batch_size": (B_KUCUK if float(n_c) < math.sqrt(450.0 * NC_SRC) else B_SRC) if aday in ("B", "A") else B_SRC}
    if aday == "A":
        out["genislik_ham"] = r ** (math.log(2.0) / l09)
        out["genislik_izgara"] = izgara_kirp(out["genislik_ham"])
    return out


def tablo_yukle(yol=None):
    tb = BD.KalibrasyonTablosu.yukle(yol or KALIBRASYON)
    if tb.sahte:
        raise RHatasi("SAHTE kalibrasyon tablosu R üretiminde kullanılamaz")
    if not tb.uygunluk_var:
        raise RHatasi("kalibrasyon tablosunda bellek-uygunluk yok (ON-KAYIT §3.1-Φ zorunlu)")
    return tb


def r_hyp(veri, aday, T=None, K=None, n_c=None, N=None, n_deger=None, tablo=None, varyant_taban=None):
    """R(K, n_c, N, T) hyp JSON'u + ayrıntı. T None → Φ_T yalnız formül (E(T) = (T − t_sabit)/t_epoch)."""
    if veri not in VERI_TANIM:
        raise RHatasi(f"bilinmeyen veri {veri!r} (yalnız {sorted(VERI_TANIM)})")
    K0, nc0, N0, nd0, uyg_veri = VERI_TANIM[veri]
    K = K0 if K is None else K
    n_c = nc0 if n_c is None else n_c
    N = N0 if N is None else int(N)
    n_deger = nd0 if n_deger is None else int(n_deger)
    uyari = []
    for ad, v, v0 in (("K", K, K0), ("N", N, N0), ("n_deger", n_deger, nd0)):
        if float(v) != float(v0):
            uyari.append(f"{ad}={v} ≠ ön-kayıt tanımı {v0} ({veri})")
    if abs(float(n_c) - float(nc0)) > 1e-6:
        uyari.append(f"n_c={n_c} ≠ ön-kayıt tanımı {nc0:g} ({veri}) — R'de n_c terimi yok, yalnız kayıt")
    tb = tablo or tablo_yukle()
    ps = psi(K, aday)
    try:
        w_e, B_e, gc = tb.geri_cekil(uyg_veri, ps["genislik_izgara"], ps["batch_size"])
    except BD.UygunlukHatasi as e:
        raise RHatasi(f"DUR + şef: {e}")
    try:
        ts = tb.t_sabit(w_e, TTA, n_deger)
        ta = tb.t_adim(w_e, B_e, CUTOUT)
    except BD.KalibrasyonHatasi as e:
        raise RHatasi(f"DUR + şef: {e}")
    ape = BD.adim_per_epoch(N, B_e)
    phi = {"formul": "E(T) = (T − t_sabit_sn) / t_epoch_sn; adim = ceil(adim_per_epoch · E)", "t_sabit_sn": ts, "t_adim_sn": ta,
           "adim_per_epoch": ape, "t_epoch_sn": ta * ape, "tta_level": TTA, "n_egitim": N, "n_deger": n_deger,
           "T": None, "epoch": None, "adim_toplam": None, "beklenen_sure_sn": None}
    min_adim_kural = MIN_ADIM_EPOCH * ape
    ma = {"kural_tanimi": f"{MIN_ADIM_EPOCH}·⌊N/B⌋ = {min_adim_kural}", "kural": min_adim_kural, "muaf": False, "neden": None,
          "whiten_bias_tamam": None}
    if T is not None:
        try:
            d = BD.epoch_doldur(float(T), tb, w_e, B_e, TTA, N, n_deger, CUTOUT, veri=uyg_veri)
        except (BD.ButceHatasi, BD.KalibrasyonHatasi) as e:
            raise RHatasi(f"DUR + şef (Φ_T doldurucu reddetti): {e}")
        phi.update(T=float(T), epoch=d["epoch"], adim_toplam=d["adim_toplam"], beklenen_sure_sn=d["beklenen_sure_sn"])
        ma["whiten_bias_tamam"] = d["epoch"] >= WHITEN_BIAS_EPOCHS
        if d["adim_toplam"] < min_adim_kural:   # Ş6
            ma.update(kural=None, muaf=True,
                      neden=f"Ş6: adım {d['adim_toplam']} < min_adim {min_adim_kural} (E={d['epoch']:.4f} < whiten_bias_epochs "
                            f"{WHITEN_BIAS_EPOCHS}: {not ma['whiten_bias_tamam']}) → satırın --kural'ına min_adim YAZILMAZ")
    # hyp (rakip_kos --hyp-json; H11 §1a biçimi: C {opt: m, E}; B + {lr, batch}; A + net.widths)
    opt = {"head_lr_mult": ps["m"]}
    if aday in ("B", "A"):
        opt.update(lr=ps["lr"], batch_size=B_e)
    elif B_e != B_SRC:
        opt["batch_size"] = B_e                       # C'de yalnız geri çekilme batch'i değiştirirse (ön-kayıtlı üç veride olmaz)
    if phi["epoch"] is not None:
        opt["train_epochs"] = phi["epoch"]
    hyp = {"opt": opt}
    if aday == "A" or abs(w_e - W_SRC) > 1e-9:
        hyp["net"] = {"widths": BD.genislikler(w_e)}
    taban = varyant_taban if varyant_taban is not None else varyant_hyp()
    hyp_etkin = hyp_birlestir(taban, hyp)
    o, n = hyp_etkin["opt"], hyp_etkin["net"]
    params = {"lr": float(o["lr"]), "momentum": float(o["momentum"]), "weight_decay": float(o["weight_decay"]),
              "bias_scaler": float(o["bias_scaler"]), "label_smoothing": float(o["label_smoothing"]),
              "whiten_bias_epochs": int(o["whiten_bias_epochs"]), "batch_size": int(o["batch_size"]),
              "translate": int(hyp_etkin["aug"]["translate"]), "cutout": int(hyp_etkin["aug"].get("cutout", CUTOUT)),
              "genislik_carpani": float(w_e), "scaling_factor": float(n["scaling_factor"]),
              "batchnorm_momentum": float(n["batchnorm_momentum"]), "tta_level": int(n["tta_level"]),
              "head_lr_mult": float(o["head_lr_mult"]), "norm": NORM}
    if params["label_smoothing"] != LS or params["tta_level"] != TTA or params["cutout"] != CUTOUT:
        raise RHatasi(f"varyant tabanı reçeteden sapıyor: ε {params['label_smoothing']}, TTA {params['tta_level']}, "
                      f"cutout {params['cutout']}")
    return {"sema": "r_hyp/1", "kural": "R = Ψ_K ∘ Φ_T (H11 §1; Ş1–Ş6)", "aday": aday, "bilesenler": list(ADAY_BILESEN[aday]),
            "girdi": {"veri": veri, "K": K, "n_c": n_c, "N": N, "n_deger": n_deger, "T": None if T is None else float(T),
                      "uygunluk_veri": uyg_veri},
            "sabitler": {"a_m": A_M, "m_kararli": M_KARARLI, "koruma": "Ş1 etkin: m·lr/11.5 ≤ m_kararli", "a_lr": A_LR,
                         "a_w": A_W, "K_b": K_B, "izgara_w": list(IZGARA_W), "lr_src": LR_SRC, "B_src": B_SRC},
            "psi": ps,
            "uygunluk": {"istenen": {"genislik_carpani": ps["genislik_izgara"], "batch_size": ps["batch_size"]},
                         "etkin": {"genislik_carpani": w_e, "batch_size": B_e}, "geri_cekilme": gc},
            "phi": phi, "min_adim": ma, "hyp": hyp, "hyp_etkin": hyp_etkin, "params": params,
            "varyant": VARYANT, "norm": NORM,
            "atama_degistirme": {"not": "n_c ataması öngörüsü (ON-KAYIT §3.2; KOŞULMAZ)", **atama_degistirme(n_c, aday)},
            "kaynak_sha256": {"kalibrasyon": _sha(tb.yol) if tb.yol else None, "hucre_uygunluk": _sha(UYGUNLUK_DOSYA),
                              "varyant": _sha(WS / VARYANT)},
            "uyarilar": uyari}


def tablo_md(T_map, tablo=None):
    tb = tablo or tablo_yukle()
    L = ["| Veri @T | Aday | m (literal → Ş1) | m·lr/11.5 | lr | w×B istenen → etkin | E | adım | min_adim |",
         "|---|---|---|---|---|---|---|---|---|"]
    for veri, T in T_map:
        for a in ADAYLAR:
            r = r_hyp(veri, a, T=T, tablo=tb)
            p, u, f = r["psi"], r["uygunluk"], r["phi"]
            L.append(f"| {veri} @{T:g} | {a} | {p['m_literal']:.4g} → {p['m']:.4g} | {p['m_etkin_carpan']:.4g} | {p['lr']:.4g} | "
                     f"{u['istenen']['genislik_carpani']:g}×{u['istenen']['batch_size']} → {u['etkin']['genislik_carpani']:g}×"
                     f"{u['etkin']['batch_size']} | {f['epoch']:.4f} | {f['adim_toplam']} | "
                     f"{'MUAF' if r['min_adim']['muaf'] else r['min_adim']['kural']} |")
    return "\n".join(L)


def _yaz(yol, veri):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    u = sp.add_parser("uret")
    u.add_argument("--veri", required=True, choices=sorted(VERI_TANIM) + sorted(KISA))
    u.add_argument("--aday", required=True, choices=ADAYLAR)
    u.add_argument("--T", type=float, default=None)
    u.add_argument("--K", type=float, default=None)
    u.add_argument("--n-c", type=float, default=None)
    u.add_argument("--N", type=int, default=None)
    u.add_argument("--n-deger", type=int, default=None)
    u.add_argument("--kalibrasyon", default=str(KALIBRASYON))
    u.add_argument("--cikti", default=None)
    u.add_argument("--yalniz-hyp", action="store_true", help="stdout'a yalnız --hyp-json metni (tek satır)")
    h = sp.add_parser("hepsi", help="R_cifar100/R_tiny/R_in32_params.json (T-parametrik) — mühür adımı 3")
    h.add_argument("--aday", required=True, choices=ADAYLAR)
    h.add_argument("--cikti-dir", required=True)
    h.add_argument("--kalibrasyon", default=str(KALIBRASYON))
    t = sp.add_parser("tablo")
    t.add_argument("--T-cifar100", type=float, default=52.42)
    t.add_argument("--T-tiny", type=float, default=106.78)
    t.add_argument("--T-in32", type=float, default=143.23)
    t.add_argument("--kalibrasyon", default=str(KALIBRASYON))
    a = p.parse_args(argv)
    try:
        tb = tablo_yukle(a.kalibrasyon)
        if a.komut == "uret":
            r = r_hyp(KISA.get(a.veri, a.veri), a.aday, a.T, a.K, a.n_c, a.N, a.n_deger, tablo=tb)
            for x in r["uyarilar"]:
                print(f"UYARI: {x}", file=sys.stderr)
            if a.cikti:
                _yaz(a.cikti, r)
            print(json.dumps(r["hyp"], ensure_ascii=False, separators=(",", ":")) if a.yalniz_hyp
                  else json.dumps(r, ensure_ascii=False, indent=2))
            return 0
        if a.komut == "hepsi":
            for kisa, veri in (("cifar100", "cifar100"), ("tiny", "tinyimagenet32"), ("in32", "imagenet32_100")):
                yol = Path(a.cikti_dir) / f"R_{kisa}_params.json"
                _yaz(yol, r_hyp(veri, a.aday, None, tablo=tb))
                print(f"{yol}  sha256 {_sha(yol)}")
            return 0
        print(tablo_md([("cifar100", a.T_cifar100 / 2), ("cifar100", a.T_cifar100), ("cifar100", 2 * a.T_cifar100),
                        ("tinyimagenet32", a.T_tiny), ("imagenet32_100", a.T_in32)], tablo=tb))
        return 0
    except (RHatasi, BD.KalibrasyonHatasi, KeyError, TypeError) as e:
        print(f"[r_hyp_uret] DUR rc=2: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

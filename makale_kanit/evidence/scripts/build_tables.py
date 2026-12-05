# -*- coding: utf-8 -*-
r"""
build_tables.py — evidence/tables/*.tex üreticisi (YALNIZ evidence/evidence.json okur; elle hücre girilmez).

figure-style.md §A4 iskeleti: sn-jnl tek sütun → `table` + `tabular*{\textwidth}{@{\extracolsep{\fill}}…}` (dar) ya da
`tabularx{\textwidth}` (metin sütunlu); `\small`; caption üstte; booktabs (\toprule/\midrule/\botrule). kalite-kurallari S8: her
sütun tanımı metrik yönünü taşır (yon: "yuksek"|"dusuk"); \iyi{}/\kotu{} yalnız kanıt defterindeki eşli testin GA'sı 0'ı dışlıyorsa,
yöne göre KODLA atanır; referans (B0) satırı nötr. Başlık ≤ 25 kelime (assert).

Preamble gereksinimi (bas-editor): xcolor + \iyi/\kotu makroları, booktabs, tabularx + \newcolumntype{Y}{>{\centering\arraybackslash}X}.
Kullanım: python evidence/scripts/build_tables.py
"""
import json
import re
from pathlib import Path

MWS = Path(__file__).resolve().parents[2]
E = json.loads((MWS / "evidence" / "evidence.json").read_text(encoding="utf-8"))
K = {k["id"]: k for k in E["kayitlar"]}
OUT = MWS / "evidence" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
KULLANILAN = {}   # tablo → kullanılan kanıt id'leri (izlenebilirlik)
DELTA = K["PROT-delta"]["deger"]   # 0.3 pp


def k(id_, tablo):
    KULLANILAN.setdefault(tablo, []).append(id_)
    return K[id_]


def sayi(x, nd=2, isaret=False):
    s = f"{abs(x):.{nd}f}"
    if x < 0 and float(s) != 0:
        return "\\textminus" + s
    return ("+" if isaret and x > 0 else "") + s


def pfmt(p):
    if p is None:
        return "--"
    if p == 0:
        return "$<10^{-6}$"   # kaynak CSV p'yi 6 ondalığa yuvarlar (0 = < 5e-7)
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def renk(metin, ga_alt, ga_ust, yon="yuksek"):
    """GA sıfırı dışlıyorsa yöne göre renk; aksi nötr. Fark = (satır − referans)."""
    if ga_alt is None or ga_ust is None:
        return metin
    iyi_yon = ga_alt > 0 if yon == "yuksek" else ga_ust < 0
    kotu_yon = ga_ust < 0 if yon == "yuksek" else ga_alt > 0
    if iyi_yon:
        return f"\\iyi{{{metin}}}"
    if kotu_yon:
        return f"\\kotu{{{metin}}}"
    return metin


def kelime_say(cap):
    s = re.sub(r"\\(iyi|kotu)\{([^}]*)\}", r"\2", cap)
    s = re.sub(r"\$[^$]*\$", "X", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = re.sub(r"[{}~]", " ", s)
    return len([w for w in s.split() if re.search(r"\w", w)])


def tablo_yaz(ad, cap, label, govde, notlar=None, tabularx=False, kolon=""):
    assert kelime_say(cap) <= 25, f"{ad}: başlık {kelime_say(cap)} kelime > 25"
    L = ["% OTOMATİK ÜRETİLDİ — evidence/scripts/build_tables.py (elle düzenleme; veri evidence/evidence.json)",
         f"% kanıt id'leri: {', '.join(dict.fromkeys(KULLANILAN.get(ad, [])))}",
         "\\begin{table}[!htbp]", "\\centering\\small\\setlength{\\tabcolsep}{4pt}", f"\\caption{{{cap}}}\\label{{{label}}}%"]
    if tabularx:
        L.append(f"\\begin{{tabularx}}{{\\textwidth}}{{@{{}}{kolon}@{{}}}}")
    else:
        L.append(f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{kolon}@{{}}}}")
    L += govde
    L.append("\\end{tabularx}" if tabularx else "\\end{tabular*}")
    for n in notlar or []:
        L.append(f"\\footnotetext{{{n}}}")
    L.append("\\end{table}")
    (OUT / f"{ad}.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


G3 = [("G05", "$\\tfrac12T_{94}$"), ("G1", "$T_{94}$"), ("G2", "$2T_{94}$")]

# ───────────── Tablo 1: kol × bütçe test doğrulukları ─────────────
ad = "tablo1_kol_dogruluk"
SUT = [("CIFAR-100", "G05"), ("CIFAR-100", "G1"), ("CIFAR-100", "G2"), ("Tiny-ImageNet32", "Th"), ("ImageNet32-100", "Th")]
# (satır adı, {sütun: (ACC id, B0'a göre eşli karşılaştırma id, işaret)}) ; yön: doğruluk yüksek = iyi
SATIR = [
    ("B0", {(v, g): (f"ACC-B0-{v}-{g}", None, 1) for v, g in SUT}),
    ("B1", {("CIFAR-100", "G1"): ("ACC-B1-CIFAR-100-G1", "PH-B1-B0-G1", 1)}),
    ("B2 / B2-akt.", {("CIFAR-100", "G05"): ("ACC-B2-CIFAR-100-G05", "PH-B2-B0-G05", 1),
                        ("CIFAR-100", "G1"): ("ACC-B2-CIFAR-100-G1", "PH-B2-B0-G1", 1),
                        ("CIFAR-100", "G2"): ("ACC-B2-CIFAR-100-G2", "PH-B2-B0-G2", 1),
                        ("Tiny-ImageNet32", "Th"): ("ACC-B2_aktarim-Tiny-ImageNet32-Th", "PH-B2akt-B0-Tiny", 1),
                        ("ImageNet32-100", "Th"): ("ACC-B2_aktarim-ImageNet32-100-Th", "PH-B2akt-B0-IN32", 1)}),
    ("B2-hedef", {("Tiny-ImageNet32", "Th"): ("ACC-B2_hedef-Tiny-ImageNet32-Th", "PH-B2hedef-B0-Tiny", 1)}),
    ("R", {("CIFAR-100", "G05"): ("ACC-R-CIFAR-100-G05", "KESIF-R-B0-G05", 1),
                   ("CIFAR-100", "G1"): ("ACC-R-CIFAR-100-G1", "AILE-H_P2", 1),
                   ("CIFAR-100", "G2"): ("ACC-R-CIFAR-100-G2", "KESIF-R-B0-G2", 1),
                   ("Tiny-ImageNet32", "Th"): ("ACC-R-Tiny-ImageNet32-Th", "AILE-H_P6", 1),
                   ("ImageNet32-100", "Th"): ("ACC-R-ImageNet32-100-Th", "AILE-H_P7", 1)}),
]
g = ["\\toprule",
     " & \\multicolumn{3}{c}{CIFAR-100} & Tiny & IN32 \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-6}",
     "Kol & " + " & ".join(x[1] for x in G3) + " & $T_{94}^{\\mathrm{hedef}}$ & $T_{94}^{\\mathrm{hedef}}$ \\\\",
     "\\midrule"]
nler = set()
for adi, hucre in SATIR:
    h = []
    for s in SUT:
        if s not in hucre:
            h.append("--")
            continue
        aid, kid, _ = hucre[s]
        a = k(aid, ad)
        nler.add((a["yontem"], a["butce"], a["n"]))
        metin = f"{a['deger']:.2f}\\,$\\pm$\\,{a['std']:.2f}"
        if kid:
            c = k(kid, ad)
            metin = renk(metin, c["ga_alt"], c["ga_ust"], "yuksek")
        h.append(metin)
    g.append(f"{adi} & " + " & ".join(h) + " \\\\")
g.append("\\botrule")
n69 = sorted({f"{y}" for y, b, n in nler if n == 69})
for x in ["PROT-G0", "PROT-G1", "PROT-G2", "PROT-T94-Tiny-ImageNet32", "PROT-T94-ImageNet32-100", "PROT-n"]:
    k(x, ad)
tablo_yaz(ad, "Kol ve bütçe başına test doğruluğu [\\%] (ortalama $\\pm$ std). Renk: B0'a göre anlamlı daha iyi \\iyi{mavi kalın}, "
              "daha kötü \\kotu{kırmızı eğik}; B0 referans.",
          "tab:kol-dogruluk", g,
          notlar=[f"Bütçeler: $\\tfrac12T_{{94}}$ = {K['PROT-G0']['deger']:.2f}~s, $T_{{94}}$ = {K['PROT-G1']['deger']:.2f}~s, "
                  f"$2T_{{94}}$ = {K['PROT-G2']['deger']:.2f}~s; $T_{{94}}^{{\\mathrm{{hedef}}}}$ = {K['PROT-T94-Tiny-ImageNet32']['deger']:.2f}~s (Tiny), "
                  f"{K['PROT-T94-ImageNet32-100']['deger']:.2f}~s (IN32). Seed sayısı $n = 40$; B0 ve B2 için "
                  f"$\\tfrac12T_{{94}}$ ve $2T_{{94}}$'te $n = 69$, bu iki bütçede R $-$ B2 karşılaştırması ilk {K['PROT-n']['deger']} seed'le (1000--1039) yapılır. "
                  "Hedeflerde B2 satırı CIFAR-100'de donmuş B2'nin aktarımıdır; "
                  "B0 naif port, B1 ResNet-18, R kural; Tiny = Tiny-ImageNet32, IN32 = ImageNet32-100; "
                  "B2-hedef azaltılmış bütçeli hedef aramasıdır (ikincil). Renk dayanağı: B0'a karşı eşli bootstrap \\%95 GA sıfırı dışlıyor."],
          kolon="lccccc")

# ───────────── Tablo 2: birincil aile ─────────────
ad = "tablo2_birincil_aile"
KARS = {"H_P1": "R $-$ B2, C100, $T_{94}$", "H_P2": "R $-$ B0, C100, $T_{94}$", "H_P3": "R $-$ B1, C100, $T_{94}$",
        "H_P4": "$A(\\mathrm{R},\\mathrm{B2})$, C100, $G$", "H_P5": "$\\Lambda_{\\mathrm{rel}}(\\tfrac12T_{94}) - \\Lambda_{\\mathrm{rel}}(2T_{94})$",
        "H_P6": "R $-$ B0, Tiny", "H_P7": "R $-$ B0, IN32", "H_P8": "R $-$ B2-akt., Tiny", "H_P9": "R $-$ B2-akt., IN32"}
KARAR = {"DOGRULANDI": "Doğrulandı", "ANLAMLI_MARJ_ALTI": "Marj altı", "DESTEKLENMEDI": "Desteklenmedi"}
g = ["\\toprule", "Id & Karşılaştırma & Fark [pp] & \\%95 GA [pp] & $p_{\\mathrm{Holm}}$ & $d_z$ & Karar \\\\", "\\midrule"]
for i in range(1, 10):
    a = k(f"AILE-H_P{i}", ad)
    fark = sayi(a["deger"], 2, True) + ("$^{\\dagger}$" if a["olcek"] == "goreli" else "")
    if a["karar"] == "DOGRULANDI":
        fark = f"\\iyi{{{fark}}}"
    g.append(f"H\\textsubscript{{P{i}}} & {KARS[a['id'][5:]]} & {fark} & "
             f"[{sayi(a['ga_alt'], 2)}, {sayi(a['ga_ust'], 2)}] & {pfmt(a['p_holm'])} & {sayi(a['d_z'], 2)} & {KARAR[a['karar']]} \\\\")
g.append("\\botrule")
for x in ["PROT-delta", "PROT-delta_rel", "PROT-n", "PROT-n_uc"]:
    k(x, ad)
tablo_yaz(ad, "Ön-kayıtlı birincil aile (CIFAR-100, Tiny-ImageNet32, ImageNet32-100 test; tek Holm ailesi). "
              "Renk: \\iyi{mavi kalın} = karar kuralı sağlandı; düz = sağlanmadı.",
          "tab:birincil", g,
          notlar=[f"Karar kuralı: $p_{{\\mathrm{{Holm}}}} < 0.05$ $\\wedge$ fark $\\geq \\delta = {DELTA:.1f}$~pp $\\wedge$ GA alt $> 0$. "
                  f"GA: yüzdelik bootstrap ($N_{{\\mathrm{{boot}}}} = 10\\,000$); $p_{{\\mathrm{{Holm}}}}$: iki yönlü eşli $t$, Holm (9 test). "
                  f"$n = {K['PROT-n']['deger']}$ seed (H\\textsubscript{{P5}}: $n = {K['PROT-n_uc']['deger']}$). "
                  f"C100 = CIFAR-100, Tiny = Tiny-ImageNet32, IN32 = ImageNet32-100. $^{{\\dagger}}$Göreli hata ölçeği [\\% puan], "
                  f"$\\delta_{{\\mathrm{{rel}}}} = {K['PROT-delta_rel']['deger']:.2f}$ \\% puan."],
          tabularx=True, kolon="l>{\\raggedright\\arraybackslash}Xccccl")

# ───────────── Tablo 3: K4 kart kararları (val) ─────────────
ad = "tablo3_kart_kararlari"
KART_SIRA = ["KART-H05-doğrulama-m=10-mutlak_pp", "KART-H05b-tarama-m=20.0-vs_m10_pp", "KART-H05b-tarama-m=40.0-vs_m10_pp",
             "KART-H09-karar-b512_T94-mutlak_pp", "KART-H09-ablasyon-b512_ep9p9-mutlak_pp", "KART-H08-doğrulama-lr×2(23.0)-mutlak_pp",
             "KART-H04-karar-w=0.75-sinir_fazlasi_e_pp", "KART-H04-karar-w=1.5-sinir_fazlasi_e_pp", "KART-H04-karar-w=2.0-sinir_fazlasi_e_pp",
             "KART-H03-eğri-2x-mutlak_pp", "KART-H03b-analiz-2×-goreli_r", "KART-H07b-analiz-tta2vs0-tta_e_pp",
             "KART-H02-doğrulama-ε=0.10-mutlak_pp", "KART-H06-tarama-s=4-mutlak_pp", "KART-H06-tarama-s=8-mutlak_pp"]
BIL = {"H05": "son-katman lr $m$", "H05b": "$m > 10$ (vs $m = 10$)", "H09": "batch $1024 \\to 512$",
       "H08": "global lr", "H04": "genişlik $w$ ($e$)", "H03": "epoch (mutlak)", "H03b": "epoch (göreli $\\bar r$)",
       "H07b": "TTA kazancı $\\bar e_{\\mathrm{TTA}}$", "H02": "etiket yumuşatma", "H06": "cutout boyu $s$"}
SEV = {"m=10": "$m = 10$", "m=20.0": "$m = 20$", "m=40.0": "$m = 40$", "b512_T94": "512", "b512_ep9p9": "512, 9.9 ep",
       "lr×2 (23.0)": "$\\times 2$ (23.0)", "w=0.75": "$w = 0.75$", "w=1.5": "$w = 1.5$", "w=2.0": "$w = 2$", "2x": "$2\\times$",
       "2×": "$2\\times$", "tta 2 vs 0": "TTA 2 vs 0", "ε=0.10": "$\\varepsilon = 0.10$", "s=4": "$s = 4$", "s=8": "$s = 8$"}
KARAR3 = {"TUT": "Kabul", "TUT (KESİN)": "Kabul", "TUT (mutlak ölçek)": "Kabul (mutlak)", "ÖLDÜR": "Ret"}
g = ["\\toprule", "Kart: bileşen & Seviye & $n$ & $\\Delta$ [pp] & \\%95 GA [pp] & $\\Delta/\\overline{\\mathrm{err}}_{\\mathrm{B0}}$ & "
     "Karar \\\\", "\\midrule"]
onceki = None
for kid in KART_SIRA:
    a = k(kid, ad)
    analiz = a["olcek"] in ("goreli_r", "tta_e_pp")
    if a["olcek"] == "goreli_r":
        delta, ga, gor = "--", "--", f"{a['deger']:.3f}$^{{\\ddagger}}$"
    else:
        delta = sayi(a["deger"], 2, True)
        ga = f"[{sayi(a['ga_alt'], 2)}, {sayi(a['ga_ust'], 2)}]"
        gor = sayi(a["goreli_d"], 3, True) if a.get("goreli_d") is not None else "--"
        if not analiz:
            delta = renk(delta, a["ga_alt"], a["ga_ust"], "yuksek")
    kart_ad = f"{a['kart']}: {BIL[a['kart']]}" if a["kart"] != onceki else ""
    onceki = a["kart"]
    g.append(f"{kart_ad} & {SEV[a['seviye']]} & {a['n']} & {delta} & {ga} & {gor} & "
             f"{KARAR3.get(a['kart_karari'], a['kart_karari'])} \\\\")
g.append("\\botrule")
tablo_yaz(ad, "K4 bileşen kartlarının ön-kayıtlı karar satırları (CIFAR-100 val; karşıt B0, aksi belirtilmedikçe). "
              "Renk: GA sıfırı dışlıyor, \\iyi{mavi kalın} artış, \\kotu{kırmızı eğik} düşüş.",
          "tab:kartlar", g,
          notlar=["Karar kart düzeyindedir ve kartın ön-kayıtlı hipotezine göredir: Kabul = bileşenin CIFAR-100'e uyarlanması gerekir; "
                  "Ret = hipotez desteklenmedi, bileşen olduğu gibi aktarılır (H05b'de $m > 10$ kazanç getirmez). "
                  "GA: $t$-tabanlı \\%95. $\\overline{\\mathrm{err}}_{\\mathrm{B0}} = 0.305$ (B0, seed 200--214). H04 farkı H03 süre--doğruluk "
                  "eğrisine göre sınır fazlasıdır. $^{\\ddagger}$H03b: hatanın giderilen göreli payı $\\bar r$; H03b/H07b analiz kartlarıdır, "
                  "eşikleri sıfır değildir ve renklenmez. Tur içi ve K4 ailesi (11 test) Holm $p$ değerleri kanıt defterindedir (KART-*)."],
          tabularx=True, kolon=">{\\raggedright\\arraybackslash}Xlccccl")

# ───────────── Tablo 4: replikasyon ─────────────
ad = "tablo4_replikasyon"
g = ["\\toprule", "Reçete & Literatür [\\%] & Bizim [\\%] & $n$ & Tolerans [pp] & Karar \\\\", "\\midrule"]
for rid, lid, ad_r in [("REP-rep94-ort", "LIT-airbench94-C10", "airbench94"),
                       ("REP-rep94muon-ort", "LIT-airbench94muon-C10", "airbench94\\_muon$^{\\ast}$")]:
    r, l = k(rid, ad), k(lid, ad)
    g.append(f"{ad_r} & {l['deger']:.2f} & {r['deger']:.2f}\\,$\\pm$\\,{r['std']:.2f} & {r['n']} & "
             f"$\\pm${r['tolerans']:.2f} & {'Yeşil' if r['karar'] == 'YEŞİL' else r['karar']} \\\\")
g.append("\\botrule")
tablo_yaz(ad, "Taban çizgisi replikasyonu: CIFAR-10 test doğruluğu, literatür ve bizim ölçümümüz (TTA dahil). "
              "Renk kodu uygulanmaz: tolerans içi = eşdeğer.",
          "tab:replikasyon", g,
          notlar=["Literatür sütunu literatürden alınmıştır: airbench94 \\cite{jordan_2024_airbench} (kaynağın 4. tablosu, $n = 10\\,000$, std 0.128 pt); "
                  "airbench94\\_muon \\cite{jordan_2025_airbenchrepo} (betik açıklaması, $n = 200$). Aynı donanımda üretilmemiştir; "
                  "tolerans = 2 $\\times$ literatür std. Bizim seed'lerimiz 0--24 (muon: 0--9) ve ön-uçuş 900, 901. "
                  "$^{\\ast}$\\texttt{torch.compile} ile derlenmiş; airbench94 derlemesiz."],
          kolon="lccccc")

# ───────────── Tablo 5: B2 donmuş konfig vs R ─────────────
ad = "tablo5_b2_vs_r"
PARAM = [("lr", "Global lr (1024 örnek başına)"), ("head_lr_mult", "Son-katman lr çarpanı $m$"), ("batch_size", "Batch"),
         ("momentum", "Momentum"), ("weight_decay", "Ağırlık bozunumu"), ("label_smoothing", "Etiket yumuşatma $\\varepsilon$"),
         ("bias_scaler", "Bias ölçekleyici"), ("whiten_bias_epochs", "Beyazlatma bias epoch"), ("translate", "Öteleme [px]"),
         ("cutout", "Cutout [px]"), ("genislik_carpani", "Genişlik $w$"), ("scaling_factor", "Logit ölçeği"),
         ("batchnorm_momentum", "Toplu normalizasyon momentumu"), ("tta_level", "TTA düzeyi"), ("norm", "Normalizasyon"),
         ("lr_sgd_govde", "SGD gövde lr (türetilmiş)"), ("head_lr_mutlak", "Son-katman lr $\\eta m$ (1024 örnek başına)"),
         ("adim@½T_94", "Adım @ $\\tfrac12T_{94}$"), ("adim@T_94", "Adım @ $T_{94}$"), ("adim@2T_94", "Adım @ $2T_{94}$")]


def kf(x):
    if isinstance(x, str):
        return {"kaynak": "kaynak", "egitim": "eğitim"}.get(x, x)
    if abs(x - round(x)) < 1e-9 and abs(x) >= 1:
        return f"{int(round(x))}"
    if x == 0:
        return "0"
    if abs(x) < 0.01:
        m, e = f"{x:.2e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{x:.4g}"


g = ["\\toprule", "Parametre & B0 & R & B2 (TPE) & B2 / R \\\\", "\\midrule"]
for p, adi in PARAM:
    b0, r, b2 = (k(f"KONF-{p}-{s}", ad)["deger"] for s in ("B0_c100", "R_c100", "B2_c100"))
    oid = f"KONF-{p}-oran_B2_c100_over_R_c100"
    oran = k(oid, ad)["deger"] if oid in K else None
    b2s = kf(b2)
    if isinstance(oran, float) and isinstance(r, float) and isinstance(b0, float) and abs(r - b0) > 1e-12 and abs(oran - 1) <= 0.05 and not p.startswith("adim"):
        b2s += "$^{\\ast}$"
    g.append(f"{adi} & {kf(b0)} & {kf(r)} & {b2s} & {f'{oran:.3f}' if isinstance(oran, float) else '--'} \\\\")
    if p == "norm":
        g.append("\\midrule")
g.append("\\botrule")
for c in ["c100_T94", "c100_T94x05", "c100_T94x2"]:
    k(f"B2B-{c}-deneme_tamam", ad)
tablo_yaz(ad, "CIFAR-100'de K5'te koşan yapılandırmalar: naif port B0, kural R ve donmuş eşit-bütçe TPE (B2). "
              "Renk kodu uygulanmaz (yapılandırma).",
          "tab:b2-vs-r", g,
          notlar=["$^{\\ast}$B2'nin R'nin bir sürücüsüne ($\\neq$ B0) \\%5 içinde yakınsadığı değer. B2'nin üç bütçedeki donmuş parametreleri "
                  "epoch dışında aynıdır ($\\tfrac12T_{94}$ ve $2T_{94}$ aramaları, ikinci başlangıç olarak verilen $T_{94}$ yapılandırmasını geçemedi). "
                  "Global lr ve $\\eta m$ 1024 örnek başına hiperparametre ölçeğinde, SGD gövde lr momentumla normalize edilmiş türetilmiş ölçektedir. "
                  "Değerler koşum \\texttt{meta.json:hyp\\_etkin}'den."],
          tabularx=True, kolon=">{\\raggedright\\arraybackslash}XYYYY")

# ───────────── Tablo 6: deney kaydı ─────────────
ad = "tablo6_deney_kaydi"
FAZ = [("K3_replikasyon/B0/B1/kalibrasyon", "K3: replikasyon, B0/B1, kalibrasyon", "val"), ("K4_tur_1", "K4 tur 1: kartlar", "val"),
       ("K4_tur_2", "K4 tur 2: kartlar", "val"), ("K4_tur_3", "K4 tur 3: kartlar", "val"), ("K4_tur_4", "K4 tur 4: H11 birleşim", "val"),
       ("B2_TPE_araması", "B2 TPE araması (CIFAR-100 + Tiny B2-hedef)", "val"), ("K5_final", "K5 final (test, bir kez)", "test"),
       ("TOPLAM", "Ara toplam (K3–K5)", "")]
# 2026-10-29: K6 sonrası EK dışı (mekanizma) + EK ön-kayıt (IN32 K-taraması) + proje toplamı — EK-KAYIT-* kayıtlarından
# (evidence/turetilmis/ek_deney_kaydi.csv; aynı yöntem: Σ .done:sure_sn/3600). Ara toplamlar ve proje toplamı kayıttan okunur (elle toplanmaz).
FAZ_SONRA = [("EK-KAYIT-disi-mek-head", "Mekanizma ölçümü (head; post-hoc)", "val"),
             ("EK-KAYIT-disi-kuyruksuz", "Mekanizma duman (kuyruk dışı)", "val"),
             ("ARA", None, None),
             ("EK-KAYIT-kal", "EK: kalibrasyon (doğruluk gizli)", "val"),
             ("EK-KAYIT-b0", "EK: $T_{94}^{\\mathrm{hedef}}$ için B0 (seed 2000--2004)", "test"),
             ("EK-KAYIT-final", "EK: final (R, B2-akt., B0; $K$ = 50/100/200)", "test"),
             ("EK-KAYIT-suretekrar", "EK: süre tekrarı$^{a}$", "test"),
             ("EK-KAYIT-sonda", "EK: hız sondası", "val"),
             ("EK-KAYIT-TOPLAM", "EK ara toplamı", ""),
             ("ARA", None, None),
             ("EK-KAYIT-PROJE", "Proje toplamı", "")]
g = ["\\toprule", "Faz & Bölüm & Koşum & rc $\\neq 0$ & GPU-sa \\\\", "\\midrule"]
for fid, adi, bol in FAZ:
    if fid == "TOPLAM":
        g.append("\\midrule")
    ks = k(f"KAYIT-{fid}-kosum_dizini", ad)["deger"]
    rc = k(f"KAYIT-{fid}-rc_degil0", ad)["deger"]
    gs = k(f"KAYIT-{fid}-gpu_sa", ad)["deger"]
    g.append(f"{adi} & {bol} & {ks} & {rc} & {gs:.2f} \\\\")
g.append("\\midrule")
for fid, adi, bol in FAZ_SONRA:
    if fid == "ARA":
        g.append("\\midrule")
        continue
    ks = k(f"{fid}-kosum_dizini", ad)["deger"]
    rc = k(f"{fid}-rc_degil0", ad)["deger"]
    gs = k(f"{fid}-gpu_sa", ad)["deger"]
    g.append(f"{adi} & {bol} & {ks} & {rc} & {gs:.2f} \\\\")
g.append("\\botrule")
for x in ("EK-KAYIT-final-done_yok", "EK-KAYIT-PROJE-done_yok", "EK-SURE-dogruluk_ihlal"):
    k(x, ad)
tablo_yaz(ad, "Deney kaydı: faz başına koşum sayısı, başarısız koşum ve GPU-saat. Renk kodu uygulanmaz (betimsel).",
          "tab:deney-kaydi", g,
          notlar=["GPU-sa = koşum başına duvar süresi toplamı (ısınma ve değerlendirme dahil). Kaynak: koşum dizinlerindeki "
                  "\\texttt{.done} kayıtları; K3 adı \\texttt{K3\\_replikasyon/B0/B1/kalibrasyon}. EK = ayrı mühürlü ek ön-kayıt "
                  "(ImageNet32 sınıf sayısı taraması). $^{a}$Süre bandı dışındaki koşumların aynı seed ile süre tekrarı; doğruluk her zaman "
                  f"orijinal koşumdan alınır. EK final satırındaki {K['EK-KAYIT-final-done_yok']['deger']} kesik koşumun "
                  "\\texttt{.done} kaydı yoktur (koşum sayısında var, GPU-sa'da yok); hız sondalarının ikisi eşzamanlı koştuğundan "
                  "duvar toplamı o aralıkta örtüşür."],
          tabularx=True, kolon=">{\\raggedright\\arraybackslash}XcYYY")

# ───────────── Tablo 7: yakın-kopya duyarlılığı ─────────────
ad = "tablo7_yakin_kopya"
ALT = [("birlesik_onkayit", "Birleşik$^{\\S}$"), ("cifair", "ciFAIR"), ("dhash4", "dHash $\\leq 4$"), ("cifair_test_ici_dahil", "ciFAIR + iç")]
g = ["\\toprule", "Id & Tam küme & " + " & ".join(x[1] for x in ALT) + " \\\\",
     "$n_{\\textrm{çıkarılan}}$ & 0 & " + " & ".join(str(K[f"YK-{a}-H_P1"]["n_cikarilan"]) for a, _ in ALT) + " \\\\", "\\midrule"]


def hp_renk(metin, ga_alt, deger):
    return f"\\iyi{{{metin}}}" if (ga_alt > 0 and deger >= DELTA) else metin


for h in ["H_P1", "H_P2", "H_P3", "H_P4"]:
    a = k(f"AILE-{h}", ad)
    hucre = [hp_renk(sayi(a["deger"], 2, True), a["ga_alt"], a["deger"])]
    for alt, _ in ALT:
        y = k(f"YK-{alt}-{h}", ad)
        hucre.append(hp_renk(sayi(y["deger"], 2, True), y["ga_alt"], y["deger"]))
    g.append(f"H\\textsubscript{{P{h[-1]}}} & " + " & ".join(hucre) + " \\\\")
g.append("\\botrule")
tablo_yaz(ad, "Yakın-kopya test görüntüleri çıkarıldığında birincil CIFAR-100 farkları [pp]. Renk: \\iyi{mavi kalın} = GA alt $> 0$ ve fark $\\geq \\delta$.",
          "tab:yakin-kopya", g,
          notlar=["$^{\\S}$Ön-kayıtlı birincil tanım: ciFAIR eğitim-yakın-kopya listesi \\cite{barz_2020_cifair} $\\cup$ bizim dHash-64 "
                  "(Hamming $\\leq 4$) listemiz. GA'lar ve seed-pozitif sayıları kanıt defterinde (YK-*)."],
          kolon="lccccc")

# ───────────── Tablo 8: FLOP eş-paneli (ek) ─────────────
ad = "tablo8_flop"
FROWS = []
for gid, gad in G3:
    for kol in ["B0", "B2", "R"]:
        FROWS.append((f"{kol}-CIFAR-100-{gid}", kol, f"C100, {gad}"))
    if gid == "G1":
        FROWS.append(("B1-CIFAR-100-G1", "B1$^{\\ast}$", f"C100, {gad}"))
FROWS += [("B0_ab95-CIFAR-100-T95", "B0 (ab95)", "C100, $T_{95}$"), ("B0_ab96-CIFAR-100-T96", "B0 (ab96)", "C100, $T_{96}$")]
for v in ["Tiny-ImageNet32", "ImageNet32-100"]:
    for kol in ["B0", "B2_aktarim", "B2_hedef", "R"]:
        if f"FLOP-{kol}-{v}-Th" in K:
            FROWS.append((f"{kol}-{v}-Th", {"B2_aktarim": "B2-aktarım", "B2_hedef": "B2-hedef"}.get(kol, kol), f"{ {'Tiny-ImageNet32': 'Tiny', 'ImageNet32-100': 'IN32'}[v]}, $T_{{94}}^{{\\mathrm{{hedef}}}}$"))
g = ["\\toprule", "Kol & Veri, bütçe & PFLOP & FLOP / R & Epoch & Adım & Süre [s] & Doğruluk [\\%] \\\\", "\\midrule"]
onceki = None
for kid, kol, vb in FROWS:
    f = k(f"FLOP-{kid}", ad)
    s = k(f"SURE-{kid}", ad)
    a = k(f"ACC-{kid}", ad)
    if onceki is not None and vb != onceki:
        g.append("\\addlinespace")
    oran = f"{f['flop_orani_R']:.3f}" if f.get("flop_orani_R") is not None else "--"
    g.append(f"{kol} & {vb if vb != onceki else ''} & {f['deger']:.3f} & {oran} & {f['epoch']:.2f} & {int(round(f['adim']))} & "
             f"{s['deger']:.1f} & {a['deger']:.2f} \\\\")
    onceki = vb
g.append("\\botrule")
EP_PHI = k("KONF-train_epochs@T_94-B0_c100", ad)["deger"]
EP_ADIM = int(round(K["FLOP-B0-CIFAR-100-G1"]["adim"]))
tablo_yaz(ad, "FLOP eş-paneli: kol başına eğitim + TTA FLOP, epoch, adım, medyan eğitim süresi ve test doğruluğu. Renk kodu uygulanmaz (betimsel).",
          "tab:flop", g,
          notlar=["C100 = CIFAR-100, Tiny = Tiny-ImageNet32, IN32 = ImageNet32-100; $T_{94}^{\\mathrm{hedef}}$ = hedefin $T_{94}$'ü. "
                  "Epoch = adım $\\times B / N_{\\textrm{eğitim}}$ (gerçekleşen örnek geçişi); $\\Phi_T$'nin epoch'u "
                  f"$\\lfloor N_{{\\textrm{{eğitim}}}}/B \\rfloor$ adımlık birimdedir (B0, $T_{{94}}$: {EP_PHI:.1f} epoch = {EP_ADIM} adım). "
                  "FLOP = yalnız matmul/konvolüsyon (ileri+geri tahmini).$^{\\ast}$B1 \\texttt{torch.compile} ile derlenmiştir; airbench kolları "
                  "derlemesizdir, süre ekseninde Pareto üyeliği yalnız aynı derleme durumunda karşılaştırılır. $T_{95}$/$T_{96}$ satırları betimseldir ($n = 5$)."],
          tabularx=True, kolon="l>{\\raggedright\\arraybackslash}XYYYYYY")

# ───────────── Tablo 9: test hata kırılımı (ek) ─────────────
ad = "tablo9_hata_kirilim"
# Kaba doğruluk farkı = −(süp.-arası farkı) olduğundan ayrı sütun taşınmaz (hakem Ö12).
MET = [("acc", "yuksek"), ("super_ici_hata", "dusuk"), ("super_arasi_hata", "dusuk"), ("test_nll", "dusuk"),
       ("test_ece", "dusuk")]


def renk_delta(metin, deger, ga_alt, ga_ust):
    """Doğruluk sütunu: Tablo 2 karar ölçütü (|fark| ≥ δ ve GA sıfırı dışlıyor)."""
    if ga_alt is None or ga_ust is None:
        return metin
    if deger >= DELTA and ga_alt > 0:
        return f"\\iyi{{{metin}}}"
    if deger <= -DELTA and ga_ust < 0:
        return f"\\kotu{{{metin}}}"
    return metin


KROWS = []
for gid, gad in G3:
    for kar in ["R-B0", "R-B2"]:
        KROWS.append(("CIFAR-100", gid, kar, f"C100, {gad}"))
    if gid == "G1":
        KROWS.append(("CIFAR-100", gid, "R-B1", f"C100, {gad}"))
for kar in ["R-B0", "R-B2_aktarim", "R-B2_hedef"]:
    KROWS.append(("Tiny-ImageNet32", "Th", kar, "Tiny"))
for kar in ["R-B0", "R-B2_aktarim"]:
    KROWS.append(("ImageNet32-100", "Th", kar, "IN32"))
KAD = {"R-B0": "B0", "R-B2": "B2", "R-B1": "B1", "R-B2_aktarim": "B2-akt.", "R-B2_hedef": "B2-hedef"}
g = ["\\toprule", " & & \\multicolumn{5}{c}{$\\Delta$ = R $-$ karşıt} \\\\", "\\cmidrule(lr){3-7}",
     "Veri, bütçe & Karşıt & Doğr. & Süp.-içi & Süp.-arası & NLL [nat] & ECE \\\\", "\\midrule"]
onceki = None
for veri, gid, kar, vb in KROWS:
    h = []
    for m, yon in MET:
        kid = f"KIR-{veri}-{gid}-{kar}-{m}"
        if kid not in K:
            h.append("--")
            continue
        a = k(kid, ad)
        nd = 3 if m == "test_nll" else 2
        if m == "acc":
            h.append(renk_delta(sayi(a["deger"], nd, True), a["deger"], a["ga_alt"], a["ga_ust"]))
        else:
            h.append(renk(sayi(a["deger"], nd, True), a["ga_alt"], a["ga_ust"], yon))
    if onceki is not None and vb != onceki:
        g.append("\\addlinespace")
    g.append(f"{vb if vb != onceki else ''} & {KAD[kar]} & " + " & ".join(h) + " \\\\")
    onceki = vb
g.append("\\botrule")
tablo_yaz(ad, "Test hata kırılımı: eşli farklar [pp; NLL nat], nominal ve düzeltmesiz. \\iyi{Mavi kalın} R lehine, "
              "\\kotu{kırmızı eğik} R aleyhine; ölçüt dipnotta.",
          "tab:hata-kirilim", g,
          notlar=[f"Renk ölçütü: Doğr. sütununda $|\\Delta| \\geq \\delta = {DELTA:.1f}$~pp ve GA sıfırı dışlıyor (Tablo~\\ref{{tab:birincil}}'in marjı); "
                  "öteki sütunlarda eşli \\%95 GA sıfırı dışlıyor. Süp.-içi/arası: yanlış tahminin aynı/başka süper-sınıfta olma oranı "
                  "(doğr. + süp.-içi + süp.-arası = 1); kaba (süper-sınıf) doğruluk farkı süp.-arası farkının eksi işaretlisidir. C100 = CIFAR-100, Tiny = Tiny-ImageNet32, IN32 = ImageNet32-100. CIFAR-100'de seed 1000--1039 ($n = 40$); hedeflerde tahmin dosyası yok, yalnız "
                  "doğruluk/NLL/ECE. K5 sonrası betimsel; düzeltmesiz."],
          tabularx=True, kolon="llYYYYY")

# ───────────── Tablo 10: EK ön-kayıt — ImageNet32 K-taraması @ n_c = 500 (Holm-6; H_E1–H_E6) ─────────────
# Tablo 2 ile AYNI sütun düzeni; ayrı aile olduğu için ayrı tablo. Yazar isterse bu satırlar Tablo 2'ye \midrule ile ikinci blok olarak
# eklenebilir (dipnotta "Holm (9) / Holm (6)" ayrımı yazılmak şartıyla); F6 (fig:k-taramasi) aynı sayıların görselidir.
ad = "tablo10_ek_k_taramasi"
EKARS = {"R − B0": "R $-$ B0", "R − B2-aktarım": "R $-$ B2-akt."}
g = ["\\toprule", "Id & Karşılaştırma & $K$ & Fark [pp] & \\%95 GA [pp] & $p_{\\mathrm{Holm}}$ & $d_z$ & Karar \\\\", "\\midrule"]
sira = sorted((f"EK-AILE-H_E{i}" for i in range(1, 7)), key=lambda x: (K[x]["K"], x))
onceki = None
for kid in sira:
    a = k(kid, ad)
    if onceki is not None and a["K"] != onceki:
        g.append("\\addlinespace")
    fark = sayi(a["deger"], 2, True)
    if a["karar"] == "DOGRULANDI":
        fark = f"\\iyi{{{fark}}}"
    esd = "$^{\\ddagger}$" if a.get("esdegerlik_betimsel") else ""
    g.append(f"H\\textsubscript{{E{kid[-1]}}} & {EKARS[a['yontem']]} & {a['K']} & {fark} & "
             f"[{sayi(a['ga_alt'], 2)}, {sayi(a['ga_ust'], 2)}]{esd} & {pfmt(a['p_holm'])} & {sayi(a['d_z'], 2)} & {KARAR[a['karar']]} \\\\")
    onceki = a["K"]
g.append("\\botrule")
for x in ["EK-PROT-delta", "EK-PROT-n", "EK-PROT-aile_buyuklugu", "EK-AILE-dogrulanan_sayisi", "EK-ESD-H_E6"]:
    k(x, ad)
tablo_yaz(ad, "Ek ön-kayıt: ImageNet32 sınıf sayısı taraması, sınıf başına 500 eğitim görüntüsü (test; ayrı Holm ailesi). "
              "Renk: \\iyi{mavi kalın} = karar kuralı sağlandı.",
          "tab:ek-k-taramasi", g,
          notlar=[f"Karar kuralı Tablo~\\ref{{tab:birincil}} ile aynı ($p_{{\\mathrm{{Holm}}}} < 0.05$ $\\wedge$ fark $\\geq \\delta = "
                  f"{K['EK-PROT-delta']['deger']:.1f}$~pp $\\wedge$ GA alt $> 0$); Holm ({K['EK-PROT-aile_buyuklugu']['deger']} test, ana "
                  f"aileden ayrı). $n = {K['EK-PROT-n']['deger']}$ seed ({K['EK-PROT-n']['seedler']}); GA: yüzdelik bootstrap ($N_{{\\mathrm{{boot}}}} = 10\\,000$). "
                  "$K$: ImageNet32'den seçilen sınıf sayısı (sınıf başına 500 eğitim görüntüsü); $K = 100$ sınıfları ana ImageNet32-100 ile aynı. "
                  "$^{\\ddagger}$GA $\\subset \\pm\\delta$ (betimsel eşdeğerlik okuması; karar değil)."],
          tabularx=False, kolon="llcccccl")

(OUT / "_kanit_izleri.json").write_text(json.dumps({t: list(dict.fromkeys(v)) for t, v in KULLANILAN.items()}, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
print("tablolar:", ", ".join(sorted(KULLANILAN)))

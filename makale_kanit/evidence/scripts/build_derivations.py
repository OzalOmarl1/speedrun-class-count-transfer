# -*- coding: utf-8 -*-
"""build_derivations.py — notes/derivations.md: makalede kullanılabilecek türetilmiş değerler (YALNIZ evidence.json kayıtlarından,
kaynak id + formül ile). Yeni istatistiksel test YOK."""
import json
from pathlib import Path

MWS = Path(__file__).resolve().parents[2]
K = {k["id"]: k for k in json.loads((MWS / "evidence" / "evidence.json").read_text(encoding="utf-8"))["kayitlar"]}
L = ["# Türetilmiş Değerler (evidence.json'dan; üretici evidence/scripts/build_derivations.py)", "",
     "Her satır: tanım · formül · kaynak id'ler · değer. Yeni test yoktur; GA'lar kaynak kayıtlarındaki GA'lardır.", ""]


def satir(ad, formul, ids, deger, birim="", not_=""):
    L.append(f"- **{ad}** = `{formul}` · kaynak: {', '.join(ids)} · **{deger}{birim}**" + (f" — {not_}" if not_ else ""))


v = lambda i: K[i]["deger"]  # noqa: E731

L.append("## Süre–doğruluk ve bütçe bağımlılığı (CIFAR-100 test)")
for g, ad in [("G05", "½T_94"), ("G1", "T_94"), ("G2", "2T_94")]:
    kid = {"G05": "KESIF-R-B2-G05", "G1": "AILE-H_P1", "G2": "KESIF-R-B2-G2"}[g]
    satir(f"R − B2 @{ad}", "kayıt değeri", [kid], f"{v(kid):+.2f}", " pp", f"GA [{K[kid]['ga_alt']:.2f}, {K[kid]['ga_ust']:.2f}]")
satir("½T'den 2T'ye R−B2 avantajının kapanması", "R−B2@½T − R−B2@2T", ["KESIF-R-B2-G05", "KESIF-R-B2-G2"],
      f"{v('KESIF-R-B2-G05') - v('KESIF-R-B2-G2'):.2f}", " pp", "betimsel fark; test değil")
for g in ["G05", "G1", "G2"]:
    satir(f"Λ_rel seed ortalaması @{g}", "mean_s (err_B0 − err_B2)/err_B0", [f"PH-LAMBDArel-{g}"], f"{v(f'PH-LAMBDArel-{g}'):.2f}", " %",
          "betimsel (H_P5 testinde yok)" if g == "G1" else "H_P5 bileşeni")
satir("Λ (pp) @½T ve @2T", "B2 − B0 eşli", ["PH-B2-B0-G05", "PH-B2-B0-G2"], f"{v('PH-B2-B0-G05'):.2f} / {v('PH-B2-B0-G2'):.2f}", " pp")
satir("H_P5 pp hâli (ikincil)", "Λ(½T) − Λ(2T)", ["KESIF-H_P5_pp"], f"{v('KESIF-H_P5_pp'):.2f}", " pp")
satir("B0'ın kısa bütçe açığı oranı", "(R−B0@½T)/(R−B0@2T)", ["KESIF-R-B0-G05", "KESIF-R-B0-G2"],
      f"{v('KESIF-R-B0-G05') / v('KESIF-R-B0-G2'):.2f}", "×")

L += ["", "## Eşdeğerlik okuması (post-hoc betimsel; δ = 0.3 pp; yeni test yok)"]
for e in ["ESD-H_P1", "ESD-H_P9", "ESD-R-B2-G2"]:
    k = K[e]
    satir(e, "max(|GA_alt|, |GA_üst|) < δ ⇔ GA ⊂ (−δ, δ)", k["kaynak_idler"], f"{k['deger']:.2f}", " pp",
          f"GA [{k['ga_alt']:.2f}, {k['ga_ust']:.2f}] ⊂ (−0.3, 0.3): {k['ga_delta_icinde']}")

L += ["", "## Hata kırılımı (K5 sonrası; ön-kayıtlı ikincil)"]
a, c = "KIR-CIFAR-100-G05-R-B2-acc", "KIR-CIFAR-100-G05-R-B2-coarse_acc"
satir("½T'de R−B2 kazancının süper-sınıflar-arası payı", "Δcoarse_acc / Δacc", [c, a], f"{v(c) / v(a) * 100:.0f}", " %",
      f"Δacc {v(a):.2f} pp, Δcoarse {v(c):.2f} pp")
satir("½T'de R > B2 olan süper-sınıf sayısı (GA > 0)", "sayım", ["SUPER-G05-R-B2-n_ga_pozitif", "SUPER-G05-R-B2-n_pozitif"],
      f"{v('SUPER-G05-R-B2-n_ga_pozitif')} (GA>0) / {v('SUPER-G05-R-B2-n_pozitif')} (ort>0) / 20")
satir("T_94'te R−B2 sınıf dağılımı", "n_a_buyuk / n_a_kucuk", ["SINIF-CIFAR-100-G1-R-B2-n_a_buyuk", "SINIF-CIFAR-100-G1-R-B2-n_a_kucuk"],
      f"{v('SINIF-CIFAR-100-G1-R-B2-n_a_buyuk')} / {v('SINIF-CIFAR-100-G1-R-B2-n_a_kucuk')}", " sınıf")

L += ["", "## FLOP ve yapılandırma"]
satir("B1'in R'ye FLOP oranı @T_94", "flop_orani_R", ["FLOP-B1-CIFAR-100-G1"], f"{K['FLOP-B1-CIFAR-100-G1']['flop_orani_R']:.2f}", "×")
for g in ["G05", "G1", "G2"]:
    satir(f"B0'ın R'ye FLOP oranı @{g}", "flop_orani_R", [f"FLOP-B0-CIFAR-100-{g}"], f"{K[f'FLOP-B0-CIFAR-100-{g}']['flop_orani_R']:.3f}", "×")
satir("B2/R global lr oranı", "oran", ["KONF-lr-oran_B2_c100_over_R_c100"], f"{v('KONF-lr-oran_B2_c100_over_R_c100'):.3f}")
satir("B2/R head_lr_mult oranı", "oran", ["KONF-head_lr_mult-oran_B2_c100_over_R_c100"], f"{v('KONF-head_lr_mult-oran_B2_c100_over_R_c100'):.3f}")
satir("B2/R mutlak head lr oranı", "oran", ["KONF-head_lr_mutlak-oran_B2_c100_over_R_c100"], f"{v('KONF-head_lr_mutlak-oran_B2_c100_over_R_c100'):.3f}")
gs = sum(v(f"B2B-{c}-gpusa") for c in ["c100_T94", "c100_T94x05", "c100_T94x2"])
de = sum(v(f"B2B-{c}-n_b2_gerceklesen") for c in ["c100_T94", "c100_T94x05", "c100_T94x2"])
satir("B2 CIFAR-100 toplam arama GPU-sa", "Σ_G (duvar_arama + doğrulama×ort)/3600", [f"B2B-{c}-gpusa" for c in ["c100_T94", "c100_T94x05", "c100_T94x2"]],
      f"{gs:.2f}", " GPU-sa", f"N_dev geliştirme GPU-sa {v('PROT-N_dev_gpusa'):.2f} (PROT-N_dev_gpusa)")
satir("B2 CIFAR-100 toplam değerlendirme", "Σ_G n_b2_gerceklesen", [f"B2B-{c}-n_b2_gerceklesen" for c in ["c100_T94", "c100_T94x05", "c100_T94x2"]],
      f"{de}", " değerlendirme", f"N_dev = {v('PROT-N_dev')} (PROT-N_dev)")
satir("B2-hedef (Tiny) gerçekleşen/hedef deneme", "deneme_tamam / deneme_hedef", ["B2B-tiny_T94-deneme_tamam", "B2B-tiny_T94-deneme_hedef"],
      f"{v('B2B-tiny_T94-deneme_tamam')} / {v('B2B-tiny_T94-deneme_hedef')}", "", f"GPU-sa ≈ {v('B2B-tiny_T94-gpusa'):.2f}; azaltılmış")

L += ["", "## Yakın-kopya duyarlılığı"]
for h in ["H_P1", "H_P2", "H_P4"]:
    k = K[f"YK-birlesik_onkayit-{h}"]
    satir(f"{h} tam → yakın-kopyasız", "alt_kume_fark − tam_kume_fark", [f"YK-birlesik_onkayit-{h}", f"AILE-{h}"],
          f"{k['tam_kume']:.3f} → {k['deger']:.3f} (Δ {k['degisim']:+.3f})" if "tam_kume" in k else f"{k['tam_kume_fark']:.3f} → {k['deger']:.3f} (Δ {k['degisim']:+.3f})", " pp")
for kol in ["R", "B2", "B0"]:
    satir(f"{kol} @T_94 kalan / çıkarılan doğruluk", "acc_kalan_ort, acc_cikarilan_ort",
          [f"YKKOL-{kol}-G1-acc_kalan_ort", f"YKKOL-{kol}-G1-acc_cikarilan_ort"],
          f"{v(f'YKKOL-{kol}-G1-acc_kalan_ort'):.2f} / {v(f'YKKOL-{kol}-G1-acc_cikarilan_ort'):.2f}", " %")

L += ["", "## Deney kaydı"]
satir("Toplam koşum / GPU-sa", "Σ", ["KAYIT-TOPLAM-kosum_dizini", "KAYIT-TOPLAM-gpu_sa"],
      f"{v('KAYIT-TOPLAM-kosum_dizini')} / {v('KAYIT-TOPLAM-gpu_sa'):.2f}")
satir("Test (K5) payı", "K5 GPU-sa / toplam", ["KAYIT-K5_final-gpu_sa", "KAYIT-TOPLAM-gpu_sa"],
      f"{v('KAYIT-K5_final-gpu_sa') / v('KAYIT-TOPLAM-gpu_sa') * 100:.1f}", " %")
(MWS / "notes" / "derivations.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))

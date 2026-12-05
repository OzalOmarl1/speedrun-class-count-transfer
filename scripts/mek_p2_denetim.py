# -*- coding: utf-8 -*-
"""
mek_p2_denetim.py — P2 YANLIŞLANDI denetimi (makale için sonradan eklendi — deney-gelistirici, 2026-10-27). GPU'suz, yalnız okur.

Girdi: sonuclar/mekanizma/{olcum_adim,olcum_son,ongoru}.csv (kuyruk mek-head, `mek_head_olcum.py topla` çıktısı).
Çıktı: sonuclar/mekanizma/p2_denetim.csv (uzun: bolum, varyant, olcut, deger, aciklama). Yeni öngörü/eşik YOK; betimsel.
  bolum=adim1      : aynı seed → aynı başlangıç + aynı ilk batch; ||Δw||_RC/||Δw||_B0 (ölçüm doğrulaması: ≈ m beklenir)
  bolum=kosum_ort  : adım>1 ölçüm ortalamaları (seed ortalaması): head satır normu, ||g||, ||Δw||, rel_dw, lr·||g||/||w||
  bolum=yorunge    : t/T ∈ {0.1, 0.25, 0.5, 0.75, 0.99} (±0.03) head rel_dw + bozunum-tabanı tahmini
  bolum=son        : son model; head satır normu büyümesi, val/eğitim-alt marj, marj/LS-opt, p(doğru)
  bolum=p2_formul  : P2/P2t log-açığı kapama formülünün pay/payda bileşenleri
Bozunum tabanı (türetilmiş, yaklaşık): airbench94'te head grubunun adım başı ayrık bozunumu sched(t)·wd, wd = 0.0153·1024/kilostep
(m'den ve lr'den BAĞIMSIZ; H05 varyantı wd_head = wd/(m·lr)); sabit yönde Nesterov kalıcı-durum çarpanı 1/(1−β) = 6.67 →
taban ≈ 6.67·0.001996·sched(t)·||w|| (yön tutarlılığı varsayımı; üst-yaklaşık).
"""
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
D = WS / "sonuclar" / "mekanizma"
V = ["MEK_B0_c10", "MEK_B0_c100", "MEK_RC_c100", "MEK_B0_tiny", "MEK_RC_tiny", "MEK_B0_tinyES", "MEK_RC_tinyES"]
K = {"MEK_B0_c10": 10, "MEK_B0_c100": 100, "MEK_RC_c100": 100}
K.update({v: 200 for v in V[3:]})
T = {v: (862 if v in ("MEK_B0_tiny", "MEK_RC_tiny") else 426) for v in V}
SEED = ("100", "101", "102")
BETA = 0.85
KS = 1024 * (1 + 1 / (1 - BETA))
WD = 0.0153 * 1024 / KS


def sched(t):
    w = 0.23
    return 0.2 + 0.8 * t / w if t < w else 1.0 - 0.93 * (t - w) / (1 - w)


def main():
    step = defaultdict(dict)
    with open(D / "olcum_adim.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["varlik"] in ("head", "opt", "batch", "govde"):
                step[(r["varyant"], r["seed"], int(r["adim"]))][(r["varlik"], r["olcut"])] = float(r["deger"])
    son = defaultdict(lambda: defaultdict(list))
    with open(D / "olcum_son.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            son[r["varyant"]][(r["kume"], r["varlik"], r["olcut"])].append(float(r["deger"]))
    out = []

    def ekle(b, v, o, x, a=""):
        out.append([b, v, o, repr(float(x)), a])

    # 1) adım 1 doğrulaması
    for kk, m in (("c100", 10), ("tiny", 20)):
        for s in SEED:
            b, r = step[(f"MEK_B0_{kk}", s, 1)], step[(f"MEK_RC_{kk}", s, 1)]
            ekle("adim1", f"RC/B0_{kk}_s{s}", "head_dw_orani", r[("head", "dw_norm")] / b[("head", "dw_norm")], f"m={m}")
            ekle("adim1", f"RC/B0_{kk}_s{s}", "head_g_orani", r[("head", "g_norm")] / b[("head", "g_norm")], "1 beklenir (aynı init+batch)")
            ekle("adim1", f"RC/B0_{kk}_s{s}", "govde_dw_orani", r[("govde", "dw_norm")] / b[("govde", "dw_norm")], "1 beklenir")
    # 2) koşum ortalamaları
    for v in V:
        acc = defaultdict(list)
        for s in SEED:
            x = defaultdict(list)
            for (vv, ss, k), d in step.items():
                if vv != v or ss != s or k <= 1:
                    continue
                w, g, dw, lr = d[("head", "w_norm")], d[("head", "g_norm")], d[("head", "dw_norm")], d[("opt", "lr_head")]
                x["head_satir_norm"].append(w / math.sqrt(K[v]))
                x["head_g_norm"].append(g)
                x["head_dw_norm"].append(dw)
                x["head_rel_dw"].append(dw / w)
                x["head_lr_g_bolu_w"].append(lr * g / w)
                x["bozunum_tabani_tahmini"].append(WD / (1 - BETA) * sched(k / T[v]))
            for o, xs in x.items():
                acc[o].append(st.mean(xs))
        for o, xs in acc.items():
            ekle("kosum_ort", v, o, st.mean(xs), "adım>1 ölçüm ort., 3 seed ort.")
    # 3) yörünge
    for v in V:
        for tq in (0.1, 0.25, 0.5, 0.75, 0.99):
            rs, ws = [], []
            for (vv, s, k), d in step.items():
                if vv == v and k > 1 and abs(k / T[v] - tq) <= 0.03:
                    rs.append(d[("head", "dw_norm")] / d[("head", "w_norm")])
                    ws.append(d[("head", "w_norm")] / math.sqrt(K[v]))
            ekle("yorunge", v, f"head_rel_dw_t{tq}", st.mean(rs))
            ekle("yorunge", v, f"head_satir_norm_t{tq}", st.mean(ws))
            ekle("yorunge", v, f"bozunum_tabani_t{tq}", WD / (1 - BETA) * sched(tq), "türetilmiş yaklaşık")
    # 4) son model
    for v in V:
        d = son[v]
        mm = lambda k: st.mean(d[k])  # noqa: E731
        wb = mm(("agirlik", "head", "w_norm_bas")) / math.sqrt(K[v])
        ws = mm(("agirlik", "head", "w_norm_son")) / math.sqrt(K[v])
        ekle("son", v, "head_satir_norm_bas", wb)
        ekle("son", v, "head_satir_norm_son", ws)
        ekle("son", v, "head_norm_buyume", ws / wb)
        ekle("son", v, "head_toplam_rel_hareket", mm(("agirlik", "head", "toplam_rel_hareket")))
        for kume in ("val_notta", "egitim_alt_notta"):
            for o in ("acc", "p_dogru_ort", "marj_ort", "marj_ls_orani", "dogru_logit_ort", "maxdiger_logit_ort", "logit_norm_ort"):
                ekle("son", v, f"{kume}_{o}", mm((kume, "model", o)))
    # 5) P2 formül bileşenleri
    ref = {o: [float(r[3]) for r in out if r[0] == ("kosum_ort" if o == "head_rel_dw" else "son") and r[1] == "MEK_B0_c10" and r[2] == o][0]
           for o in ("head_rel_dw", "head_toplam_rel_hareket")}
    for kk in ("c100", "tiny", "tinyES"):
        for o, b_ in (("head_rel_dw", "kosum_ort"), ("head_toplam_rel_hareket", "son")):
            g = lambda v: [float(r[3]) for r in out if r[0] == b_ and r[1] == v and r[2] == o][0]  # noqa: E731
            b0, rc = g(f"MEK_B0_{kk}"), g(f"MEK_RC_{kk}")
            pay, payda = abs(math.log(rc / ref[o])), abs(math.log(b0 / ref[o]))
            ekle("p2_formul", kk, f"{o}_B0_log_acik", math.log(b0 / ref[o]), "payda (işaretli)")
            ekle("p2_formul", kk, f"{o}_RC_log_sapma", math.log(rc / ref[o]), "pay (işaretli; + = aşırı atış)")
            ekle("p2_formul", kk, f"{o}_f", 1 - pay / payda, "ongoru.csv ile aynı olmalı")
    with open(D / "p2_denetim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bolum", "varyant", "olcut", "deger", "aciklama"])
        w.writerows(out)
    print(f"yazıldı: {D / 'p2_denetim.csv'} ({len(out)} satır)")
    for r in out:
        if r[0] in ("adim1", "p2_formul") or r[2] in ("head_rel_dw", "head_lr_g_bolu_w", "bozunum_tabani_tahmini", "head_norm_buyume"):
            print(*r[:4])


if __name__ == "__main__":
    main()

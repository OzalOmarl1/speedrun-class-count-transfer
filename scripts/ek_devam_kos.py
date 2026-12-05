# -*- coding: utf-8 -*-
"""
ek_devam_kos.py — MÜHÜR DIŞI. Kesilen bir EK kuyruğunun eksik satırlarını, ORİJİNAL kuyruk adıyla (config.kuyruk aynı kalır;
mühürlü ek_tahlil_in32.py ve denetle koşumları bu adla toplar) ve BİREBİR AYNI satırlarla koşar.

Neden (2026-10-28): 03:16'da Windows kullanıcı oturumu kapandı + uyku (Winlogon 7002, SetSuspendState) → ek-in32-100n500
56/115'te kesildi: 1 koşum yarıda (R s2020, .done/metrics yok), 58 koşum STATUS_DLL_INIT_FAILED ile hiç başlamadı (dizin yok).
Teknik arıza → aynı seed/ayarla yeniden koşum (EK-ONKAYIT §8 / RUNBOOK). Hiçbir doğruluk okunmaz/yazdırılmaz.

Eksik = kuyruk satırı (varyant, seed) için config.kuyruk == AD ∧ .done rc == 0 olan koşum dizini YOK. Her koşumdan önce yeniden
hesaplanır → betik tekrar kesilirse aynı komutla kaldığı yerden sürer (çift koşum üretmez).

  "$PY" scripts/ek_devam_kos.py --kuyruk ek-in32-100n500 [--kuru]
Çıktı: kuyruk/<AD>-devam.jsonl (eksik satırların kaydı; ilk çağrıda yazılır), runs/kuyruklar/<AD>-devam.KUYRUK.done, BILDIRIM.log.
rc: 0 hepsi tamam · 1 bazı koşumlar rc≠0 · 2 art arda 3 başarısız (DUR)
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[0]
SK = Path(os.environ.get("SK", r"E:/yzmakaleuretimskill/.claude/skills/konudan-makale/scripts"))
sys.path.insert(0, str(SK))
import kuyruk as Q  # noqa: E402


def tamamlanan(kok, ad, varyantlar):
    ok = set()
    for d in (Path(kok) / "runs").iterdir():
        if not any(f"_{v}_s" in d.name for v in varyantlar):  # dizin adı <zaman>_<varyant>_s<seed>; USB taramasını daraltır
            continue
        try:
            c = json.loads((d / "config.json").read_text(encoding="utf-8"))
            jd = json.loads((d / ".done").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, NotADirectoryError):
            continue
        if c.get("kuyruk") == ad and jd.get("rc") == 0:
            ok.add((c.get("varyant"), str(c.get("seed"))))
    return ok


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--kok", default=str(WS))
    p.add_argument("--kuyruk", required=True)
    p.add_argument("--kuru", action="store_true")
    a = p.parse_args(argv)
    kok = Path(a.kok)
    y = Q.yollar(kok, a.kuyruk)
    satirlar = Q.oku_kuyruk(y["jsonl"])
    varyantlar = sorted({j["varyant"] for j in satirlar})
    bitti = tamamlanan(kok, a.kuyruk, varyantlar)
    eksik = [j for j in satirlar if (j["varyant"], str(j["seed"])) not in bitti]
    kayit = kok / "kuyruk" / f"{a.kuyruk}-devam.jsonl"
    if not kayit.exists() and eksik:
        kayit.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in eksik), encoding="utf-8")
        print(f"[devam] kayıt → {kayit} sha256 {hashlib.sha256(kayit.read_bytes()).hexdigest()}")
    print(f"[devam] {a.kuyruk}: {len(satirlar)} satır, eksik {len(eksik)}")
    if a.kuru or not eksik:
        return 0
    Q.bildir(kok, f"KUYRUK-BAŞLADI {a.kuyruk}-devam toplam={len(eksik)} pid={os.getpid()} (orijinal ad ile)")
    t0, sonuc, ardisik = time.time(), [], 0
    while True:
        bitti = tamamlanan(kok, a.kuyruk, varyantlar) | {(s["varyant"], s["seed"]) for s in sonuc}
        kalan = [j for j in satirlar if (j["varyant"], str(j["seed"])) not in bitti]
        if not kalan:
            break
        j = kalan[0]
        r = subprocess.run(Q.kosum_komutu(kok, a.kuyruk, j), cwd=str(kok))
        sonuc.append({"varyant": j["varyant"], "seed": str(j["seed"]), "asama": int(j.get("asama", 3)), "rc": r.returncode})
        print(f"[devam] {len(sonuc)}/{len(eksik)} {j['varyant']} s{j['seed']} rc={r.returncode}", flush=True)
        ardisik = ardisik + 1 if r.returncode != 0 else 0
        if ardisik >= 3:
            Q.bildir(kok, f"KUYRUK-DURDU {a.kuyruk}-devam art arda 3 başarısız")
            break
    basarili = sum(1 for s in sonuc if s["rc"] == 0)
    ozet = {"kuyruk": f"{a.kuyruk}-devam", "orijinal_ad": a.kuyruk, "toplam": len(eksik), "koşulan": len(sonuc),
            "basarili": basarili, "basarisiz": len(sonuc) - basarili, "sure_sn": round(time.time() - t0, 1),
            "bitis": Q.simdi(), "sonuclar": sonuc}
    Q.atomik_yaz(kok / "runs" / "kuyruklar" / f"{a.kuyruk}-devam.KUYRUK.done", ozet)
    Q.bildir(kok, f"KUYRUK-BİTTİ {a.kuyruk}-devam basarili={basarili}/{len(eksik)} sure={ozet['sure_sn']}s")
    if ardisik >= 3:
        return 2
    return 0 if basarili == len(eksik) else 1


if __name__ == "__main__":
    sys.exit(main())

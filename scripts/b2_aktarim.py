# -*- coding: utf-8 -*-
"""
b2_aktarim.py — donmuş B2 konfigürasyonunu bir hedef süre bütçesine (ve/veya hedef veriye) TAŞIYAN komut üreticisi.
Şef kararı 2026-10-14 (B2-KURULUM §6-6 / ON-KAYIT §2.3 KARAR b + "B2-aktarım"): arama YOK; yalnız epoch, ORTAK bütçe doldurucuyla
(butce_doldurucu.epoch_doldur, Φ_T) hedef T'yi dolduracak şekilde yeniden hesaplanır; diğer bütün hiperparametreler donmuş konfigle
AYNI. İki kullanım:
  (1) Pareto aktarım noktası: `pareto_pay` çıktısındaki `aktarim` G'leri (pay 0) — CIFAR-100, T = G.
  (2) B2-aktarım (BİRİNCİL kol): hedef veri (tinyimagenet32 / imagenet32_100) + hedefin T'si. "Yalnız çıkış K sınıf": K hyp'te YOK;
      rakip_kos.py veri sözleşmesinden num_classes'ı alır → çıkış katmanı otomatik K sınıf. n_egitim/n_deger hedef veriden
      (butce_doldurucu.VERI_BOYUT; Tiny n_deger=10 000 kalibrasyon kaydı gerekir, yoksa rc=4).
  HEDEF-VAL GİZLİLİĞİ (şef kararı 2026-10-19, ON-KAYIT §1): hedef veride (tinyimagenet32 / imagenet32_100) `--bolum val` rc=2;
  hedefte yalnız K5 testi (`--bolum test --k5-test`).
  K3 kapanış (şef kararı 2026-10-19; rakip/K3-KAL-TESHIS.md): komutlar `--isinma-birak` içerir; kalibrasyon tablosunda
  bellek-uygunluk varsa donmuş (genişlik, batch) HEDEF VERİDE uygun değilse ön-kayıtlı geri çekilme (b2_tpe.etkin_params =
  butce_doldurucu.geri_cekil) uygulanır ve özete `geri_cekilme` olarak yazılır (R/kartlarla aynı kural).

ÇIKTI (yalnız --cikti yoluna; HİÇBİR ŞEY BAŞLATILMAZ, WS/kuyruk/ altına YAZILMAZ — orada ise rc=2):
  <cikti>.jsonl           : kuyruk.py satır biçimi (varyant, seed, etiket, hipotez, ebeveyn, gpu_zorunlu, asama, zaman_siniri_dk, kural, komut)
                            → şef inceleyip uygun görürse kendisi `kuyruk.py ekle` ile (ya da dosyayı kuyruk/ altına kopyalayarak) kuyruğa alır.
  <cikti_dizini>/hyp/<özet>.json : rakip_kos.py --hyp-json override'ı (donmuş hyp + yeni opt.train_epochs)
  <cikti>.ozet.json       : T başına epoch ayrıntısı (doldurucu), konfig özeti, kaynak donmuş dosya + sha256
Varyant adı `B2_akt_<veri>_T<T>_<özet>` → `B2_` öneki: n_dev_say.py bunları N_dev'e SAYMAZ (B2'nin kendi koşumu).

  "$PY" $WS/scripts/b2_aktarim.py --donmus sonuclar/b2/c100_T94/dondurulmus.json --T <G1> [<G2> ...] \
        --kalibrasyon sonuclar/kalibrasyon/butce_kalibrasyon.json --veri cifar100 --seedler 1000 1001 ... \
        --cikti sonuclar/b2/aktarim/c100_G.jsonl [--bolum val] [--kip gercek]
Çıkış kodları: 0 · 2 girdi/ayar hatası · 4 kalibrasyon eksik / bütçe yetersiz (T ≤ t_sabit).
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2_tpe as B  # noqa: E402  (optuna içe aktarır; torch YOK)
import butce_doldurucu as BD  # noqa: E402

WS = B.WS


def _icinde(yol, kok):
    try:
        Path(yol).resolve().relative_to(Path(kok).resolve())
        return True
    except ValueError:
        return False


def _hyp_epoch_haric(h):
    h = copy.deepcopy(h)
    h.get("opt", {}).pop("train_epochs", None)
    return h


N_DEGER_TEST = {"cifar100": 10000, "cifar10": 10000, "tinyimagenet32": 10000, "imagenet32_100": 5000}  # resmî test / val-as-test (ON-KAYIT §1)


def uret(donmus, T_listesi, kalibrasyon, veri, seedler, cikti, kip="gercek", bolum="val", k5_test=False, n_egitim=None,
         n_deger=None, asama=3, zaman_siniri_dk=30, uzerine_yaz=False, ws=WS, py=None):
    """Satırları üretir ve yazar; dönüş özet sözlüğü. Hatalar B.Durdur(rc, neden)."""
    if kip not in ("gercek", "sahte"):
        raise B.Durdur(2, "kip gercek|sahte")
    if veri not in BD.VERI_BOYUT:
        raise B.Durdur(2, f"bilinmeyen veri {veri!r}; seçenekler {sorted(BD.VERI_BOYUT)}")
    if bolum not in ("val", "test"):
        raise B.Durdur(2, "bolum val|test")
    if bolum == "test" and not k5_test:
        raise B.Durdur(2, "--bolum test yalnız K5'te kilit açılınca: --k5-test ile açıkça onayla")
    if bolum == "val" and veri in B.HEDEF_VERI:
        # ON-KAYIT §1 (şef kararı 2026-10-19): B2-aktarım hedefte SIFIR değerlendirme kullanır; hedef val koşumu üretilmez
        raise B.Durdur(2, f"hedef veride ({veri}) --bolum val REDDEDİLİR: hedef doğruluğu yalnız K5 test kilidinde açılır "
                          "(--bolum test --k5-test)")
    if not seedler or len(set(int(s) for s in seedler)) != len(seedler):
        raise B.Durdur(2, "--seedler boş olamaz ve tekrarsız olmalı")
    T_listesi = [float(t) for t in T_listesi]
    if not T_listesi or any(not (math.isfinite(t) and t > 0) for t in T_listesi) or len(set(T_listesi)) != len(T_listesi):
        raise B.Durdur(2, "--T pozitif, sonlu ve tekrarsız olmalı")
    cikti = Path(cikti)
    if cikti.suffix != ".jsonl":
        raise B.Durdur(2, f"--cikti .jsonl olmalı: {cikti}")
    if _icinde(cikti, Path(ws) / "kuyruk"):
        raise B.Durdur(2, f"--cikti WS/kuyruk/ altında olamaz (bu betik kuyruğa YAZMAZ; şef kendisi ekler): {cikti}")
    if cikti.exists() and not uzerine_yaz:
        raise B.Durdur(2, f"--cikti zaten var (--uzerine-yaz ile ezilir): {cikti}")

    params, bilgi = B.ek_baslangic_yukle(donmus, kip)          # 15 UZAY anahtarı, aralık/seçenek; gerçek kipte SAHTE reddi
    j = json.loads(Path(donmus).read_text(encoding="utf-8"))
    tablo = BD.KalibrasyonTablosu.yukle(kalibrasyon)
    if kip == "gercek" and tablo.sahte:
        raise B.Durdur(2, f"kalibrasyon tablosu {tablo.durum}: gerçek kip yalnız OLCULMUS tablo kabul eder")
    varyant_yolu = j.get("varyant_yolu") or B.VARSAYILAN_VARYANT
    if kip == "gercek" and not (Path(ws) / varyant_yolu).is_file():
        raise B.Durdur(2, f"varyant dosyası yok: {Path(ws) / varyant_yolu}")
    ne, nd = BD.VERI_BOYUT[veri]
    if bolum == "test" and n_deger is None:
        # ŞEF KARARI 2026-10-25b (ON-KAYIT §10-25): K5'te Φ_T t_sabit'i DEĞERLENDİRME (test) kümesinin boyutuyla → zamanlanan süre = T
        nd = N_DEGER_TEST[veri]
    ne, nd = int(n_egitim or ne), int(n_deger or nd)
    py = py or sys.executable
    hyp_dir = cikti.parent / "hyp"
    if isinstance(j.get("hyp_json"), dict) and _hyp_epoch_haric(j["hyp_json"]) != _hyp_epoch_haric(B.hyp_kur(params, 0.0)):
        raise B.Durdur(2, f"{donmus}: hyp_json ile params tutarsız (epoch dışındaki alanlar farklı) — donmuş dosya bozuk")
    try:
        params, geri_cekilme = B.etkin_params(tablo, veri, params)
    except BD.UygunlukHatasi as e:
        raise B.Durdur(4, f"veri={veri}: bellek-uygun hücre yok ({e})")
    satirlar, ayrinti = [], []
    for T in T_listesi:
        try:
            ep = BD.epoch_doldur(T, tablo, params["genislik_carpani"], params["batch_size"], params["tta_level"], ne, nd,
                                 params["cutout"], veri=veri if tablo.uygunluk_var else None)
        except BD.KalibrasyonHatasi as e:
            raise B.Durdur(4, f"T={T:g}, veri={veri}: kalibrasyon eksik ({e}) — tabloya bu tasarım noktası ölçülmeli")
        except BD.ButceHatasi as e:
            raise B.Durdur(4, f"T={T:g}: bütçe yetersiz ({e})")
        hyp = B.hyp_kur(params, ep["epoch"])
        ozet = B.konfig_ozeti(hyp, params["norm"], veri, T)
        hyp_yol = hyp_dir / f"{ozet}.json"
        varyant = f"B2_akt_{veri}_T{T:g}_{ozet}"
        etiket = (f"B2-aktarım: donmuş {bilgi.get('kaynak_konfig_ozet')} ({bilgi.get('kaynak_veri')}, T={bilgi.get('kaynak_T')}) "
                  f"→ {veri} T={T:g}s, epoch={ep['epoch']:.4f} (Φ_T doldurucu)" + (" [SAHTE]" if kip == "sahte" else ""))
        for s in seedler:
            komut = [py, str(Path(ws) / "scripts" / "rakip_kos.py"), "--betik", "airbench94", "--varyant", varyant_yolu,
                     "--veri", veri, "--bolum", bolum, "--seed", str(int(s)), "--cihaz", "cuda", "--isinma", "--isinma-epoch",
                     "1", "--isinma-birak", "--norm", params["norm"], "--hyp-json", str(hyp_yol)]
            if bolum == "test":
                # rakip_kos test koşumunda --egitim-kumesi'ni ZORUNLU ister (yoksa rc=2); birincil = split (ON-KAYIT §1, §9)
                komut += ["--egitim-kumesi", "split"]
                if veri in B.HEDEF_VERI:
                    komut += ["--konsol-maske"]      # hedef doğruluğu yalnız metrics.json'da (ON-KAYIT §1, §10-25)
            komut += ["--cikti", "{RUN_DIR}"]
            satirlar.append({"varyant": varyant, "seed": str(int(s)), "etiket": etiket, "hipotez": None, "ebeveyn": None,
                             "gpu_zorunlu": True, "asama": int(asama), "zaman_siniri_dk": float(zaman_siniri_dk),
                             "kural": json.dumps(B.KURAL), "komut": komut})
        ayrinti.append({"T": T, "varyant": varyant, "konfig_ozet": ozet, "hyp_json": str(hyp_yol), "epoch": ep, "hyp": hyp})

    hyp_dir.mkdir(parents=True, exist_ok=True)
    for a in ayrinti:
        B.atomik_json(a["hyp_json"], a["hyp"])
    tmp = cikti.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in satirlar), encoding="utf-8")
    os.replace(tmp, cikti)
    ozet = {"zaman": datetime.now().isoformat(timespec="seconds"), "kip": kip, "veri": veri, "bolum": bolum,
            "n_egitim": ne, "n_deger": nd, "seedler": [int(s) for s in seedler], "satir": len(satirlar),
            "donmus": str(donmus), "donmus_sha256": hashlib.sha256(Path(donmus).read_bytes()).hexdigest(),
            "kaynak": bilgi, "params": params, "geri_cekilme": geri_cekilme, "varyant_yolu": varyant_yolu,
            "kalibrasyon": {"yol": str(kalibrasyon), "durum": tablo.durum, "sha256": tablo.sha256()},
            "noktalar": [{k: v for k, v in a.items() if k != "hyp"} for a in ayrinti], "jsonl": str(cikti),
            "not": "ÜRETİLDİ, BAŞLATILMADI. Kuyruğa alma şefin işidir (kuyruk.py ekle / kuyruk/ altına kopya)."}
    B.atomik_json(cikti.with_suffix(".ozet.json"), ozet)
    return ozet


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--donmus", required=True, help="donmuş B2 konfig (b2_tpe dondurulmus.json)")
    p.add_argument("--T", type=float, nargs="+", required=True, help="hedef süre bütçesi/bütçeleri (sn)")
    p.add_argument("--kalibrasyon", required=True)
    p.add_argument("--veri", required=True, choices=sorted(BD.VERI_BOYUT))
    p.add_argument("--seedler", type=int, nargs="+", required=True)
    p.add_argument("--cikti", required=True, help="üretilecek .jsonl (WS/kuyruk/ DIŞINDA)")
    p.add_argument("--kip", default="gercek", choices=["gercek", "sahte"])
    p.add_argument("--bolum", default="val", choices=["val", "test"])
    p.add_argument("--k5-test", action="store_true", help="--bolum test için açık onay (yalnız K5)")
    p.add_argument("--n-egitim", type=int, default=None)
    p.add_argument("--n-deger", type=int, default=None)
    p.add_argument("--asama", type=int, default=3)
    p.add_argument("--zaman-siniri-dk", type=float, default=30)
    p.add_argument("--uzerine-yaz", action="store_true")
    a = p.parse_args(argv)
    try:
        o = uret(a.donmus, a.T, a.kalibrasyon, a.veri, a.seedler, a.cikti, a.kip, a.bolum, a.k5_test, a.n_egitim, a.n_deger,
                 a.asama, a.zaman_siniri_dk, a.uzerine_yaz)
    except B.Durdur as e:
        print(f"[b2_aktarim] DURDU rc={e.rc}: {e.neden}", file=sys.stderr)
        return e.rc
    print(f"[b2_aktarim] {o['satir']} satır → {o['jsonl']} (BAŞLATILMADI; kuyruğa almak şefin işi)")
    for n in o["noktalar"]:
        print(f"  T={n['T']:g}s  epoch={n['epoch']['epoch']:.4f}  adım={n['epoch']['adim_toplam']}  "
              f"beklenen={n['epoch']['beklenen_sure_sn']:.2f}s  {n['varyant']}")
    if a.kip == "sahte":
        print("  UYARI: SAHTE kip — gerçek koşumda kullanılamaz")
    return 0


if __name__ == "__main__":
    sys.exit(main())

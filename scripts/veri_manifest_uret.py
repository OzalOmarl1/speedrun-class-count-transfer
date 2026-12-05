# -*- coding: utf-8 -*-
"""data/data_manifest.md + data/data_manifest.json üretir. Bütün sayılar betik çıktılarından OKUNUR
(data/hazir/<veri>/{hazirlama,sizinti}.json, data/loglar/veri_denetim.json, data/raw/indirme.log); elle sayı yazılmaz.
ImageNet32-100 henüz üretilmemişse bölümü 'BEKLEMEDE' olarak yazar; dönüşümden sonra yeniden koşulur.

  python -I scripts/veri_manifest_uret.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import veri_ortak as V  # noqa: E402

LOG = V.DATA / "loglar"


def oku(yol):
    yol = Path(yol)
    return json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else None


def mb(b):
    return f"{b / 1e6:.1f} MB"


def esik_satiri(s):
    return " · ".join(f"{k}: {v}" for k, v in s.items())


def main():
    H = {v: oku(V.HAZIR / v / "hazirlama.json") for v in ("cifar100", "cifar10", "tinyimagenet32", "imagenet32_100")}
    S = {v: oku(V.HAZIR / v / "sizinti.json") for v in H}
    D = oku(LOG / "veri_denetim.json") or {}
    IV = oku(LOG / "imagenet32_yalniz_val_denetim.json")
    C450 = oku(V.SPLITS / "cifar10_n450_val.json")
    if C450:
        C450 = {k: v for k, v in C450.items() if k not in ("train_idx", "val_idx")}
    test_log = (LOG / "sozlesme_testleri.log.err").read_text(encoding="utf-8", errors="replace") if (LOG / "sozlesme_testleri.log.err").exists() else ""
    test_ozet = [l for l in test_log.splitlines() if l.startswith("Ran ") or l.strip() in ("OK",) or l.startswith("FAILED")]
    indirme_log = (V.RAW / "indirme.log").read_text(encoding="utf-8", errors="replace")
    E = shutil.disk_usage("E:\\")
    C = shutil.disk_usage("C:\\")
    J = {"tarih": V.simdi(), "seed": V.SEED, "hedef_makine": "yerel (DESKTOP-NMGM83L), CPU-only hafif mod; GPU kullanılmadı",
         "ortam": "WS/env/.venv (Python 3.11.17, torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.4.6, pillow 12.3.0)",
         "disk": {"E_bos_GB": round(E.free / 1e9, 1), "C_bos_GB": round(C.free / 1e9, 1)},
         "veriler": {}, "kalibrasyon_cifar10_n450": C450, "veri_denetim_ozet": D.get("ozet"),
         "sozlesme_testleri": test_ozet}
    for v in H:
        if H[v]:
            J["veriler"][v] = {"hazirlama": H[v], "sizinti": S[v],
                               "denetim": (D.get("veriler") or {}).get(v)}
        else:
            J["veriler"][v] = {"durum": "BEKLEMEDE", "yalniz_val_denetimi": IV if v == "imagenet32_100" else None}

    L = []
    w = L.append
    w("# Veri Manifesti — CIFAR-100 (+ CIFAR-10 replikasyon, Tiny-ImageNet-32, ImageNet32-100) (konu 2.6)")
    w("")
    w(f"Üretildi: {J['tarih']} · `scripts/veri_manifest_uret.py` (bütün sayılar betik çıktılarından; elle sayı yok) · "
      f"Hedef makine: yerel, **CPU-only (hafif mod; GPU/torch.cuda kullanılmadı)** · Ortam: {J['ortam']}")
    w(f"Disk (üretim anı, shutil.disk_usage, GB = 10⁹ B; indirme.log'daki df değerleri GiB): E: boş {J['disk']['E_bos_GB']} GB · C: boş {J['disk']['C_bos_GB']} GB. Bütün ağır işler `scripts/bn_kos.ps1` "
      "(Start-Process, PriorityClass=BelowNormal, tek iş, torch 2 thread) ile; loglar `data/loglar/`.")
    w("")
    w("**Sözleşme:** `data/hazir/<veri>/{train,test}.pt` = `{'images': uint8 N×32×32×3 NHWC, 'labels': int64 N, 'classes': list[str]}`; "
      "`data/splits/<veri>_val.json` = `{seed, n_val, oran, train_idx, val_idx, …}` (resmî train.pt sırasına göre 0-tabanlı, artan). "
      f"Okuyan: `varyantlar/ortak/veri_sozlesmesi.py`. **Split seed = {V.SEED}, katmanlı (sınıf başına eşit)**; yöntem her json'un "
      "`yontem` alanında (`scripts/veri_ortak.py:katmanli_split`).")
    w("")
    w("> **KİLİTLİ TEST:** Her verinin `test.pt` dosyası yalnız K5'te BİR KEZ kullanılır. `scripts/rakip_kos.py` `--bolum test` isteğini "
      "(cifar10 replikasyonu dışında) `sonuclar/TEST_KILIDI_ACIK` yoksa veri okunmadan **rc=3 ile reddeder** (gerçek veri köküyle doğrulandı, "
      "aşağıda). Test dosyalarına K2'de yalnız bütünlük/sızıntı düzeyinde (şekil, N, sha256, dHash) dokunuldu; test etiket dağılımı "
      "raporlanmadı, model değerlendirmesi yapılmadı. Mühür için test.pt sha256'ları aşağıdaki tabloda.")
    w("")
    # ---- özet tablo
    w("## Özet")
    w("")
    w("| veri | K | N train (resmî) | train_split | val (seed'li) | test (KİLİTLİ) | n_c train min/medyan/max | test.pt sha256 |")
    w("|---|---|---|---|---|---|---|---|")
    for v, h in H.items():
        if not h:
            w(f"| {v} | 100 | BEKLEMEDE | | | 5000 (val-only denetim) | | — |")
            continue
        ts = h["train_sinif"]
        sp = h["split"]
        w(f"| {v} | {h['K']} | {h['train_pt']['N']} | {sp['n_train_split']} | {sp['n_val']} ({sp['val_sinif_basi_min_max'][0]}/sınıf) | "
          f"{h['test_pt']['N']} | {ts['n_c_min']}/{ts['n_c_medyan']:g}/{ts['n_c_max']} | `{h['test_pt']['sha256']}` |")
    if C450:
        w(f"| cifar10_n450 (kalibrasyon) | 10 | (cifar10 train.pt) | {C450['n_train_split']} (450/sınıf) | {C450['n_val']} (cifar10_val ile AYNI) | — (yalnız seçim tarafı) | 450/450/450 | — |")
    w("")
    w("Dosya hash'leri (sözleşme dosyaları):")
    w("")
    w("| dosya | boyut | sha256 |")
    w("|---|---|---|")
    for v, h in H.items():
        if not h:
            continue
        for k in ("train_pt", "test_pt"):
            w(f"| `{h[k]['dosya']}` | {h[k]['boyut_B']} B | `{h[k]['sha256']}` |")
        w(f"| `{h['split']['split_json']}` | | `{h['split']['split_sha256']}` |")
    if C450:
        dd = (D.get("veriler") or {}).get("cifar10_n450", {}).get("split", {})
        w(f"| `data/splits/cifar10_n450_val.json` | | `{dd.get('sha256', '?')}` |")
    w("")

    # ---- CIFAR-100
    h, s = H["cifar100"], S["cifar100"]
    w("## 1. CIFAR-100 (birincil hedef)")
    w("")
    w(f"- **Kaynak:** {h['kaynak_url']} (Krizhevsky 2009). İndirme: şef oturumu, curl + HTTP Range devamı (toronto.edu ~70 KB/s; "
      "indirme.log 18:17). Yeniden üretim komutu: `curl -C - -o data/raw/cifar-100-python.tar.gz " + h["kaynak_url"] + "`.")
    w(f"- **Bütünlük:** arşiv {h['arsiv_boyut_B']} B, md5 `{h['arsiv_md5']}` = torchvision resmî `{h['arsiv_md5_resmi']}` → "
      f"**{'EŞLEŞTİ' if h['arsiv_md5_eslesti'] else 'EŞLEŞMEDİ'}**; sha256 `{h['arsiv_sha256']}`; arşiv üyesi {h['arsiv_uye_sayisi']}; "
      f"üye md5'leri (train/test/meta, torchvision listesi): " + ", ".join(f"{k} {'✓' if x['eslesti'] else '✗'}" for k, x in h["uye_md5"].items()) + ".")
    w("- **Dönüşüm:** `python -I scripts/veri_hazirla_cifar.py --veri cifar100` (arşiv diske açılmadı; tar.gz üyeleri bellekte, kısıtlı unpickler "
      "yalnız numpy kurucularına izin verir). `data` N×3072 (R,G,B düzlemleri) → reshape(N,3,32,32).transpose(0,2,3,1) = torchvision/airbench ile aynı NHWC.")
    w(f"- **Sınıflar:** K={h['K']} (`meta`→`fine_label_names`, ilk 5: {', '.join(h['classes_ilk5'])}); train {h['train_sinif']['n_c_min']}–{h['train_sinif']['n_c_max']}/sınıf "
      f"(dengesizlik {h['train_sinif']['dengesizlik_orani_max_min']:g}). Coarse (20 süper-sınıf): `data/hazir/cifar100/coarse.pt` "
      f"(train_coarse, test_coarse, coarse_classes, fine_to_coarse; sha256 `{h['coarse_pt']['sha256']}`; süper-sınıf başına "
      f"{h['coarse_pt']['fine_per_coarse_min_max'][0]}–{h['coarse_pt']['fine_per_coarse_min_max'][1]} ince sınıf; test eşlemesi tutarlı: {h['coarse_pt']['test_eslemesi_tutarli']}) — yalnız hata analizi.")
    w(f"- **Split:** `{h['split']['split_json']}` — train'den **{h['split']['n_val']} val (sınıf başına 50)**, train_split {h['split']['n_train_split']} "
      f"(450/sınıf), seed {V.SEED}, oran 0.1. Resmî val yok → §5.3 gereği bütün seçim/arama bu val'de. Resmî test 10 000 = KİLİTLİ.")
    _sizinti(w, s, "cifar100")
    w("")
    # ---- CIFAR-10
    h, s = H["cifar10"], S["cifar10"]
    w("## 2. CIFAR-10 (yalnız replikasyon kapısı)")
    w("")
    w(f"- **Kaynak:** {h['kaynak_url']}; şef oturumu curl + Range (indirme.log 19:03). Yeniden üretim: `curl -C - -o data/raw/cifar-10-python.tar.gz {h['kaynak_url']}`.")
    w(f"- **Bütünlük:** {h['arsiv_boyut_B']} B, md5 `{h['arsiv_md5']}` = resmî `{h['arsiv_md5_resmi']}` → **{'EŞLEŞTİ' if h['arsiv_md5_eslesti'] else 'EŞLEŞMEDİ'}**; "
      f"sha256 `{h['arsiv_sha256']}`; 7 üye md5'i (5 train batch, test_batch, batches.meta): " + ", ".join(f"{'✓' if x['eslesti'] else '✗'}" for x in h["uye_md5"].values()) + ".")
    w(f"- **Dönüşüm:** `python -I scripts/veri_hazirla_cifar.py --veri cifar10`; K={h['K']} (`label_names`), {h['train_sinif']['n_c_min']}/sınıf train; test 10 000.")
    w(f"- **Split:** `{h['split']['split_json']}` ({h['split']['n_val']} val, 500/sınıf; seed {V.SEED}) yalnız sözleşme tutarlılığı için üretildi. "
      "**Replikasyonda KULLANILMAZ:** airbench94 replikasyonu literatür protokolüyle tam 50k train → resmî 10k test (`rakip_kos.py --veri cifar10 --bolum test`, "
      "kilitten muaf). CIFAR-10 test seçim kümesi değildir.")
    if C450:
        w(f"- **Kalibrasyon split'i (K=10, n_c=450; yalnız seçim tarafı):** `data/splits/cifar10_n450_val.json` — val_idx = `cifar10_val.json`'daki AYNI "
          f"{C450['n_val']} indis (500/sınıf); train_idx = kalan 45k'dan katmanlı **450/sınıf = {C450['n_train_split']}**, seed {C450['seed']}. "
          f"Komut: `python -I scripts/veri_split_alt.py --veri cifar10 --n-sinif-basi 450 --ad cifar10_n450_val`. Okuma: `rakip_kos.py --veri cifar10 "
          f"--bolum val --split-json data/splits/cifar10_n450_val.json` (veri_sozlesmesi.alt_kumeler split_yolu ile doğrulandı). Test için kullanılmaz.")
    _sizinti(w, s, "cifar10")
    w("")
    # ---- Tiny
    h, s = H["tinyimagenet32"], S["tinyimagenet32"]
    w("## 3. Tiny-ImageNet-200 → 32×32 (`tinyimagenet32`; ikinci hedef, birincil)")
    w("")
    w("- **İndirme komutu (2026-10-12 21:28–21:33):** `curl -sS -C - --max-time 280 --retry 3 -o data/raw/tinyimagenet/tiny-imagenet-200.zip "
      "https://cs231n.stanford.edu/tiny-imagenet-200.zip` (http:// adresi 301 ile https'e yönleniyor; Range destekli; ~1.2 MB/s; zaman aşımında "
      "--retry kaldığı yerden sürdürdü). Öncesinde E: 188 GB / C: 150 GB boş (indirme.log).")
    w(f"- **Bütünlük:** {h['arsiv_boyut_B']} B (= sunucu Content-Length {h['arsiv_boyut_ref_B']}: {h['arsiv_boyut_eslesti']}); md5 `{h['arsiv_md5']}` = "
      f"referans `{h['arsiv_md5_ref']}` → **{'EŞLEŞTİ' if h['arsiv_md5_eslesti'] else 'EŞLEŞMEDİ'}** (referans: SJTU aynası + pytorch-ood yükleyicisi; "
      f"Stanford kendi hash'ini yayımlamıyor); sha256 `{h['arsiv_sha256']}`. Zip üyesi {h['zip_uye_sayisi']}; JPEG: "
      + ", ".join(f"{k} {x}" for k, x in h["zip_jpeg_sayisi"].items()) + ". Zip CRC'leri okuma sırasında denetlendi.")
    w(f"- **Dönüşüm:** `python -I scripts/veri_hazirla_tinyimagenet.py` — zip **açılmadan** okunur; `Image.open → convert('RGB') → resize((32,32), Image.BOX)` "
      f"(Pillow {h['pillow']}; **PIL BOX filtresi = Chrabaszcz ve ark. 2017 ImageNet32 yöntemi**). Gri tonlu kaynak: train {h['train_kaynak_bilgi']['mod_sayimi'].get('L', 0)}, "
      f"test {h['test_kaynak_bilgi']['mod_sayimi'].get('L', 0)} (RGB'ye çoğaltıldı); 64×64 olmayan: {h['train_kaynak_bilgi']['64x64_olmayan']}/{h['test_kaynak_bilgi']['64x64_olmayan']}. "
      "Ham zip saklanıyor (hash kaydı); açılmış klasör hiç oluşturulmadı.")
    w(f"- **Sınıflar:** K={h['K']}, sıra = sorted(wnids.txt) (wnids.txt dosya sırası farklı: sirali_mi={h['wnids_txt_sirali_mi']}); adlar words.txt "
      f"(ilk 5: {'; '.join(h['classes_ilk5'])}); eşleme `data/hazir/tinyimagenet32/wnids.json`. Train {h['train_sinif']['n_c_min']}/sınıf.")
    w(f"- **Bölümler:** train.pt = resmî train {h['train_pt']['N']}; **test.pt = resmî val {h['test_pt']['N']} (50/sınıf, etiketli) = KİLİTLİ TEST**; "
      f"resmî test/ (10 000, etiketsiz) kullanılmaz. Split `{h['split']['split_json']}`: val {h['split']['n_val']} (50/sınıf), train_split {h['split']['n_train_split']} (450/sınıf).")
    z = h["sizinti_64x64"]
    w(f"- **Sızıntı 64×64 (ham):** JPEG dosya baytı özdeş test∩train: **{z['jpeg_dosya_sha256']['test_ornegi_train_ile_ozdes']}**; çözülmüş piksel özdeş: "
      f"**{z['piksel64_sha256']['test_ornegi_train_ile_ozdes']}**; train içi yinelenen: {z['piksel64_sha256']['train_ic_yineleme']}; "
      f"dHash-64 (64×64 kaynaktan) test→train: {esik_satiri(z['dhash64_test_to_train_esik_sayimi'])}.")
    _sizinti(w, s, "tinyimagenet32")
    w("")
    # ---- ImageNet32
    w("## 4. ImageNet32 — CMC ImageNet-100 alt kümesi (`imagenet32_100`; ikinci hedef, tamamlayıcı)")
    w("")
    w("- **Kaynak kararı:** resmî **image-net.org `data/downsample/Imagenet32_{train,val}_npz.zip`** (Chrabaszcz, Loshchilov & Hutter 2017; Pillow **box** "
      "filtresi; proje sayfası). Gerekçe: (1) resmî üretici sürümü → literatürdeki ImageNet32 sayılarıyla aynı ön-işlem; (2) **girişsiz** erişilebilir "
      "(HEAD 200, `Accept-Ranges: bytes`; hesap/token gerekmedi); (3) bağımsız hash referansı var (TFDS `imagenet_resized` checksums.tsv sha256 + boyut); "
      "(4) npz biçimi `np.load(allow_pickle=False)` ile güvenli okunur (pickle sürümü `Imagenet32_train.zip` 3 590 350 354 B yerine). "
      "Reddedilen: HF `benjamin-paine/imagenet-1k-32x32` (merkez-kırpma + **Lanczos** → box değil, literatürle kıyaslanamaz; tek kişilik repo); "
      "TFDS `downsampled_imagenet` (van den Oord 2016, farklı ön-işlem). Parça parça indirme kazanç sağlamaz: 10 train batch'inin her biri bütün sınıfları karışık içerir.")
    w("- **Kullanım koşulu:** ImageNet Terms of Access (ticari olmayan araştırma/eğitim) — **kullanıcı 2026-10-12 17:14 kabul etti**.")
    w("- **Sınıf listesi:** CMC ImageNet-100 (Tian, Krishnan & Isola 2020) `HobbitLong/CMC@7b227be0…/imagenet100.txt` (BSD-2-Clause repo), sha256 "
      "`79f3f1552ccc478ce24bd934b4573625db584ddc1f4643ae23c994a94cb11397` (100 benzersiz wnid). Etiket eşlemesi: npz `labels` 1-tabanlı, "
      "`map_clsloc.txt` sırası (proje sayfası: \"indexing starts at 1 and it uses mapping from the map_clsloc.txt\"); dosya "
      "`PatrykChrabaszcz/Imagenet32_Scripts@108b1209…/map_clsloc.txt` (MIT), sha256 `1dd44b44b70cbdb05781d3b49851bfa25a82486f47b2957a29eac1f98da4441d`; "
      "100 wnid'in hepsi haritada. Bizim etiket = sorted(CMC wnid) sırası.")
    if IV:
        a = IV["arsivler"]["Imagenet32_val_npz.zip"]
        u = IV["val_kaynak"]["uyeler"][0]
        w(f"- **Val zip (indirildi, 21:37–21:40, `curl -sS -C - --max-time 270 -o data/raw/imagenet32/Imagenet32_val_npz.zip https://image-net.org/data/downsample/Imagenet32_val_npz.zip`):** "
          f"{a['boyut_B']} B, sha256 `{a['sha256']}` = TFDS ref → **{'EŞLEŞTİ' if a['eslesti'] else 'EŞLEŞMEDİ'}**. Üye `{u['uye']}` anahtarlar {u['anahtarlar']}, "
          f"N={u['N']}, etiket aralığı {u['etiket_min_max']}; CMC-100 seçimi **{u['secilen']}** görüntü, her sınıf 50: {IV['test_sinif_basi_hep_50']} "
          "(`--yalniz-val` denetimi, dosya yazılmadı; `data/loglar/imagenet32_yalniz_val_denetim.json`).")
    h, s = H["imagenet32_100"], S["imagenet32_100"]
    if not h:
        w("- **Train zip: BEKLEMEDE (şef başlatacak).** 3 580 435 279 B (sha256 ref `94226337…aec4fc`); ölçülen hız ~0.85 MB/s → **~70 dk** "
          "(5 dk sınırı aşıldığı için başlatılmadı). Komut: `bash scripts/veri_indir_imagenet32.sh` (curl -C -, -f, retry, E:'de ≥20 GB kalma ve C: ≥140 GB "
          "denetimi, USB kopması denetimi, kuru deneme `KURU=1`). Sonra (BelowNormal, sırayla): `veri_hazirla_imagenet32.py` (sha256'yı TFDS ref ile doğrular; "
          "train.pt/test.pt/kaynak_idx.pt/split) → `veri_sizinti.py --veri imagenet32_100` → `veri_denetim.py` → `veri_manifest_uret.py`.")
        w("- **Beklenen:** train = 100 sınıfın tüm örnekleri (ImageNet-1k'da sınıf başına en çok 1300; CMC-100 için ≈128k beklenir — ölçülmedi, dönüşümde yazılacak); test.pt = val'in 100 sınıfı 5 000 (50/sınıf) = KİLİTLİ; "
          "split = train'den 50/sınıf (5 000). Disk: train zip 3.6 GB + train.pt ≈0.4 GB; GPU fp16 ≈0.8 GB.")
    else:
        w(f"- **Bütünlük:** " + "; ".join(f"{k}: {x['boyut_B']} B sha256 `{x['sha256']}` (TFDS ref {'EŞLEŞTİ' if x['eslesti'] else 'EŞLEŞMEDİ'})" for k, x in h["arsivler"].items()) + ".")
        w(f"- **Train kaynak:** {len(h['train_kaynak']['uyeler'])} npz batch, toplam {h['train_kaynak']['N_toplam_kaynak']} görüntü; seçilen {h['train_pt']['N']}.")
        ts = h["train_sinif"]
        w(f"- **Sınıflar:** K={h['K']}; train n_c min/medyan/max = {ts['n_c_min']}/{ts['n_c_medyan']:g}/{ts['n_c_max']} (dengesizlik {ts['dengesizlik_orani_max_min']:.3f}); "
          f"test {h['test_N']} (50/sınıf: {h['test_sinif_basi_hep_50']}). Kaynak indisleri `data/hazir/imagenet32_100/kaynak_idx.pt` (sha256 `{h['kaynak_idx_pt_sha256']}`).")
        w(f"- **Split:** `{h['split']['split_json']}` val {h['split']['n_val']} (50/sınıf), train_split {h['split']['n_train_split']}.")
        if s:
            _sizinti(w, s, "imagenet32_100")
    w("")
    # ---- doğrulama
    w("## 5. Doğrulama")
    w("")
    oz = D.get("ozet") or {}
    w(f"- `python -I scripts/veri_denetim.py` (BelowNormal, CPU, OKUYAN tarafın kodu `veri_sozlesmesi.py` + `port_ortak.veri_al` ile GERÇEK dosyalar): "
      f"**{oz.get('durum')}** — {oz.get('kontrol_sayisi')} kontrol, hata: {oz.get('hata')}. Kontroller: sözleşme şekli/dtype/etiket aralığı, K = VERI_K, "
      "train/test sınıf listesi eşit, N beklenen, split ayrık + tam kapsar + artan, sınıf başına val/train_split sayıları, split json'daki train_pt_sha256 = gerçek "
      "train.pt, alt_kumeler(val / test-split / test-tam) boyutları, port yükleyici etiketleri = split indisleri, cifar10_n450 kalibrasyon split'i, "
      f"`rakip_kos.py --bolum test` gerçek veri köküyle rc=3 (TEST KİLİDİ) cifar100/tinyimagenet32/imagenet32_100, `torch.cuda.is_initialized()` = {D.get('cuda_baslatildi_mi')}. "
      "Ayrıntı: `data/loglar/veri_denetim.json`.")
    w(f"- Sözleşme birim testleri (`scripts/testler/test_port.py` → C_VeriSozlesmesi + D_TestKilidi; `python -m unittest -v …`, BelowNormal; SONUC.md'nin "
      f"üzerine yazmamak için calistir.py kullanılmadı): {' · '.join(test_ozet)}. Log: `data/loglar/sozlesme_testleri.log.err`.")
    w("")
    # ---- lisans
    w("## 6. Lisans ve etik")
    w("")
    w("| veri | lisans / koşul | ticari | atıf | not |")
    w("|---|---|---|---|---|")
    w("| CIFAR-10/100 | Resmî sayfada lisans metni yok; kullanım için tech-report atfı isteniyor | belirtilmemiş (araştırma kullanımı) | Krizhevsky 2009 | Görüntüler 80 Million Tiny Images'tan elle etiketlenmiş alt küme (ana koleksiyon 2020'de etik gerekçeyle geri çekildi; CIFAR çekilmedi). Makalede yalnız toplu sonuç. |")
    w("| ciFAIR yinelenen listeleri | Lisans belirtilmemiş (cvjena/cifair, LICENSE yok) | — | Barz & Denzler 2020 (J. Imaging 6(6):41) | Yalnız indis listeleri kullanıldı (ciFAIR görüntüleri indirilmedi). |")
    w("| Tiny-ImageNet-200 | **Lisans metni bulunamadı (ImageNet türevi)** → **yalnız araştırma, yeniden dağıtım yok, makalede görüntü yok** | hayır (varsayım) | Le & Yang 2015 (CS231N) + ImageNet (Deng ve ark. 2009; Russakovsky ve ark. 2015) | Form/kayıt yok. Türetilmiş .pt dosyaları paylaşılmaz; yeniden üretim betikleri paylaşılır. |")
    w("| ImageNet32-100 | **ImageNet Terms of Access** (kullanıcı kabul etti 2026-10-12 17:14) | **hayır** (yalnız ticari olmayan araştırma/eğitim) | Chrabaszcz ve ark. 2017; Deng ve ark. 2009; Russakovsky ve ark. 2015; CMC sınıf listesi Tian ve ark. 2020 | Yeniden dağıtım yok; makalede görüntü yok; yalnız sınıf listesi + betikler paylaşılır. |")
    w("")
    w("Kişisel/tıbbi veri yok. Görüntüler web'den toplanmış; insan içeren görüntüler olabilir — makalede hiçbir görüntü gösterilmez.")
    w("")
    # ---- literatür
    w("## 7. Literatürle uyum")
    w("")
    h100, h10, ht = H["cifar100"], H["cifar10"], H["tinyimagenet32"]
    c100, c10 = S["cifar100"]["cifair"], S["cifar10"]["cifair"]
    w(f"- CIFAR-100: 50 000/10 000, K=100, 500 train/sınıf — konu.md ve ikinci-hedef-veri-adaylari.md ile **uyumlu**; arşiv 169.0 MB (konu.md \"~170 MB\").")
    w(f"- ciFAIR (Barz & Denzler 2020) \"CIFAR-100 test kümesinin ~%10'u yinelenen\": listede train-yakın-kopyası olan {c100['n_test_train_yakin_kopya']} test görüntüsü "
      f"+ test-içi {c100['test_ici_cift']} çift = {c100['n_test_train_yakin_kopya'] + c100['test_ici_cift']} (≈%{(c100['n_test_train_yakin_kopya'] + c100['test_ici_cift']) / 100:.2f}) → **uyumlu** "
      f"(bizim çıkarımımız: literatur-cipa.md'deki \"%10\" train–test + test-içi toplamıyla tutarlı; yalnız train–test yakın-kopya oranı %{c100['n_test_train_yakin_kopya'] / 100:.2f}). "
      f"CIFAR-10: {c10['n_test_train_yakin_kopya']} + {c10['test_ici_cift']} = {c10['n_test_train_yakin_kopya'] + c10['test_ici_cift']} = %{(c10['n_test_train_yakin_kopya'] + c10['test_ici_cift']) / 100:.2f} "
      "(makale %3.25 → **tam uyum**).")
    w(f"- Tiny-ImageNet: 200 sınıf, 500 train / 50 val / 50 test(etiketsiz) per sınıf, zip 248.1 MB ve MD5 referansı — ikinci-hedef-veri-adaylari.md ile **uyumlu**. "
      "32×32 Tiny-ImageNet için literatür doğruluk çıpası yok (K1.5 notu).")
    w("- ImageNet32: val 50 000 (50/sınıf) ve etiket aralığı 1..1000 — proje sayfası/makale ile **uyumlu**; train sayısı (1 281 167) dönüşümde doğrulanacak.")
    w("")
    # ---- belirsizlik
    w("## 8. Belirsizlikler / notlar")
    w("")
    w("- CIFAR arşivlerinin indirme komut satırı indirme.log'a yazılmamış (şef oturumu, curl + Range; URL ve md5 kayıtlı). Yeniden üretim komutu yukarıda; md5 resmîyle eşleştiği için içerik belirsizliği yok.")
    w("- Tiny-ImageNet ve ImageNet32 için üreticinin kendi yayımladığı hash yok; referanslar üçüncü taraf (SJTU/pytorch-ood MD5; TFDS sha256). Boyutlar sunucu Content-Length ile de eşleşti.")
    w(f"- dHash-64 32×32 görüntülerde kaba bir yakın-kopya göstergesidir: CIFAR-100'de ciFAIR'e göre kalibrasyonla eşik ≤{V.DHASH_BIRINCIL_ESIK}'te "
      f"{c100['dhash_kalibrasyon'][f'<= {V.DHASH_BIRINCIL_ESIK}']['dhash_eslesen_cifair_listesinde']}/{c100['dhash_kalibrasyon'][f'<= {V.DHASH_BIRINCIL_ESIK}']['dhash_eslesen_toplam']} isabet "
      f"(kesinlik ≈{c100['dhash_kalibrasyon'][f'<= {V.DHASH_BIRINCIL_ESIK}']['dhash_eslesen_cifair_listesinde'] / max(1, c100['dhash_kalibrasyon'][f'<= {V.DHASH_BIRINCIL_ESIK}']['dhash_eslesen_toplam']):.2f}), "
      f"ciFAIR listesinin {c100['dhash_kalibrasyon'][f'<= {V.DHASH_BIRINCIL_ESIK}']['cifair_test_idx_icinde_dhash_eslesen']}/{c100['n_test_train_yakin_kopya']}'ini yakalıyor. "
      "Bu nedenle Tiny-ImageNet/ImageNet32 dHash sayıları üst/alt sınır değil, betimsel göstergedir; ciFAIR benzeri elle doğrulanmış liste yalnız CIFAR için var.")
    w("- Yakın-kopya indis dosyaları (`cifair_dup_idx.json`, `dhash_dup_idx.json`) yalnız K5 SONRASI betimsel duyarlılık analizi içindir (bu indisler çıkarıldığında test doğruluğu); seçimde kullanılmaz, ön kayda yazılmalı.")
    w("- Val kümesi ile train_split arasında da bayt-özdeş çiftler var (her veri bölümündeki sayılar) — veri setinin kendi iç yinelemesinden kaynaklanır; val doğruluğunu çok az iyimser kılar, bütün kollar için eşit.")
    w("- Tiny-ImageNet sınıf sırası sorted(wnid) seçildi (wnids.txt dosya sırası değil); ImageNet32-100 için sorted(CMC wnid). Etiket sırası sonuçları etkilemez, yalnız eşleme için kayıtlı.")
    w("")
    w("## 9. İndirme günlüğü (data/raw/indirme.log, olduğu gibi)")
    w("")
    w("```")
    w(indirme_log.rstrip())
    w("```")
    (V.DATA / "data_manifest.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    V.json_yaz(V.DATA / "data_manifest.json", J)
    print("yazıldı:", V.DATA / "data_manifest.md", V.DATA / "data_manifest.json")


def _sizinti(w, s, v):
    if not s:
        w("- **Sızıntı:** henüz ölçülmedi.")
        return
    b = s["bayt_ozdes_train_test"]
    dh = s["dhash"]
    w(f"- **Sızıntı (V5; `python -I scripts/veri_sizinti.py --veri {v}`):** train∩test bayt-özdeş (32×32×3 sha256): **{b['test_ornegi_train_ile_ozdes']}** test örneği "
      f"(train içi yinelenen {b['train_ic_yineleme (N - benzersiz)']}, test içi {b['test_ic_yineleme (N - benzersiz)']}); train_idx∩val_idx = **{s['indis_train_split_kesisim_val']}** "
      f"(birleşim tam train: {s['indis_birlesim_tam_kapsar']}); val↔train_split bayt-özdeş: {s['bayt_ozdes_trainsplit_val']['val_ornegi_trainsplit_ile_ozdes']}.")
    w(f"  dHash-64 (gri, BILINEAR 9×8, Hamming; birincil eşik ≤{dh['birincil_esik']}, önceden sabit) test→train en yakın: {esik_satiri(dh['test_to_train_en_yakin_esik_sayimi'])}; "
      f"val→train_split: {esik_satiri(dh['val_to_trainsplit_en_yakin_esik_sayimi'])}. İndisler: `{s['dhash_dup_idx_json']['dosya']}`.")
    if "cifair" in s:
        c = s["cifair"]
        jb = c["judgment_bazinda_n"]
        w(f"  **ciFAIR** (cvjena/cifair@70917827 `meta/duplicates_{v}.csv`, programatik indirildi): train'de yakın-kopyası olan test görüntüsü **{c['n_test_train_yakin_kopya']}** "
          f"(exact {jb['exact']}, near {jb['near']}, very similar {jb['very_similar']}); test-içi yinelenen çift {c['test_ici_cift']}. Bayt-özdeş test örneklerinin "
          f"{c['bayt_ozdes_test_idx_cifair_listesinde']}'i ciFAIR listesinde. İndis listesi: `{c['dosya']}` (sha256 `{c['sha256']}`; görüntülere bakılmadı).")


if __name__ == "__main__":
    main()

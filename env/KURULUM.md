# Ortam Kurulumu — 2.6 (yerel, hedef A: RTX 4050 Laptop 6 GB)

Bütün yollar E: altında (USB exFAT; link yok). Önce ortam değişkenleri:
- PowerShell: `. E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f\env\env.ps1`
- Git Bash: `source /e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f/env/env.sh`

## Sıfırdan kurulum (kopyala-çalıştır, Git Bash)
```bash
source .../env/env.sh                       # UV_CACHE_DIR, UV_PYTHON_INSTALL_DIR, UV_LINK_MODE=copy, TEMP ... → E:
uv python install 3.11                      # → E:\yzmakaleuretimskill\.cache\uv-python (minor-link hatası exFAT'te zararsız)
uv venv env/.venv -p "$PY0"                 # CPython 3.11.17
uv pip install --python "$PY" torch==2.11.0+cu128 torchvision==0.26.0+cu128 numpy==2.4.6 \
   --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip freeze --python "$PY" > env/requirements.lock
```
Kurulum 2026-10-12 16:52–17:27 (BelowNormal öncelik; log `env/torch_kurulum*.log`). Sürüm denetimi (CUDA ÇAĞRISI YOK — hafif mod):
`2.11.0+cu128 0.26.0+cu128 2.4.6 12.8` (torch, torchvision, numpy, torch.version.cuda).
Seçim gerekçesi: aynı makinede Proje 2.5 bu sürümle `torch.cuda.is_available()=True` doğruladı (RTX 4050, sürücü 617.42).

## Açık maddeler (K3 kapısında, GPU serbest kalınca)
- [x] `torch.cuda.is_available()` = True ve cihaz adı buraya yapıştırılacak (hafif modda YASAK; K3 ilk adımı).
      2026-10-18 18:42 (K3 §0.4): `2.11.0+cu128 True NVIDIA GeForce RTX 4050 Laptop GPU 12.8 91900` (torch, cuda, cihaz, CUDA, cuDNN).
- [ ] torch.compile yolu: `triton-windows<3.7` (torch 2.11 eşi; RTX 4050 = Ada sm89 destekli). Kurulamaz/çalışmazsa bütün kollar compile'sız
      (`legacy/airbench94.py` tabanı). Karar ve süre etkisi burada belgelenir. Bütün kollar aynı compile ayarıyla koşar.
- [x] USB (exFAT) okuma hızı ölçümü; veri GPU'ya önceden yüklendiği için eğitim döngüsünü etkilemesi beklenmez — yine de ölçülüp yazılır.
      2026-10-18 18:42 (K3 §0.5): cifar100/train.pt 147 MB / 0.63 s = 234 MB/s. Koşum başına bir kez ~0.6 s yükleme; CUDA-event eğitim
      süresi bunu kapsamaz → darboğaz DEĞİL (kullanıcı bildirimi gerekmez).
- [ ] H05 varyantı head_lr_mult=1.0 → ebeveynle GPU'da (`foreach` SGD yolu, ayrı param grubu) bit-bit aynı mı: K3 duman testinde 1 seed, 1 epoch karşılaştırması. Aynı değilse fark büyüklüğü belgelenir ve H05 kontrolü "m=1 varyant koşumu" olur (ebeveyn değil).

## Ek kurulum — Optuna (B2 TPE sürücüsü; 2026-10-13, rakip-kurucu B2, hafif mod, GPU'suz)
```bash
source .../env/env.sh
uv pip install --python "$PY" optuna==4.9.0        # + alembic 1.20.0, colorama 0.4.6, colorlog 6.12.0, mako 1.4.3,
                                                   #   packaging 26.3, pyyaml 6.0.3, sqlalchemy 2.1.4, tqdm 4.70.1
uv pip freeze --python "$PY" > env/requirements.lock
```
Sürüm gerekçesi: 4.9.0 = 4.x hattının son kararlı sürümü (2026-06-01); 5.0.0 (2026-09-07) bir aylık ana sürüm → B2 sürücüsünün
determinizm/durdur-devam testleri 4.9.0'a karşı yazıldı (`scripts/testler/test_b2_istat.py`). scipy KURULMADI: t/Wilcoxon/bootstrap
`scripts/istatistik.py`'de numpy ile (düzenli tamamlanmamış beta, kesin Wilcoxon dağılımı); elle hesaplanmış değerlerle sınandı.

## Ek kurulum — triton-windows (torch.compile yolu; 2026-10-14, rakip-kurucu, hafif mod, GPU'suz)
```bash
source .../env/env.sh                              # UV_CACHE_DIR, UV_LINK_MODE=copy, TEMP → E:
uv pip install --python "$PY" "triton-windows<3.7" # → triton-windows==3.6.0.post26 (45 MiB, 1 dk 20 sn indirme)
uv pip freeze --python "$PY" > env/requirements.lock   # eski hâl: env/requirements.lock.triton_oncesi.bak (tek fark: +triton-windows)
```
Sürüm uyumu: torch 2.11.0 PyPI meta verisi `triton==3.6.0; platform_system == "Linux"` pinler → Windows eşi 3.6.x (`<3.7`; PyPI'daki 3.7.x/3.8.x
torch 2.11'in pin'i DEĞİL). Doğrulama (YALNIZ import, CUDA_VISIBLE_DEVICES="" — CUDA çağrısı yok): `triton 3.6.0`, `torch.utils._triton.
has_triton_package()=True`, `get_triton_version()=(3, 6)`, `torch.cuda.is_initialized()=False`. TinyCC ve CUDA 12.8 araç zinciri
tekerlekte gömülü (MSVC/CUDA toolkit gerekmez; vcredist gerekir). C:'ye yazım YOK (uv önbelleği/TEMP E:; kurulum penceresinde C:\Users\..\
.triton oluşmadı; Temp'teki yeni dosyalar başka uygulamalara ait — JPEG ve P25 izleyici ofseti).
Önbellek yönlendirme (env.sh/env.ps1'e eklendi; yedek `*.triton_oncesi.bak`): `TORCHINDUCTOR_CACHE_DIR=E:\yzmakaleuretimskill\.cache\inductor`
(orkestrasyon KARAR compile), `TRITON_CACHE_DIR=E:\yzmakaleuretimskill\.cache\triton`, `TRITON_HOME=E:\yzmakaleuretimskill\.cache\triton_home`
(aksi hâlde triton ~/.triton = C:'ye yazar). Derleme KARARI henüz yok: K3'te `k3-derle` kuyruğu + `rakip/K3-RUNBOOK.md` §1 ölçütü.

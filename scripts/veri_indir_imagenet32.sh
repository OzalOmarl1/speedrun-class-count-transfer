#!/usr/bin/env bash
# veri_indir_imagenet32.sh — ImageNet32 (resmî image-net.org npz, box) indirmesi: kaldığı yerden devam (curl -C -),
# sırayla tek dosya, E:/C: boş alan denetimli, sha256 doğrulaması dönüşüm betiğinde (BelowNormal). GPU/CPU yükü yok (ağ işi).
# Kullanım (Git Bash; şef arka planda başlatır):
#   bash /e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f/scripts/veri_indir_imagenet32.sh
# Kesilirse aynı komut yeniden çalıştırılır (kısmi .zip'ten devam eder). Bittikten sonra dönüşüm (BelowNormal):
#   powershell -NoProfile -ExecutionPolicy Bypass -File "E:\...\scripts\bn_kos.ps1" -Log "E:\...\data\loglar\hazir_imagenet32_100.log" \
#     -Exe "E:\...\env\.venv\Scripts\python.exe" -ArgStr "-I E:\...\scripts\veri_hazirla_imagenet32.py"
#   ardından aynı biçimde: veri_sizinti.py --veri imagenet32_100 ; veri_denetim.py ; veri_manifest_uret.py
# Kuru deneme (indirmeden plan + alan denetimi): KURU=1 bash .../veri_indir_imagenet32.sh
# Çıkış kodları: 0 tamam · 2 E: alanı yetersiz · 3 C: < 140 GB · 4 indirme tamamlanamadı · 5 boyut aşımı · 6 E: yok (USB)
set -u
source /e/yzmakaleuretimskill/deney_workspace/2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f/env/env.sh
D="$WS/data/raw/imagenet32"
LOG="$WS/data/raw/indirme.log"
mkdir -p "$D"
URL="https://image-net.org/data/downsample"
# ad  boyut(B)  sha256 (TFDS checksums.tsv, tensorflow/datasets@530e2ebd; boyut = sunucu Content-Length 2026-10-12)
DOSYALAR=(
  "Imagenet32_val_npz.zip 139697668 013990e6dec1237dcd1f9beadbab81ead6604cc119af5cacbfb59ae28148377a"
  "Imagenet32_train_npz.zip 3580435279 94226337ecc1b0309d9fcd0167127aaadc931587035fbcb53925235edbaec4fc"
)
EN_AZ_E=$((20 * 1024 * 1024 * 1024))
EN_AZ_C=$((140 * 1000 * 1000 * 1000))
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
bos() { df -B1 --output=avail "$1" 2>/dev/null | tail -1 | tr -d ' '; }

for satir in "${DOSYALAR[@]}"; do
  read -r AD BOYUT SHA <<<"$satir"
  F="$D/$AD"
  [ -d /e ] || { log "HATA E: yok (USB koptu?) — $AD kısmi kalabilir"; exit 6; }
  MEVCUT=$( [ -f "$F" ] && stat -c %s "$F" || echo 0 )
  if [ "$MEVCUT" -eq "$BOYUT" ]; then log "ATLA $AD zaten tam boyutta ($BOYUT B; sha256 dönüşümde BelowNormal doğrulanır)"; continue; fi
  if [ "$MEVCUT" -gt "$BOYUT" ]; then log "HATA $AD beklenenden büyük ($MEVCUT > $BOYUT) — elle incele"; exit 5; fi
  KALAN=$((BOYUT - MEVCUT))
  E_BOS=$(bos /e); C_BOS=$(bos /c)
  log "ONCE $AD ($BOYUT B; mevcut $MEVCUT, kalan $KALAN) E: boş: $((E_BOS/1024/1024/1024))G C: boş: $((C_BOS/1000/1000/1000))GB"
  if [ $((E_BOS - KALAN)) -lt $EN_AZ_E ]; then log "DUR $AD: indirme sonrası E:'de < 20 GB kalır"; exit 2; fi
  if [ "$C_BOS" -lt "$EN_AZ_C" ]; then log "DUR C: boş < 140 GB (önbellek sızıntısı?)"; exit 3; fi
  if [ "${KURU:-0}" = "1" ]; then log "KURU (dry-run): $AD indirilecekti — atlandı"; continue; fi
  DENEME=0
  while [ "$( [ -f "$F" ] && stat -c %s "$F" || echo 0 )" -lt "$BOYUT" ]; do
    DENEME=$((DENEME + 1))
    if [ $DENEME -gt 40 ]; then log "HATA $AD 40 denemede bitmedi"; exit 4; fi
    [ -d /e ] || { log "HATA E: yok (USB koptu?) — $AD kısmi: $(stat -c %s "$F" 2>/dev/null)"; exit 6; }
    C_BOS=$(bos /c); if [ "$C_BOS" -lt "$EN_AZ_C" ]; then log "DUR C: boş < 140 GB"; exit 3; fi
    curl -sS -f -C - --retry 5 --retry-delay 15 --retry-all-errors --connect-timeout 30 --speed-limit 10000 --speed-time 120 \
         -o "$F" -w "curl http=%{http_code} indirilen=%{size_download} hiz=%{speed_download}B/s sure=%{time_total}s\n" "$URL/$AD" \
      | tee -a "$LOG"
    sleep 5
  done
  log "$AD $(stat -c %s "$F") B indirildi (boyut referansla eşit; sha256 TFDS ref doğrulaması: veri_hazirla_imagenet32.py, BelowNormal)"
done
[ "${KURU:-0}" = "1" ] && { log "KURU DENEME BITTI (hiçbir şey indirilmedi)"; exit 0; }
log "IMAGENET32 INDIRME TAMAM E: boş: $(( $(bos /e)/1024/1024/1024 ))G C: boş: $(( $(bos /c)/1000/1000/1000 ))GB"
exit 0

# K3 kalibrasyon teşhisi — negatif t_sabit, 2048 "sığıyor", Tiny w1.5 5× yavaş

*2026-10-19, rakip kurucusu (teşhis modu). YALNIZ CPU: GPU'ya dokunulmadı, kuyruk başlatılmadı, `runs/` altındaki koşum
dosyaları değiştirilmedi. P25 termal CSV'si salt-okunur okundu.*

## 0. Özet

1. **Termal/güç kısıtlaması DEĞİL.** Yavaş fazlarda GPU gücü **düşüyor** (normal hücreler 61–65 W → yavaşlar 28–48 W),
   sıcaklık **düşüyor** (≤ 50–52 °C), kullanım %100 kalıyor: GPU bir şey bekliyor (aç kalıyor). Bu, kısma değil, aç kalma imzası.
2. **CIFAR w2 b1024'teki e3/e9.9 farkı bir "uzun koşum" etkisi değil, epoch PARİTESİ etkisi:** çift epoch'lar 325–331 ms/adım,
   tek epoch'lar 1137–1156 ms/adım (3.5×), iki tekrarda ve 9.9 epoch boyunca birebir. e3 = 2 çift + 1 tek → 606 ms/adım;
   e9.9 = 5 + 5 → 740 ms/adım. Doğrusal modelin bozulmasının ve negatif t_sabit'in tek nedeni bu (CIFAR-only uydurma da
   negatif veriyor). Tek epoch'larda rakibin yükleyicisi bütün veri kümesinin ek bir kopyasını (`images.flip(-1)`) ayırıyor.
3. **Köprü yapıntısı (doğrulandı, CPU):** port P6 (`_po.kaydet(locals())`) ısınma koşusunun BÜTÜN yerellerini `_po.SON`'da
   tutuyor ve SON ancak ölçülen koşumun SONUNDA eziliyor → ölçülen koşum boyunca ısınmanın eğitim/test yükleyicileri
   (fp16 images + norm + flip + pad kopyaları), modeli ve optimizatörü GPU'da kalıyor: **CIFAR ≈ 1.18 GiB, Tiny ≈ 2.37 GiB
   boşta ama ayrılmış veri.** Rakibin kendi `__main__`'inde `main('warmup')`'un yerelleri dönüşte serbest kalır; yani bu,
   rakipte olmayan, bizim ölçüm iskelemizin eklediği bir bellek yükü. Kanıt: (a) birim testi
   `test_port.J_BellekTeshis.test_son_isinma_verisini_tutar_birakinca_serbest` (SON veri tensörlerini canlı tutuyor; bırakınca
   serbest); (b) tepe tahsis farkı Tiny − CIFAR **her genişlikte 2576 ± 1 MiB** — tutma VARSA beklenen ≈ 2570–2630 MiB, YOKSA
   ≈ 1447 MiB; (c) Tiny w1.5/w2'nin ısınma epoch'u (tek boru hattı) normal hızda, ölçülen koşum (iki boru hattı) yavaş.
4. **Etkilenen hücreler:** CIFAR w2 b1024 (tek epoch'lar), CIFAR w1.5 b2048 (3.7×), CIFAR w2 b2048 (≈6×), Tiny w1.5 (≈5×,
   kararsız 300–356 s), Tiny w2 (1.6×) — ve **B0_ab95** (rakip kolu!): tek epoch'lar (≥3) 464 ms/adım, çift 268 ms/adım →
   ölçülen 228 s yerine ≈ 175 s olmalıydı (**+%30 şişkin**). B0_ab94/ab94muon/ab96/ab96faster ve rep94/rep94muon etkilenmemiş
   (düz epoch süreleri, ≥ 60 W). **T_94 = 52.42 s etkilenmemiş** (w1 b1024 hücresi normal).
5. **Önerilen karar (D):** (v) köprü düzeltmesi `--isinma-birak` (rakip `__main__` semantiğini geri getirir; bütün rakip_kos
   kollarına aynı) + kalibrasyonun bu bayrakla yeniden ölçülmesi + önceden tanımlı (ii) bellek-uygunluk kısıtı (düzeltmeden sonra
   hâlâ anormal kalan hücreler uzaydan İKİ TARAFTA çıkar) + (i) `--maks-sure` korkuluğu. Önce ≤ 0.5 GPU-sa teşhis kuyruğu
   (`kuyruk/k3-kal-teshis.jsonl`, YAZILDI, BAŞLATILMADI) tahminleri sınar.

---

## A. Veriler

### A.1 Kaynaklar ve yöntem
- `runs/*KAL_*`: config.json, `.done`, metrics.json, meta.json, stdout.log (73 koşum: 48 CIFAR + 1 c12 + 24 Tiny; hepsi rc=0,
  `sure_gecerli=1`, termal GECERLI).
- Epoch süreleri rakibin kendi tablosundan (stdout.log son sütun = kümülatif CUDA-event süresi, epoch-içi değerlendirme hariç);
  epoch başına adım = n_egitim // B (son epoch kesirli). İlk epoch whitening init'i içerir. "Çift" = epoch 2,4,.. (0 hariç).
- Güç/ısı: P25 termal_log.csv (10 sn örnek; `gpu_w`, `gpu_c`, `gpu_kullanim`), ölçülen pencere [baslangic_epoch, bitis_epoch],
  yalnız kullanım ≥ %90 örnekleri.
- stdout.log taraması (`warn|cudnn|memory|OOM|fallback|error`): **hiçbir KAL/B0 logunda eşleşme yok** (cuDNN/bellek uyarısı
  basılmamış; WDDM taşması sessizdir).
- Betik: `scripts/kal_teshis_analiz.py tablo --desen '^(KAL_|B0_ab95$)'` (salt-okur) aynı epoch tablosunu yeniden üretir.

### A.2 KAL hücre tablosu (iki tekrarın ortalaması; **kalın** = anormal hücre)

| veri | w | B | tta | E | n | adım | egitim_sure_sn (tekrarlar) | ms/adım (S/adım) | epoch ms/adım çift / tek | tepe tahsis MB | isinma_duvar_sn | güç W (yük altı ort.) | maks °C | sure_gecerli / termal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cifar | 0.75 | 512 | 2 | 3 | 2 | 261 | 11.5 / 11.4 | 44 | 42 / 42 | 3037 | 20.7 | 64.7 | 58 | 1/1 GECERLI |
| cifar | 0.75 | 1024 | 0 | 3 | 2 | 129 | 12.0 / 12.0 | 93 | 92 / 92 | 3403 | 20.3 | 64.8 | 58 | 1/1 GECERLI |
| cifar | 0.75 | 1024 | 1 | 3 | 2 | 129 | 12.1 / 12.0 | 93 | 92 / 92 | 3403 | 20.5 | 64.7 | 58 | 1/1 GECERLI |
| cifar | 0.75 | 1024 | 2 | 3 | 2 | 129 | 12.3 / 12.3 | 95 | 92 / 92 | 3403 | 20.7 | 65.3 | 59 | 1/1 GECERLI |
| cifar | 0.75 | 1024 | 2 | 9.9 | 2 | 426 | 38.7 / 38.7 | 91 | 89 / 89 | 3403 | 20.8 | 65.1 | 63 | 1/1 GECERLI |
| cifar | 0.75 | 2048 | 2 | 3 | 2 | 63 | 14.7 / 14.6 | 232 | 225 / 225 | 4138 | 21.8 | 61.7 | 58 | 1/1 GECERLI |
| cifar | 1 | 512 | 2 | 3 | 2 | 261 | 15.4 / 15.4 | 59 | 57 / 57 | 3157 | 16.9 | 64.2 | 59 | 1/1 GECERLI |
| cifar | 1 | 1024 | 0 | 3 | 2 | 129 | 16.1 / 16.1 | 125 | 124 / 124 | 3626 | 17.4 | 64.0 | 58 | 1/1 GECERLI |
| cifar | 1 | 1024 | 1 | 3 | 2 | 129 | 16.2 / 16.2 | 126 | 124 / 124 | 3626 | 17.4 | 63.9 | 59 | 1/1 GECERLI |
| cifar | 1 | 1024 | 2 | 3 | 2 | 129 | 16.6 / 16.6 | 128 | 124 / 124 | 3626 | 17.9 | 64.1 | 59 | 1/1 GECERLI |
| cifar | 1 | 1024 | 2 | 9.9 | 2 | 426 | 52.4 / 52.4 | 123 | 121 / 121 | 3626 | 17.9 | 64.3 | 62 | 1/1 GECERLI |
| cifar c12 | 1 | 1024 | 2 | 9.9 | 1 | 426 | 52.4 | 123 | 121 / 121 | 3627 | 18.0 | 64.2 | 61 | 1 GECERLI |
| cifar | 1 | 2048 | 2 | 3 | 2 | 63 | 18.5 / 18.4 | 293 | 283 / 284 | 4577 | 19.2 | 58.4 | 58 | 1/1 GECERLI |
| cifar | 1.5 | 512 | 2 | 3 | 2 | 261 | 28.1 / 28.1 | 108 | 104 / 104 | 3400 | 26.8 | 63.5 | 59 | 1/1 GECERLI |
| cifar | 1.5 | 1024 | 0 | 3 | 2 | 129 | 30.9 / 30.9 | 240 | 238 / 238 | 4078 | 27.2 | 61.3 | 59 | 1/1 GECERLI |
| cifar | 1.5 | 1024 | 1 | 3 | 2 | 129 | 31.1 / 31.0 | 241 | 238 / 238 | 4078 | 27.2 | 61.2 | 57 | 1/1 GECERLI |
| cifar | 1.5 | 1024 | 2 | 3 | 2 | 129 | 31.6 / 31.7 | 245 | 238 / 238 | 4078 | 27.9 | 63.0 | 64 | 1/1 GECERLI |
| cifar | 1.5 | 1024 | 2 | 9.9 | 2 | 426 | 101.1 / 101.1 | 237 | 234 / 234 | 4078 | 27.8 | 62.6 | 66 | 1/1 GECERLI |
| cifar | **1.5** | **2048** | 2 | 3 | 2 | 63 | 112.5 / 112.3 | **1785** | 1751 / 1776 | 5440 | 30.4 | **33.9** | 55 | 1/1 GECERLI |
| cifar | 2 | 512 | 2 | 3 | 2 | 261 | 39.2 / 39.3 | 151 | 145 / 145 | 3680 | 33.3 | 63.6 | 62 | 1/1 GECERLI |
| cifar | **2** | **1024** | 0 | 3 | 2 | 129 | 78.3 / 78.2 | **607** | **329 / 1151** | 4551 | 32.5 | **44.1** | 59 | 1/1 GECERLI |
| cifar | **2** | **1024** | 1 | 3 | 2 | 129 | 78.7 / 78.7 | **610** | **329 / 1150** | 4551 | 32.8 | **44.3** | 58 | 1/1 GECERLI |
| cifar | **2** | **1024** | 2 | 3 | 2 | 129 | 76.5 / 80.6 | **609** | **330 / 1105** | 4551 | 33.9 | **43.9** | 60 | 1/1 GECERLI |
| cifar | **2** | **1024** | 2 | 9.9 | 2 | 426 | 314.9 / 315.9 | **740** | **325 / 1151** | 4551 | 33.8 | **39.8** | 60 | 1/1 GECERLI |
| cifar | **2** | **2048** | 2 | 3 | 2 | 63 | 304.1 / 301.8 | **4809** | 4803 / 4759 | 6318 | 57.3 | **27.9** | 50 | 1/1 GECERLI |
| tiny | 0.75 | 1024 | 0 | 3 | 2 | 261 | 24.6 / 25.1 | 95 | 93 / 95 | 5980 | 21.5 | 64.5 | 59 | 1/1 GECERLI |
| tiny | 0.75 | 1024 | 1 | 3 | 2 | 261 | 25.2 / 25.2 | 97 | 94 / 96 | 5980 | 22.1 | 64.7 | 59 | 1/1 GECERLI |
| tiny | 0.75 | 1024 | 2 | 3 | 2 | 261 | 25.7 / 25.7 | 99 | 94 / 96 | 5980 | 22.2 | 64.4 | 59 | 1/1 GECERLI |
| tiny | 1 | 1024 | 0 | 3 | 2 | 261 | 33.1 / 33.2 | 127 | 125 / 126 | 6203 | 19.9 | 61.2 | 60 | 1/1 GECERLI |
| tiny | 1 | 1024 | 1 | 3 | 2 | 261 | 33.3 / 33.3 | 128 | 125 / 126 | 6203 | 20.3 | 64.3 | 61 | 1/1 GECERLI |
| tiny | 1 | 1024 | 2 | 3 | 2 | 261 | 34.4 / 34.1 | 131 | 125 / 127 | 6203 | 21.0 | 64.8 | 63 | 1/1 GECERLI |
| tiny | **1.5** | 1024 | 0 | 3 | 2 | 261 | 355.5 / 299.6 | **1255** | 1212 / 1220 | 6654 | 34.7 | **29.9** | 52 | 1/1 GECERLI |
| tiny | **1.5** | 1024 | 1 | 3 | 2 | 261 | 318.1 / 306.8 | **1197** | 1161 / 1161 | 6654 | 35.2 | **30.1** | 52 | 1/1 GECERLI |
| tiny | **1.5** | 1024 | 2 | 3 | 2 | 261 | 328.7 / 315.7 | **1235** | 1164 / 1162 | 6654 | 36.3 | **30.0** | 51 | 1/1 GECERLI |
| tiny | **2** | 1024 | 0 | 3 | 2 | 261 | 142.3 / 140.7 | **542** | 536 / 536 | 7126 | 44.0 | **47.5** | 60 | 1/1 GECERLI |
| tiny | **2** | 1024 | 1 | 3 | 2 | 261 | 141.1 / 142.6 | **544** | 536 / 537 | 7126 | 44.3 | **47.7** | 60 | 1/1 GECERLI |
| tiny | **2** | 1024 | 2 | 3 | 2 | 261 | 144.7 / 143.9 | **553** | 533 / 536 | 7126 | 46.4 | **48.4** | 61 | 1/1 GECERLI |

Notlar: "tepe tahsis MB" = metrics `gpu_bellek_tepe_mb` = `max_memory_allocated` (ısınma sonrası reset; **ısınmadan tutulan
tensörler dahil**; tahmin/infer adımı dahil). Ayrılan (reserved) bellek ve CUDA bağlamı ölçülmemişti → bu teşhisle eklendi.
Tiny w1.5 ilk koşumda epoch'lar 1466/1304/1290 ms, ikincisinde 1149/1136/1134 ms (kararsız).

### A.3 Epoch paritesi (CIFAR w2 b1024, iki tekrar) ve güç izi
- e9.9: `[331, 1151, 330, 1153, 325, 1140, 325, 1137, 324, 1152]` ve `[330, 1150, 330, 1156, 325, 1154, 325, 1146, 325, 1152]` ms/adım.
- Aynı koşumda P25 termal izi (23:40–23:45): her ~63 s'lik çevrimde 1–2 örnek **≈ 62 W / 56–60 °C** (çift epoch, ~14 s),
  ardından 4–5 örnek **≈ 33–34 W / 48–51 °C** (tek epoch, ~49 s), kullanım hep %100. Kısma olsaydı güç kapağına (80 W) ya da
  ısı sınırına yakın olurdu; tersine, yavaş faz kartın en serin ve en düşük güçlü fazı.
- Rakip kodu (port, değişmemiş `CifarLoader.__iter__`): `if self.epoch % 2 == 1: images = images.flip(-1)` → tek epoch'larda
  45 000×3×32×32 fp16 = 264 MiB'lık **ek bir tam kopya** (Tiny'de 527 MiB), önbellek ayırıcısında ayrı bir blok; çift epoch'larda yok.
  Parite, bellek düzenindeki bu tek farka birebir oturuyor.
- **B0_ab95** (aynı yükleyici): `[274, 320, 273, 467, 267, 464, 268, 462, …]` ms/adım, tek/çift **1.73×** (7/7 koşum), güç
  medyanı 46 W, örneklerin %22–39'u < 45 W. B0_ab96 (cutout'lu aynı yükleyici; tepe 4862 MB) düz 17.2 s/epoch, 61 W → tepe
  tahsis tek başına belirleyici değil (ayrılan bellek/yerleşim belirleyici; bkz. B).

### A.4 GPU'da tutulan veri (port kodundan; `varyantlar/ortak/port_ortak.veri_al` + `CifarLoader`)
`veri_al` uint8 NHWC tensörü `.to(cuda)` yapar; `CifarLoader.__init__` bunu `half()/255` + channels_last'a çevirir (uint8 kopya
`data` yerel değişkeniyle düşer). İlk `__iter__`: `proc_images['norm']`, `['flip']` (rastgele çevrilmiş), `['pad']` (reflect 2 →
36×36). Her epoch: `batch_crop` çıktısı (çalışma kopyası); tek epoch'ta `.flip(-1)` ile bir kopya daha (anlık).

| | tek fp16 kopya | pad (36²) | eğitim kalıcı (images+norm+flip+pad) | + çalışma kopyası | test (images+norm) | **ısınmadan tutulan** | uint8 ham |
|---|---|---|---|---|---|---|---|
| CIFAR-100 (45k / 5k) | 263.7 MiB | 333.7 | 1124.7 | 263.7 (+263.7 tek ep. anlık) | 58.6 | **≈ 1183 MiB** | 131.8 |
| Tiny (90k / 10k) | 527.3 MiB | 667.4 | 2249.5 | 527.3 (+527.3) | 117.2 | **≈ 2367 MiB** | 263.7 |

Tiny'nin taban bellek yükü (yalnız veri): ölçülen boru hattı ≈ 2.78 GiB + ısınmadan tutulan ≈ 2.31 GiB = **≈ 5.1 GiB / 6 GiB
kart** (model/aktivasyon/cuDNN çalışma alanı/CUDA bağlamı hariç). CIFAR: ≈ 1.4 + 1.16 = 2.6 GiB. Tutma olmasaydı tepe tahsisler
(tahmin, MB): CIFAR w2 b1024 ≈ 3370, w1.5 b2048 ≈ 4260, w2 b2048 ≈ 5130; Tiny w1 ≈ 3840, w1.5 ≈ 4290, w2 ≈ 4760; ab95 ≈ 3100.

### A.5 Isınma epoch'u (tek boru hattı) vs ölçülen koşum (iki boru hattı)
Isınma epoch'u = 1 epoch + cuDNN benchmark yükü. Yük (ısınma epoch süresi − adım×normal ms) her w'de CIFAR ve Tiny'de aynı
(w1.5: 9.1 s vs 9.1 s; w2: 9.7 s vs 9.6 s) → **Tiny w1.5 ve w2 ısınmada normal hızda**, yalnız ölçülen koşumda (ısınma verisi
hâlâ GPU'dayken) yavaş. CIFAR w2 b2048 ısınması da yavaş (yük ≈ 33 s): orada tek boru hattı bile sınırda.

---

## B. Mekanizmalar ve ayırt edici teşhis

### B.1 Adaylar (olasılık sırasıyla)

| # | Mekanizma | Lehine | Aleyhine / açık |
|---|---|---|---|
| **M1** | **VRAM aşırı-taahhüdü → WDDM sistem-belleği taşması / sayfalama** (Windows sürücüsünün "CUDA Sysmem Fallback" davranışı: OOM yerine paylaşılan belleğe taşar; PCIe'ye bağlı aç kalma) | b2048 w2 tepe 6318 MB > 6141 MiB kartta OOM YOK; yavaş fazda güç↓ ısı↓ kullanım %100; parite = ek kopya; yalnız büyük-bellek hücreleri | eşik tepe TAHSİSLE monoton değil (Tiny w1 6203 hızlı, CIFAR w2 b1024 4551 yavaş; ab96 4862 hızlı) → belirleyici olan ayrılan bellek + yerleşim (hangi blok taşıyor); ölçülmedi |
| **M1a** | **Köprü yapıntısı: ısınma yerellerinin `_po.SON`'da tutulması** (M1'i besleyen) | CPU'da doğrulandı (birim testi); Tiny−CIFAR tepe farkı 2576 MiB = tutma modeli; ısınma (tek boru hattı) normal, ölçülen yavaş | CIFAR w2 b1024 ısınması yalnız çift epoch içerdiğinden orada doğrudan kanıt yok |
| M2 | cudnn.benchmark'ın bellek darlığında yavaş/az-çalışma-alanlı algoritma seçmesi | Tiny w1.5 bütün epoch'larda yavaş | algoritma ısınmada seçilir ve aynı şekiller için önbellekte kalır → epoch paritesini açıklayamaz; ısınma normal hızdaydı |
| M3 | Güç/ısı kısması (SW Power Cap / SW Thermal Slowdown) | nvidia-smi sayaçlarında olay var | sayaçlar açılıştan beri birikimli; yavaş fazda güç 28–34 W (kap 80 W), ısı ≤ 52 °C; normal hücreler e3/e9.9'da ≤%3 sabit; rep94 27 koşum 59.6 ± 0.1 s |
| M4 | Diğer (CPU/başlatma darboğazı, PCIe hat düşmesi, başka süreç) | — | parite koda bağlı ve tekrarlanabilir; `gpu_baska_surec` boş; CPU darboğazı w0.75'te görünürdü |

### B.2 Teşhis kuyruğu `kuyruk/k3-kal-teshis.jsonl` (YAZILDI, BAŞLATILMADI) — 10 satır, ≈ 0.31 GPU-sa beklenen / ≤ 0.47 en kötü
Üretici: `scripts/k3_kal_teshis_uret.py` (k3_kuyruk_uret.py'nin yardımcılarını içe aktarır, onu değiştirmez); beklenti:
`kuyruk/k3-kal-teshis.beklenti.json` (yalnız mekanik). Varyant adları `TES_*` → `uydur --desen '^KAL_'` bunları ASLA almaz.
`+iz` = `--teshis-bellek-iz`: epoch sonu `bellek_iz.jsonl` (allocated/reserved/tepe/`mem_get_info`) + ölçülen koşum boyunca
2 sn'de bir `donanim_iz.jsonl` (typeperf: kendi PID'imizin `GPU Process Memory` **Dedicated/Shared Usage**'ı ve adaptör
toplamları — CPU'da sayaçların var olduğu ve kısmi joker `pid_N*` ile çalıştığı doğrulandı; nvidia-smi: memory.used, clocks.sm,
power.draw, temperature, clocks_event_reasons.{active,sw_power_cap,sw_thermal_slowdown,hw_slowdown}, PCIe gen/genişlik).

| T | aşama | hücre | bayraklar | sınadığı | beklenen duvar |
|---|---|---|---|---|---|
| T01 | 1 | CIFAR w1 b1024 t2 e3 | birak | normal hücre DEĞİŞMEZLİĞİ (iz YOK; KAL ile birebir) | ~50 s |
| T02 | 2 | CIFAR w2 b1024 t2 e3 | +iz | KONTROL: parite yeniden + WDDM Shared Usage izi + saat/güç | ~130 s |
| T03 | 2 | CIFAR w2 b1024 t2 e3 | birak +iz | M1a | ~110 s |
| T04 | 2 | CIFAR w2 b1024 t2 e3 | cudnn.benchmark=0 +iz (tutma VAR) | M2 | ~140 s |
| T05 | 3 | Tiny w1.5 b1024 t0 **E=2** | birak +iz | M1a (Tiny); E=2 bütçe için | ~105 s |
| T06 | 3 | Tiny w2 b1024 t0 e3 | birak +iz | M1a (Tiny) | ~165 s |
| T07 | 3 | Tiny w1 b1024 t0 e3 | birak | normal hücre değişmezliği (Tiny) | ~70 s |
| T08 | 3 | airbench95 (B0 reçetesi) 6 epoch | birak +iz | B0_ab95 tek-epoch cezası | ~125 s |
| T09 | 3 | CIFAR w1.5 b2048 t2 e3 | birak +iz | b2048 bellek-uygunluğu | ~90 s |
| T10 | 3 | CIFAR w2 b2048 t2 e3 | birak +iz | gerçek kapasite sınırı (en son; 5 dk sınır) | ~130 s (düzelmezse 300 s'de kesilir; progress/iz kalır) |

**Önceden yazılmış tahminler ve karar eşikleri** (`scripts/kal_teshis_analiz.py teshis` mekanik uygular; eşikler kod sabiti):
- T02: tek/çift ≥ 2 (KAL tekrarlanır) — ~%90. Tekrarlanmazsa teşhis "ortama bağlı/kararsız" diye kapanır, (ii) uygulanır.
- T02 izi: yavaş (tek) epoch'ta süreç **Shared Usage > 256 MB** (M1), SM saati düşmeden güç düşük, `clocks_event_reasons`
  kısma göstermez (M3 ret).
- **T03: tek/çift ≤ 1.10 VE ms/adım ≤ 1.15 × 329 → M1a DOĞRULANDI** (öncelik tahmini ~%70; CIFAR'da ısınma kanıtı dolaylı).
- T04: tek/çift ≥ 2 sürer → M2 ret (~%85).
- **T05 ≤ 1.15 × 238, T06 ≤ 1.15 × 329 ms/adım** → Tiny yavaşlaması yapıntı (~%80; ısınma doğrudan kanıt).
- **T01, T07: |S/S_KAL − 1| ≤ %1** (16.56 s / 33.13 s) → bayrak normal hücrede süreyi değiştirmiyor (~%90). Değiştiriyorsa
  kalibrasyonun TAMAMI yeniden ölçülmek zorunda (zaten önerilen).
- T08: epoch 3 ve 5 ≤ 1.10 × 11.5 s → B0_ab95 süresi yapıntıyla şişmiş; B0_ab95 yeniden koşulur.
- T09 ≤ 2·238·1.25 = 595, T10 ≤ 2·329·1.25 = 822 ms/adım → hücre bellek-uygun; aksi hâlde (ii) ile uzaydan çıkar.

---

## C. Çözüm seçenekleri

### C.1 `uydur` denemeleri (CPU; mevcut 72 ölçüm, `^KAL_(?!.*_c12)`; betik: scratch, aynı en küçük kareler)

| Seçenek / filtre | n | rank | artık bağıl RMS / maks | negatif t_sabit | not |
|---|---|---|---|---|---|
| (iv) hepsi (bugünkü çağrı) | 72 | 36/36 | 1.59% / 9.33% | **6** (w2 CIFAR −24.6/−24.2/−24.3; w2 Tiny −66.6/−66.3/−63.8) | Tiny w1.5'in adım cezası t_sabit'e kaçıyor: **t_sabit(1.5, ·, 10 000) = 251–267 s** |
| (iv) yalnız CIFAR | 48 | 24/24 | 0.55% / 2.64% | 3 (w2) | sorun CIFAR w2 b1024 paritesinden; Tiny'den değil |
| (i) `--maks-sure 157.3` (1.5·2·T_94) | 62 | **31/32** | — | — | **tanımsız**: w2'nin bütün sütunları (e9.9 315 s düşünce t_sabit/t_adim ayrışmaz); Tiny w1.5 kayıtları yok |
| (ii) anomali hücreleri çıkar (CIFAR w2 b1024, w1.5/w2 b2048, Tiny w1.5/w2) | 48 | **24/25** | — | — | w2 yalnız b512 tek noktayla kalır → tanımsız |
| (ii) w ≤ 1.5, anomalisiz | 46 | 23/23 | **0.25% / 0.89%** | yok | temiz; w2 ve Tiny w1.5 uzayda YOK |
| w ≤ 1 | 36 | 18/18 | 0.28% / 0.89% | yok | temiz |
| Tiny'ye ayrı t_adim | 72 | 36/40 | — | — | tanımsız (Tiny'de tek E) |

**(iv)'ün kullanım bölgesindeki hatası** (negatif t_sabit'i kabul etseydik; w2 b1024 tta2; gerçek süre parite modeliyle: çift
epoch 14.2 s, tek 49.5 s): T = 26.2 → E 1.47 → gerçek ≈ 37.5 s (**+%43**); T = 52.4 → E 2.24 → ≈ 67.1 s (**+%28**);
T = 104.8 → E 3.77 → ≈ 116 s (**+%11**). Üç G noktasında da ±%5 geçerlilik kırılır. Tiny w1.5: t_sabit ≈ 260 s > her T →
`ButceHatasi` (hücre sessizce kullanılamaz) ve koşum-koşum ±%9 oynama ±%5'i zaten tek başına aşar.

### C.2 Karşılaştırma

| Seçenek | Adalet (R / B2 / kartlar aynı Φ_T) | Ön-kayıt dürüstlüğü | Maliyet | Makalede savunulabilirlik |
|---|---|---|---|---|
| (i) kalibrasyonu kullanım bölgesine sınırla (`--maks-sure`) + kısa ek KAL | simetrik | temiz (filtre koşumdan önce, sayısal) | ek KAL ~0.3 GPU-sa | **tek başına çözmez**: parite doğrusal-olmayanlığı kısa koşumlarda da var (E=1.5/3'te tek/çift karışımı); w2 tanımsız kalır. Korkuluk olarak yararlı |
| (ii) bellek-uygunluk kısıtı (önceden tanımlı eşik; hücre iki tarafta da çıkar) | simetrik — **ama** w2/b2048/Tiny w1.5 bütün kollar için kaybolur; R'nin genişlik/batch kuralı bu hücreleri isterse önceden kayıtlı geri çekilme gerekir | temiz, eşik koşumdan önce | ~0 | savunulabilir ("6 GB dizüstü sınırı"), fakat yapıntı düzeltilmeden uygulanırsa **rakibe ait gerçek bir yetenek (büyük genişlik) kendi iskele hatamız yüzünden siliniyor** → saman adam riski |
| (iii) Tiny verisini GPU'da uint8 tutmak (bütün kollara aynı) | simetrik | port değişikliği (rakip yükleyicisinin bellek düzeni) → YAMALAR/protokol farkı | kod + test ~yarım gün, GPU ~0 | yalnız Tiny'yi hafifletir; CIFAR w2 b1024 paritesini ve B0_ab95'i çözmez. Yedek seçenek |
| (iv) hiçbir şey yapma | simetrik görünür, ama yapıntı rakip kollarını (B0_ab95 +%30, büyük-w hücreleri 1.6–6×) cezalandırır; B1 (kendi koşucusu, `del` ile ısınmayı bırakıyor) cezalanmaz → **B1 lehine asimetri** | negatif t_sabit ile uydur reddediyor; zorlansa ±%5 her G'de kırılır | 0 | savunulamaz: "gerçek donanım maliyeti" iddiası yanlış — maliyetin çoğu rakipte olmayan köprü yükü |
| **(v) köprü düzeltmesi `--isinma-birak` + yeniden kalibrasyon** (+ (ii) güvenlik ağı + (i) korkuluk) | simetrik: bütün rakip_kos kolları (R, B2, kartlar, KAL, B0) aynı bayrakla; B1 ile de eşitlenir | rakibin `__main__` semantiğine dönüş (sadakat düzeltmesi, R3); sayısal sonucu değiştirmez (CPU'da bit-bit aynı logit) | teşhis ≤0.5 + KAL yeniden ~1.9 + B0_ab95 yeniden ~0.45 GPU-sa | en güçlü: rakip zayıflatılmaz, doğrusal model geri gelir, bulgu şeffafça raporlanır |

---

## D. ÖNERİ

**Karar:** (v) + (ii) + (i).
1. Teşhis kuyruğu koşulur (≤ 0.5 GPU-sa). T03/T05/T06 eşikleri geçerse (M1a doğrulanır) **bütün rakip_kos kollarında
   `--isinma-birak` zorunlu** olur (B0, KAL, B2, R, kartlar; derlemeli muon/faster dahil — modeller rakipte de tek kez kurulur,
   tutulan yalnız yükleyiciler/optimizatör).
2. Kalibrasyon bu bayrakla **baştan** ölçülür (k3-kal-v2 + k3-kal-hedef-v2; aynı tasarım; ad öneki `KAL2_`), `uydur --desen
   '^KAL2_(?!.*_c12)' --maks-sure 157.3`. Karışık köprü sürümü kalibrasyonu yapılmaz (bir cümlelik raporlama).
3. **Bellek-uygunluk kuralı (ii), yeniden kalibrasyondan ÖNCE mühürlenir:** bir hücre (w, B, veri) kalibrasyon koşumlarında
   (a) tek/çift epoch ms/adım oranı > 1.10 **ya da** (b) örnek-başı adım süresi (ms/adım ÷ B) aynı genişliğin bütün
   kalibrasyon hücrelerindeki (her iki veri) en küçük örnek-başı sürenin 1.5 katını aşarsa **ya da** (c)
   `gpu_bellek_ayrilan_tepe_mb ≥ 0.92 × gpu_toplam_mb` ise **bütün kollar için uzaydan çıkar** (B2 TPE uzayı, R, kartlar).
   R ya da bir kart çıkarılmış bir hücre önerirse önceden kayıtlı geri çekilme: aynı B'de bir alt genişlik, o da yoksa B=1024.
   Eşikler normal hücrelerin gözlenen dağılımından açık payla seçildi (normal hücrelerde tek/çift ≤ 1.02; örnek-başı oran ≤ 1.34
   [w0.75 b2048 ÷ b512]; anormaller: Tiny w2 1.85, Tiny w1.5 ≈ 5.6, w1.5 b2048 ≈ 4.2, w2 b2048 ≈ 8.3).
4. B0_ab95 (T08 doğrularsa) seed 0–4 `--isinma-birak` ile yeniden; diğer B0 kolları değişmez (düz epoch, ≥60 W; T01/T07
   değişmezliği belgeler). T_94 = 52.42 s değişmez.
5. M1a reddedilirse: (ii) mevcut veriyle uygulanır (anormal hücreler çıkar → uzay w ≤ 1.5 CIFAR, Tiny'de w ≤ 1), Tiny için (iii)
   değerlendirilir; `--maks-sure` yine korkuluk.

**Ön kayıt metnine girecek ifade (taslak; ON-KAYIT-TASLAK.md'ye YAZILMADI):**
> §3.1-Φ / §10 (sapmalar) — *Ölçüm iskelesi düzeltmesi ve bellek-uygunluk kısıtı.* K3 kalibrasyonunda köprümüzün (port P6)
> ısınma koşusunun veri tensörlerini ölçülen koşum boyunca GPU'da tuttuğu (CIFAR ≈1.2 GiB, Tiny ≈2.4 GiB) ve 6 GB kartta
> Windows WDDM sistem-belleği taşmasına yol açtığı bulundu (yavaş fazda güç 28–34 W, epoch paritesine bağlı 3.5× yavaşlama;
> rakibin kendi `__main__`'inde bu durum yoktur). Bütün airbench kolları (B0, B2, R, kartlar, kalibrasyon) ısınma yerellerini
> ölçülen koşumdan önce bırakarak koşturulur (`--isinma-birak`; sayısal sonuç değişmez, CPU'da bit-bit doğrulandı); bütçe
> doldurucu kalibrasyonu bu ayarla yeniden ölçülmüştür ve yalnız `egitim_sure_sn ≤ 1.5·2·T_94` koşumlarından uydurulur. Bir
> (genişlik, batch, veri) hücresi kalibrasyon koşumlarında tek/çift epoch süre oranı > 1.10, örnek-başı adım süresi aynı
> genişliğin en hızlı hücresinin 1.5 katından büyük ya da ayrılan tepe bellek ≥ %92·kart ise bütün kollar için arama
> uzayından çıkarılır; bu hücreleri öneren kural/kart aynı batch'te bir alt genişliğe, yoksa batch 1024'e düşer. Çıkarılan
> hücreler ve B0_ab95'in düzeltilmiş süresi raporlanır. `[MÜHÜR-ÖNCESİ: teşhis sonucu (T03/T05/T06), çıkarılan hücre listesi,
> batch 2048 satırının son hâli]`

**Şefin B1 bittikten sonra koşacağı komutlar** (Git Bash, `source $WS/env/env.sh`):
```bash
# 0) Ön koşul: k3-b1 bitti (runs/kuyruklar/k3-b1.KUYRUK.done), GPU'da hesap süreci yok, bekçi NORMAL
nvidia-smi --query-compute-apps=pid,name --format=csv,noheader     # boş olmalı
"$PY" "$WS/scripts/k3_kal_teshis_uret.py"                           # "değişmedi" ×2 beklenir (ön-kayıt bütünlüğü)
# 1) Teşhis kuyruğu (çift kanal: bg Bash + Monitor; K1) — ~19 dk beklenen, ≤ 28.5 dk
"$PY" "$SK/kuyruk.py" --kok "$WS" kos k3-kal-teshis --kademeli
# 2) Analiz (CPU, salt-okur) → ön-kayıtlı kararlar
"$PY" "$WS/scripts/kal_teshis_analiz.py" teshis --cikti "$WS/sonuclar/k3-kal-teshis.md"
# 3) Karar → orkestrasyon_durumu.md + KURULUM.md §5 sapma kaydı; M1a doğrulandıysa:
#    k3_kuyruk_uret.py'ye --isinma-birak bayrağı (KAL2_ öneki, k3-kal-v2 / k3-kal-hedef-v2 / k3-b0-ab95-v2) eklenir (ayrı görev,
#    testli), b2_tpe/R/kart üreticileri aynı bayrağı alır; ardından:
"$PY" "$SK/kuyruk.py" --kok "$WS" kos k3-kal-v2 --kademeli          # ~66 dk tahmini
"$PY" "$SK/kuyruk.py" --kok "$WS" kos k3-kal-hedef-v2 --kademeli    # ~45 dk tahmini
"$PY" "$WS/scripts/butce_doldurucu.py" uydur --kok "$WS" --desen '^KAL2_(?!.*_c12)' --maks-sure 157.3 \
      --cikti "$WS/sonuclar/kalibrasyon/butce_kalibrasyon.json" --aciklama "K3 v2: --isinma-birak; maks-sure 1.5*2*T94"
"$PY" "$WS/scripts/kal_teshis_analiz.py" tablo --desen '^KAL2_'    # (ii) kuralını hücre hücre uygula, listeyi mühüre yaz
```

---

## E. Değişen / eklenen dosyalar ve testler
- `scripts/rakip_kos.py` (yedek `.kal_teshis_oncesi.bak`): her CUDA koşumunda ÖLÇÜM alanları (`gpu_bellek_ayrilan_tepe_mb`,
  `gpu_bellek_tahsis_bas_mb`, `gpu_bellek_ayrilan_bas_mb`, `gpu_bos_bas_mb`, `gpu_bos_son_mb`, `gpu_toplam_mb`,
  `cudnn_benchmark`; zamanlanan bölge dışında); isteğe bağlı `--isinma-birak` (varsayılan KAPALI), `--teshis-cudnn-benchmark`,
  `--teshis-bellek-iz`, `--teshis-iz-aralik-sn`; meta'ya `isinma_birak`, `cudnn_benchmark`, `teshis{}`. Varsayılan şema/davranış
  değişmedi (CPU yolunda yeni metrics anahtarı yok).
- `scripts/butce_doldurucu.py` (yedek `.kal_teshis_oncesi.bak`): `uydur --maks-sure` / `olcumleri_oku(maks_sure=None)`;
  varsayılan davranış aynı; filtre verilirse tabloya `filtre` alanı.
- Yeni: `scripts/k3_kal_teshis_uret.py`, `scripts/kal_teshis_analiz.py`, `kuyruk/k3-kal-teshis.jsonl`,
  `kuyruk/k3-kal-teshis.beklenti.json`.
- Testler (yedekler `.kal_teshis_oncesi.bak`): `test_port.py` + F12 (`--isinma-birak` aynı seed'de bit-bit aynı logit, şema),
  F13 (teşhis bayrakları CPU'da zararsız), J_BellekTeshis (typeperf ayrıştırma; SON tutma/bırakma; varsayılan argümanlar);
  `test_b2_istat.py` + `A_ButceDoldurucu.test_olcumleri_oku_maks_sure_filtresi`.
- **Koşulan CPU testleri (2026-10-19, `CUDA_VISIBLE_DEVICES=""`, `python -m unittest` — SONUC*.md dosyaları EZİLMEDİ):**
  `test_port.F_KopruMiniKosum` 13/13 GEÇTİ (633 s; F1–F11 eski + F12/F13 yeni) · `test_port.J_BellekTeshis` 3/3 ·
  `test_port.D_TestKilidi` 2/2 · `test_b2_istat.A_ButceDoldurucu` 6/6 · `test_gpu_surec.py` 5/5 ·
  `test_k3_kuyruk_uret` 27/28 — tek KALAN `G_GercekKuyrukDosyalari.test_ws_kuyruk_eslesir`'in SON satırı ("hafif modda hiçbir
  k3 kuyruğu başlatılmamış olmalı"): K3 18:45'ten beri meşru olarak başladığı için ESKİMİŞ ortam iddiası; aynı testin kuyruk/
  beklenti içerik eşleşmeleri geçiyor; bu görevin değişikliğiyle ilgisiz (test güncellemesi şefe bırakıldı).

---

## F. Teşhis sonucu ve uygulama (2026-10-19, şef kararı: (v)+(ii)+(i) ONAY)
Sonuç: `sonuclar/k3-kal-teshis.md` (`kal_teshis_analiz.py teshis`). M1a DOĞRULANDI (T03 tek/çift 1.00, 43.7 s), cudnn sebep değil
(T04 1.68), WDDM taşması VAR (T02 paylaşım 68→444 MB), Tiny w1.5/w2 normal (239/328 ms/adım), T01 değişmez, T07 −%1.4 → kalibrasyonun
tamamı yeniden, ab95 cezası kalktı, b2048 w1.5 uygun, **b2048 w2 uygun değil** (1254 ms/adım; ayrılan 6196/6141 MB).
Uygulama:
- `--isinma-birak` YENİ bütün üreticilerde: `k3_kuyruk_uret.rk_komut(birak=True)` (KAL2 kuyrukları; eski kuyruklar birebir korunur),
  `b2_tpe.GercekKosucu.komut`, `b2_aktarim`, kart komut iskeletleri (`hipotezler/H01/H03/H05/H06.md`). B1 dokunulmadı.
- Bellek-uygunluk mekanik: `butce_doldurucu.UYGUNLUK_ESIK / uygunluk_olcumleri / uygunluk_tablosu / geri_cekil / uygunluk_md`,
  `KalibrasyonTablosu.uygun/geri_cekil`, `epoch_doldur(..., veri=)` reddi, CLI `uygunluk`, `uydur --uygunluk-desen`,
  `hesapla` (R/kartlar) geri çekilme + `--geri-cekme-yok`; B2: `b2_tpe.etkin_params` (f(geri_çekil(x)), `params_etkin`), b2_aktarim
  hedef veride geri çekilme.
- Kuyruklar (YAZILDI, BAŞLATILMADI): `k3-kal2` 47 satır (~0.94 GPU-sa), `k3-kal2-hedef` 42 satır (Tiny 24 + Tiny yoklama 7 +
  IN32-100 yoklama 11; ~1.20 GPU-sa). Beklentiler koşumdan önce yazıldı. RUNBOOK §7; ON-KAYIT §2.3/§3.1/§8/§10.
- (2026-10-19, şef kararları #2/#3 + hedef-val gizliliği) `rakip_kos.py`: ısınma bırakma VARSAYILAN, `--isinma-tut` eski davranış,
  `--dogruluk-gizle` (metrics/progress/meta/stdout'ta doğruluk/kayıp yok, preds yok, `saglik_ok` + `dogruluk_gizli`); tek atomik
  `os.replace`. `k3-kal2-hedef` 42 satırın hepsi gizli (kural'da val_acc sınırı yok; beklenti metriği `saglik_ok`); `k3-kal2` değişmedi.
  `n_dev_say.py` varsayılan dışlamaya `^KAL2_`, `^TES_`, `^B0_ab95v2`.

# Konu Kartı — 2.6 · Hız Reçeteleri Genellenebilir mi? CIFAR-10 Hızlı-Eğitim Yöntemlerinin CIFAR-100’e Uyarlanması

*Kaynak: konu-katalogu.json (yz5), oluşturulma: 2026-10-12*

| Alan | Değer |
|---|---|
| Kategori | 02 — Bilgisayarla Görü |
| Konu kodu / id | 2.6 / cv-6 |
| İngilizce başlık | Do Speedrun Recipes Transfer? Adapting CIFAR-10 Fast-Training Methods to CIFAR-100 |
| Zorluk | 1 · orkestra uyumu: Çok yüksek |
| Süre tahmini | 1 hafta |
| Yayın hedefi | Bildiri / workshop |

## Veri seti
- **Ad:** CIFAR-100
- **Detay:** 100 sınıf · ~170 MB · torchvision tek satırla indirir
- **URL:** https://github.com/KellerJordan/cifar10-airbench

## Rakip (otoriter yöntem / baseline)
- **Ad:** airbench mimarisi + standart ResNet-18 referansı
- **Kod / protokol:** cifar10-airbench’in CIFAR-100’e portu
- **Literatürdeki sonuç (replikasyon çıpası):** Referanslar: airbench94 (94,01% @ 2,59 sn A100) ve airbench96 (96,00% @ 27,3 sn); CIFAR-100’te reçete doğrudan çalışmaz

## Hedef ve metrik
- **Hedef:** CIFAR-100’de aynı saniye bütçesinde standart eğitimden anlamlı yüksek doğruluk
- **Ana metrik:** Accuracy + eğitim süresi (sabit saniye bütçesi)

## Katalogdaki iyileştirme stratejisi (manipülasyon adayları — ön-kayıt için ham liste)
1. Ajan CIFAR-100’ü indirir, port edilmiş airbench’i koşar ve bozulan hiperparametreleri tespit eder
2. Genişlik/derinlik ölçekleme; son katman öğrenme oranı
3. Augmentation yoğunluğu (sınıf başına örnek azaldıkça regularizasyon artırma)
4. Muon vs SGD vs AdamW kıyası
5. Katkı: “reçete genellenebilir mi” sorusuna net pozitif/negatif yanıt

## Donanım / sistem
- **GPU:** 8GB yeter · tek deney <1 dk · Colab T4 rahat
- **Sistem:** Ubuntu 22.04 · CUDA 12.1 · torch + torchvision (bağımlılıksız script)

## Kullanıcı notları / kısıtlar (elle doldur)
- Hesaplama hedefi (yerel / ssh / colab): **A — yerel RTX 4050 Laptop 6 GB** (ortam-yerel.md, nvidia-smi). GPU, P25 Ç4 bitene
  kadar KULLANILMAZ (hafif mod). Turbo kapalı / Dengeli güç → mutlak süreler A100 değerleriyle kıyaslanmaz, yalnız aynı makinede oranlar.
- Zaman bütçesi (saat) ve tur sayısı üst sınırı (şef taslağı 2026-10-12; K1.5 süre ölçeği gelince kesinleşir):
  - K4 tur üst sınırı **8** (zorluk 1); tur başına ≤3 kart; tur başına ≥5 seed (val), finalde kol başına **≥25 seed**.
  - GPU bütçesi: K3 (replikasyon + B0 + B1 uzun-bütçe ref.) ≤ 10 GPU-sa; K4 + B2 HPO ≤ 30 GPU-sa; K5 final + ablasyon + 2. veri seti ≤ 20 GPU-sa;
    **toplam tavan 60 GPU-sa** (aşımı kullanıcıya bildirilir).
  - **KULLANICI KARARI 2026-10-19 (K3.5 sonrası):** toplam tavan **60 → ~75 GPU-sa**. Gerekçe: ölçülen σ_d ≈ 0.50 pp (sonuclar/hata-analizi.md)
    K5'te kol başına n ≈ 40 seed gerektiriyor (güç ≈ %80); K5 ≈ 24 GPU-sa (eski tavan 20) + B2-hedef Tiny ≤ 8 GPU-sa dahil. K3 fiili ≈ 13 GPU-sa
    (köprü yapıntısı teşhisi + KAL2 yeniden ölçüm dahil). K4 + B2 tavanı 30 değişmedi (tahmin ≈ 28.2).
  - **KULLANICI KARARI 2026-10-19 ~22:10 (tur 2 öncesi; yedek konu.md.tur2_oncesi.bak):** K4 + B2 tavanı **30 → ~31 GPU-sa** (H05b koşulur,
    H01 İPTAL); H_P5 gücü için YALNIZ ½T_94 ve 2T_94 noktalarındaki H_P5 kolları (B0, B2) **69 seed** (guc_hesabi.py, ölçülmüş tur 1
    hücreleri, t-gücü %80; T_94 noktası ve diğer kollar 40'ta) → ≈ +3.4 GPU-sa; **genel tavan ~75 → ~80 GPU-sa**
    (K3 ≈12.7 + K4/B2 ≤31 + K5 ≈24.2 + H_P5 ek ≈3.4 + B2-hedef ≤8 ≈ 79.3). Ayrıntı ON-KAYIT-TASLAK §4/§5 [R-2026-10-19b].
  - Durma kuralı: ardışık 2 turda en iyi val doğruluğunda Δ < 0.3 pp (sabit süre bütçesinde) → K5; ya da tur/bütçe tavanı.
    **İstisna (ŞEF KARARI 2026-10-19b):** durma kuralı tetiklense bile R'yi kuran birleşim kartı (o ana kadar TUT alan bileşenlerle) koşulur,
    ardından mühür + K5 (ON-KAYIT §9).
  - B2 eşit-HPO bütçesi: uyarlama kuralının geliştirilmesinde CIFAR-100 val üzerinde değerlendirilen konfigürasyon sayısı (×seed) kadar
    deneme; sayım gunluk/deney-gunlugu.md bütçe sayacında tutulur ve ön kayda yazılır.
- Kapsam dışı bırakılanlar: konu seçimi (kullanıcı verdi); A100/başka donanımda mutlak süre iddiası; ImageNet tam çözünürlük;
  test kümesinde herhangi bir ayar (test yalnız K5'te bir kez).
- Bağlayıcı ek talimat: `E:\yzmakaleuretimskill\IKINCI-CALISMA-PROMPT.txt` (Q1 katkı paketi i–iv, B0/B1/B2, ölçüm protokolü §5.3).

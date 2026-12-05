# GPU'suz birim testleri — SONUÇ (2026-10-13T21:59:47)

Koşturma: `CUDA_VISIBLE_DEVICES="" $PY scripts/testler/calistir.py` (Git Bash, env.sh yüklü). Süreç kendini BelowNormal önceliğe alır; `torch.set_num_threads(2)`; köprü alt süreçleri `--cihaz cpu`, sırayla.

| Ortam | Değer |
|---|---|
| python | 3.11.17 (E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f\env\.venv\Scripts\python.exe) |
| torch | 2.11.0+cu128 |
| torch.get_num_threads() | 2 |
| CUDA_VISIBLE_DEVICES | `''` |
| torch.cuda.is_initialized() (son) | **False** (False olmalı — GPU'ya dokunulmadı) |
| makine | DESKTOP-NMGM83L / Intel64 Family 6 Model 154 Stepping 3, GenuineIntel |
| toplam süre | 867.8 sn |

**Özet:** GEÇTİ=54 (toplam 54 kayıt; unittest: testsRun=54, failures=0, errors=0, skipped=0)

| Test | Durum | Süre (sn) |
|---|---|---|
| `A_IleriEsdegerlik.test_airbench94` | GEÇTİ | 8.5 |
| `A_IleriEsdegerlik.test_airbench94_muon` | GEÇTİ | 6.6 |
| `A_IleriEsdegerlik.test_airbench95` | GEÇTİ | 12.4 |
| `A_IleriEsdegerlik.test_airbench96` | GEÇTİ | 17.1 |
| `A_IleriEsdegerlik.test_airbench96_faster` | GEÇTİ | 16.6 |
| `A_IleriEsdegerlik.test_muon_optimizator_adimi` | GEÇTİ | 0.0 |
| `B_CikisSekli.test_k100_hepsi` | GEÇTİ | 1.6 |
| `B_CikisSekli.test_k200_airbench94_ve_muon` | GEÇTİ | 0.4 |
| `C_VeriSozlesmesi.test_bozuk_pt_reddi` | GEÇTİ | 0.1 |
| `C_VeriSozlesmesi.test_bozuk_split_reddi` | GEÇTİ | 0.1 |
| `C_VeriSozlesmesi.test_cuda_istenir_ama_yoksa_hata` | GEÇTİ | 0.0 |
| `C_VeriSozlesmesi.test_isinma_rastgele_etiket` | GEÇTİ | 0.0 |
| `C_VeriSozlesmesi.test_norm_egitimden` | GEÇTİ | 0.1 |
| `C_VeriSozlesmesi.test_port_yukleyici_ve_whitening_sizintisiz` | GEÇTİ | 0.0 |
| `C_VeriSozlesmesi.test_sinif_sayisi_uyumsuz` | GEÇTİ | 0.1 |
| `C_VeriSozlesmesi.test_test_tam_ve_split` | GEÇTİ | 0.0 |
| `C_VeriSozlesmesi.test_val_alt_kumeleri` | GEÇTİ | 0.0 |
| `D_TestKilidi.test_cikti_ve_cihaz_zorunlu` | GEÇTİ | 0.2 |
| `D_TestKilidi.test_kilitli_veriler_reddedilir` | GEÇTİ | 0.5 |
| `E_HypEsitligi.test_legacy_ve_faster_hyp_esit` | GEÇTİ | 0.1 |
| `E_HypEsitligi.test_muon_hyp_rakip_sabitleriyle_esit` | GEÇTİ | 0.0 |
| `E_HypEsitligi.test_override_bos_esit_ve_kopya` | GEÇTİ | 0.0 |
| `E_HypEsitligi.test_override_derin_ve_bilinmeyen_anahtar` | GEÇTİ | 0.0 |
| `F_KopruMiniKosum.test_f10_varyant_kopru_esdegerlik_ve_cutout` | GEÇTİ | 168.0 |
| `F_KopruMiniKosum.test_f11_varyant_gecersiz_yol_reddi` | GEÇTİ | 0.7 |
| `F_KopruMiniKosum.test_f1_airbench94_val_isinma_progress` | GEÇTİ | 43.9 |
| `F_KopruMiniKosum.test_f2_seed_bagli_ve_tekrar_uretilebilir` | GEÇTİ | 104.1 |
| `F_KopruMiniKosum.test_f3_legacy95_96` | GEÇTİ | 76.0 |
| `F_KopruMiniKosum.test_f4_muon_isinma` | GEÇTİ | 31.6 |
| `F_KopruMiniKosum.test_f5_faster_isinma` | GEÇTİ | 60.6 |
| `F_KopruMiniKosum.test_f6_cifar10_test_muaf_ve_test_anahtari` | GEÇTİ | 31.8 |
| `F_KopruMiniKosum.test_f7_tinyimagenet_k200` | GEÇTİ | 47.7 |
| `F_KopruMiniKosum.test_f8_bilinmeyen_hyp_reddi` | GEÇTİ | 5.3 |
| `F_KopruMiniKosum.test_f9_varyant_h05_kopru_sema_ve_iz` | GEÇTİ | 36.3 |
| `G_Yapisal.test_degismeyen_tanimlar_ayni` | GEÇTİ | 0.5 |
| `G_Yapisal.test_portlar_uretici_ciktisiyla_ayni` | GEÇTİ | 0.0 |
| `G_Yapisal.test_rakip_pin_ve_temiz` | GEÇTİ | 0.0 |
| `H_Termal.test_aski_icinde_gecersiz` | GEÇTİ | 0.0 |
| `H_Termal.test_askidan_once_biten_gecerli` | GEÇTİ | 0.0 |
| `H_Termal.test_bitis_sonrasi_gorunen_aski_gecersiz` | GEÇTİ | 0.0 |
| `H_Termal.test_bosluk_dogrulanamadi` | GEÇTİ | 0.0 |
| `H_Termal.test_bozuk_baslik` | GEÇTİ | 0.0 |
| `H_Termal.test_log_sonu_ve_dosya_yok` | GEÇTİ | 0.0 |
| `H_Termal.test_normal_gecerli` | GEÇTİ | 0.0 |
| `H_Termal.test_p25_gercek_log_salt_okunur_ayristirma` | GEÇTİ | 0.0 |
| `H_Termal.test_pil_gecersiz` | GEÇTİ | 0.0 |
| `H_Termal.test_yeniden_cli` | GEÇTİ | 0.2 |
| `I_Varyantlar.test_varyant_dosyalari_uretici_ciktisi_ve_yapisal` | GEÇTİ | 0.2 |
| `I_Varyantlar.test_varyant_h05_carpan1_ebeveynle_bit_bit_ayni` | GEÇTİ | 43.6 |
| `I_Varyantlar.test_varyant_h05_head_grubu_lr_dogru` | GEÇTİ | 44.1 |
| `I_Varyantlar.test_varyant_h06_cutout0_ve_anahtarsiz_ebeveynle_ayni_batchler` | GEÇTİ | 0.2 |
| `I_Varyantlar.test_varyant_h06_kare_maske_sxs` | GEÇTİ | 0.3 |
| `I_Varyantlar.test_varyant_h06_yalniz_egitim_batchleri` | GEÇTİ | 66.2 |
| `I_Varyantlar.test_varyant_h07_notta_final_modelden` | GEÇTİ | 41.6 |

## Köprü mini koşumları (alt süreç duvar süresi, CPU, torch importu dahil)

| Koşum | sn |
|---|---|
| airbench94/cifar100/val/s3 | 32.0 |
| airbench94/airbench94_headlr/cifar100/val/s3 | 36.2 |
| airbench94/airbench94_cutout/cifar100/val/s3 | 32.6 |
| airbench94/cifar100/val/s0 | 5.3 |
| airbench94/cifar100/val/s1 | 36.1 |
| airbench95/cifar100/val/s0 | 35.8 |
| airbench96/cifar100/val/s0 | 40.0 |
| airbench94_muon/cifar100/val/s0 | 31.5 |
| airbench96_faster/cifar100/val/s0 | 60.6 |
| airbench94/cifar10/test/s0 | 31.7 |
| airbench94/tinyimagenet32/val/s0 | 47.7 |
| airbench94/airbench94_headlr/cifar100/val/s0 | 36.2 |

## Bilgi: ölçek ve 6 GB bellek KABA tahmini (varsayılan hyp, K=100, 45k eğitim)

Aktivasyon: autograd'ın sakladığı tensörler (CPU fp16; batch 6 ile 2 arasındaki eğim → örnek başına, ağırlıklar hariç) × geri-yayılım batch'i. Veri: airbench yükleyicisinin GPU'da tuttuğu fp16 kopyalar (ham, norm, flip, pad, epoch kırpması [+cutout]). Opt: ağırlık+grad+momentum+lookahead (fp16). cuDNN çalışma alanı, TTA değerlendirme tepe değeri ve ayırıcı parçalanması DAHİL DEĞİL (+0.5–1.5 GB pay bırakın). FLOP: FlopCounterMode (matmul/conv).

| Betik | Param (M) | GFLOP/örnek ileri | Eğitim PFLOP (≈3×ileri) | Akt. MB/örnek | B (geri) | Akt. GB | Veri GB | Opt GB | Toplam GB |
|---|---|---|---|---|---|---|---|---|---|
| airbench94 | 2.00 | 0.236 | 0.309 | 0.91 | 1024 | 0.91 | 1.36 | 0.015 | **2.28** |
| airbench95 | 4.64 | 0.603 | 1.195 | 1.51 | 1024 | 1.51 | 1.36 | 0.035 | **2.90** |
| airbench96 | 9.96 | 0.904 | 4.418 | 1.84 | 1024 | 1.84 | 1.69 | 0.074 | **3.60** |
| airbench94_muon | 2.00 | 0.236 | 0.250 | 0.91 | 2000 | 1.77 | 1.36 | 0.015 | **3.14** |
| airbench96_faster | 9.96 | 0.904 | 2.687 | 1.84 | 512 | 0.92 | 1.69 | 0.074 | **2.68** |

# B1 GPU'suz birim testleri — SONUÇ (2026-10-13T21:39:36)

Koşturma: `scripts/bn_kos.ps1` ile BelowNormal, `CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(2)`; köprü alt süreçleri `--cihaz cpu`, sırayla.

| Ortam | Değer |
|---|---|
| python | 3.11.17 (E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f\env\.venv\Scripts\python.exe) |
| torch | 2.11.0+cu128 |
| torch.get_num_threads() | 2 |
| CUDA_VISIBLE_DEVICES | `''` |
| torch.cuda.is_initialized() (son) | **False** (False olmalı) |
| makine | DESKTOP-NMGM83L / Intel64 Family 6 Model 154 Stepping 3, GenuineIntel |
| toplam süre | 99.6 sn |

**Özet:** GEÇTİ=27 (unittest: testsRun=27, failures=0, errors=0, skipped=0)

| Test | Durum | Süre (sn) |
|---|---|---|
| `J1_VeriSozlesmesi.test_augmentation_dagilimi_ve_cutout` | GEÇTİ | 0.4 |
| `J1_VeriSozlesmesi.test_degerlendirme_augmentasyonsuz` | GEÇTİ | 0.0 |
| `J1_VeriSozlesmesi.test_dolgu_kirpma_piksel_uzayinda_sifir` | GEÇTİ | 0.0 |
| `J1_VeriSozlesmesi.test_norm_egitimden_sizintisiz_ve_kaynak_sabitleri` | GEÇTİ | 0.0 |
| `J1_VeriSozlesmesi.test_test_tam_ve_split` | GEÇTİ | 0.0 |
| `J1_VeriSozlesmesi.test_val_split_ayrik_ve_etiketler` | GEÇTİ | 0.0 |
| `J2_TestKilidi.test_kilitli_veriler_reddedilir` | GEÇTİ | 1.1 |
| `J2_TestKilidi.test_kip_arguman_denetimi` | GEÇTİ | 0.7 |
| `J3_Model.test_flop` | GEÇTİ | 2.2 |
| `J3_Model.test_ileri_cikis_channels_last` | GEÇTİ | 0.2 |
| `J3_Model.test_rakip_dosyasindan_ve_parametre_sayisi` | GEÇTİ | 0.2 |
| `J4_SabitSaniyePlan.test_hizli_adimda_N_ile_sinirli_ve_epoch_kancasi` | GEÇTİ | 0.0 |
| `J4_SabitSaniyePlan.test_kalibrasyon_dogru_ise_N_adim_tamamlanir` | GEÇTİ | 0.0 |
| `J4_SabitSaniyePlan.test_planla_adim` | GEÇTİ | 0.0 |
| `J4_SabitSaniyePlan.test_planla_adim_ortak_doldurucu_ile_ayni` | GEÇTİ | 0.1 |
| `J4_SabitSaniyePlan.test_shuffle_her_epoch_permutasyon` | GEÇTİ | 0.0 |
| `J4_SabitSaniyePlan.test_yavas_adimda_butce_bekcisi_keser` | GEÇTİ | 0.0 |
| `J5_LrCizelgesi.test_kisaltilmis_epoch_taslari` | GEÇTİ | 0.0 |
| `J5_LrCizelgesi.test_lineer` | GEÇTİ | 0.0 |
| `J5_LrCizelgesi.test_multistep_adim_olcekli` | GEÇTİ | 0.0 |
| `J5_LrCizelgesi.test_uzun_kaynak_multistep_ile_ayni` | GEÇTİ | 0.0 |
| `J6_KopruMiniKosum.test_j6a_uzun_sema_progress_ve_model_egitildi` | GEÇTİ | 23.8 |
| `J6_KopruMiniKosum.test_j6b_seed_determinizmi` | GEÇTİ | 44.3 |
| `J6_KopruMiniKosum.test_j6c_sabit_kip_plan_ve_sema` | GEÇTİ | 23.4 |
| `J6_KopruMiniKosum.test_j6d_amp_cpu_reddi` | GEÇTİ | 3.0 |
| `J7_Yapisal.test_cutout_pin_temiz_lisans` | GEÇTİ | 0.0 |
| `J7_Yapisal.test_kaynak_recete_train_py_ile_ayni` | GEÇTİ | 0.0 |

## Köprü mini koşumları (alt süreç duvar süresi, CPU, torch importu dahil)

| Koşum | sn |
|---|---|
| uzun_s0 | 23.2 |
| uzun_s0_tekrar | 21.9 |
| uzun_s1 | 22.3 |
| sabit_s0 | 23.4 |
| amp_cpu | 2.9 |

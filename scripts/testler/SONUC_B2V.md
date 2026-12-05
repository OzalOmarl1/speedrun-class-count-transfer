# B2 birleşik varyant (H05+H06) GPU'suz testleri — SONUÇ (2026-10-13T21:43:20)

Koşturma: `scripts/bn_kos.ps1` ile BelowNormal, `CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(2)`; köprü alt süreçleri `--cihaz cpu`, sırayla.

| Ortam | Değer |
|---|---|
| python | 3.11.17 (E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f\env\.venv\Scripts\python.exe) |
| torch | 2.11.0+cu128 |
| torch.get_num_threads() | 2 |
| CUDA_VISIBLE_DEVICES | `''` |
| torch.cuda.is_initialized() (son) | **False** (False olmalı) |
| makine | DESKTOP-NMGM83L |
| toplam süre | 150.2 sn |

**Özet:** GEÇTİ=8 (unittest: testsRun=8, failures=0, errors=0, skipped=0)

| Test | Durum | Süre (sn) |
|---|---|---|
| `K1_Uretici.test_k1a_denetle_cli_uc_dosya_ayni` | GEÇTİ | 0.1 |
| `K1_Uretici.test_k1b_bayt_satir_sonu_ast_ve_hyp` | GEÇTİ | 2.3 |
| `K2_KopruMiniKosum.test_k2a_varsayilan_ebeveynle_bit_bit_ayni_logit` | GEÇTİ | 72.1 |
| `K2_KopruMiniKosum.test_k2b_head_lr_mult4_farkli` | GEÇTİ | 35.2 |
| `K2_KopruMiniKosum.test_k2c_cutout8_farkli` | GEÇTİ | 36.2 |
| `K3_B2TpeGercekKip.test_k3a_varsayilan_yol_ve_kopru_dogrulamasi` | GEÇTİ | 0.3 |
| `K3_B2TpeGercekKip.test_k3b_hyp_kur_anahtarlari_varyantta_birlesir` | GEÇTİ | 0.0 |
| `K3_B2TpeGercekKip.test_k3c_ara_gercek_cli_kurulum_rc0_calistirmadan` | GEÇTİ | 4.0 |

## Köprü mini koşumları (alt süreç duvar süresi, CPU, torch importu dahil; 14 adım)

| Koşum | sn |
|---|---|
| ebeveyn | 36.4 |
| b2_varsayilan | 35.5 |
| b2_head4 | 35.1 |
| b2_cut8 | 36.1 |

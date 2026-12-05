# B2 birleşik varyant (H05+H06) GPU'suz testleri — SONUÇ (2026-10-14T06:55:19)

Koşturma: `scripts/bn_kos.ps1` ile BelowNormal, `CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(2)`; köprü alt süreçleri `--cihaz cpu`, sırayla. Desen: `-k K3_B2TpeGercekKip`.

| Ortam | Değer |
|---|---|
| python | 3.11.17 (E:\yzmakaleuretimskill\deney_workspace\2-6-do-speedrun-recipes-transfer-adapting-cifar-10-f\env\.venv\Scripts\python.exe) |
| torch | 2.11.0+cu128 |
| torch.get_num_threads() | 2 |
| CUDA_VISIBLE_DEVICES | `''` |
| torch.cuda.is_initialized() (son) | **False** (False olmalı) |
| makine | DESKTOP-NMGM83L |
| toplam süre | 4.5 sn |

**Özet:** GEÇTİ=3 (unittest: testsRun=3, failures=0, errors=0, skipped=0)

| Test | Durum | Süre (sn) |
|---|---|---|
| `K3_B2TpeGercekKip.test_k3a_varsayilan_yol_ve_kopru_dogrulamasi` | GEÇTİ | 0.3 |
| `K3_B2TpeGercekKip.test_k3b_hyp_kur_anahtarlari_varyantta_birlesir` | GEÇTİ | 2.3 |
| `K3_B2TpeGercekKip.test_k3c_ara_gercek_cli_kurulum_rc0_calistirmadan` | GEÇTİ | 1.9 |

# B2 / bütçe / istatistik / Pareto CPU testleri — SONUÇ (2026-10-25T03:54:23)

Koşturma: `CUDA_VISIBLE_DEVICES="" $PY scripts/testler/test_b2_istat.py` (BelowNormal, OMP/MKL 2 iş parçacığı, tek süreç; amaç fonksiyonu SAHTE; GPU yok).

| Ortam | Değer |
|---|---|
| python | 3.11.17 |
| optuna | 4.9.0 |
| numpy | 2.4.6 |
| CUDA_VISIBLE_DEVICES | `''` |
| torch içe aktarıldı mı | **False** (False olmalı) |
| makine | DESKTOP-NMGM83L |
| desen | (hepsi) |
| toplam süre | 87.0 sn |

**Özet:** testsRun=64, failures=0, errors=0, skipped=0

| Test | Durum | Süre (sn) |
|---|---|---|
| `A_ButceDoldurucu.test_b2_etkin_params_geri_cekilme` | GEÇTİ | 0.02 |
| `A_ButceDoldurucu.test_doldur_cekirdek_ve_hata` | GEÇTİ | 0.00 |
| `A_ButceDoldurucu.test_epoch_doldur_sahte_tablo` | GEÇTİ | 0.00 |
| `A_ButceDoldurucu.test_epoch_sureleri_ve_tek_cift` | GEÇTİ | 0.00 |
| `A_ButceDoldurucu.test_gecerlilik_yuzde5_sinirlar` | GEÇTİ | 0.00 |
| `A_ButceDoldurucu.test_genislik_carpani` | GEÇTİ | 0.00 |
| `A_ButceDoldurucu.test_hesapla_cli_geri_cekilme_R_kartlar` | GEÇTİ | 0.04 |
| `A_ButceDoldurucu.test_kalibrasyon_uydur_bilinen_degerler` | GEÇTİ | 0.01 |
| `A_ButceDoldurucu.test_olcumleri_oku_maks_sure_filtresi` | GEÇTİ | 0.33 |
| `A_ButceDoldurucu.test_uygunluk_kurali_esikler_dislanan_kalitim` | GEÇTİ | 0.84 |
| `B_B2Butce.test_deneme_sayisi` | GEÇTİ | 0.00 |
| `B_B2Butce.test_pareto_pay_cli_taban` | GEÇTİ | 1.57 |
| `B_B2Butce.test_pareto_pay_log_en_yakin_ve_esitlik` | GEÇTİ | 0.00 |
| `B_B2Butce.test_pareto_pay_oran_ve_yuvarlama` | GEÇTİ | 0.00 |
| `B_B2Butce.test_pareto_pay_taban0_eski_surumle_ayni` | GEÇTİ | 0.12 |
| `B_B2Butce.test_pareto_pay_taban_57_70` | GEÇTİ | 0.00 |
| `B_B2Butce.test_pareto_pay_taban_sifir_pay_aktarim` | GEÇTİ | 0.00 |
| `C_B2TPE.test_deneme0_B0_receti` | GEÇTİ | 0.08 |
| `C_B2TPE.test_dogrulama_10x5_ve_dondurma` | GEÇTİ | 0.12 |
| `C_B2TPE.test_durdur_devam_ayni_sonuc` | GEÇTİ | 0.18 |
| `C_B2TPE.test_epoch_serbest_degil_butce_doldurucudan` | GEÇTİ | 0.11 |
| `C_B2TPE.test_her_deneme_iki_seed_ortalama` | GEÇTİ | 0.08 |
| `C_B2TPE.test_kuyruk_izle_uyumu` | GEÇTİ | 1.77 |
| `C_B2TPE.test_rc_sifir` | GEÇTİ | 0.00 |
| `C_B2TPE.test_tpe_determinizm_ayni_tohum_ayni_oneri_dizisi` | GEÇTİ | 0.23 |
| `C_B2TPE.test_tpe_sampler_ayarlari` | GEÇTİ | 0.12 |
| `D_B2Kenar.test_ayar_degisikligi_surdurmede_reddedilir` | GEÇTİ | 5.29 |
| `D_B2Kenar.test_butce_disi_durur_sayilmaz_sonra_yeniden_kosar` | GEÇTİ | 5.96 |
| `D_B2Kenar.test_gercek_kip_onucus_ve_komut` | GEÇTİ | 0.04 |
| `E_Istatistik.test_bootstrap_ga_sabit_seed_tekrar` | GEÇTİ | 0.06 |
| `E_Istatistik.test_eslestirilmis_t_elle` | GEÇTİ | 0.00 |
| `E_Istatistik.test_etki_karar_aile` | GEÇTİ | 0.00 |
| `E_Istatistik.test_hipotez_basina_delta_hp5_goreli` | GEÇTİ | 0.01 |
| `E_Istatistik.test_holm_bilinen_ornek` | GEÇTİ | 0.00 |
| `E_Istatistik.test_seed_sayisi_guc_kurali` | GEÇTİ | 0.00 |
| `E_Istatistik.test_t_dagilimi_kapali_bicimler` | GEÇTİ | 0.00 |
| `E_Istatistik.test_test_metrigi_reddedilir` | GEÇTİ | 0.00 |
| `E_Istatistik.test_wilcoxon_kesin_elle` | GEÇTİ | 0.00 |
| `F_Pareto.test_cephe_bilinen_kume` | GEÇTİ | 0.00 |
| `F_Pareto.test_eksenler_ve_csv` | GEÇTİ | 0.03 |
| `F_Pareto.test_log_yamuk_alan` | GEÇTİ | 0.00 |
| `F_Pareto.test_sabit_butce_kesiti` | GEÇTİ | 0.00 |
| `G_EkBaslangic.test_butce_sayimi_degismez` | GEÇTİ | 0.10 |
| `G_EkBaslangic.test_deneme0_B0_deneme1_donmus_konfig` | GEÇTİ | 0.06 |
| `G_EkBaslangic.test_donmus_B0_ile_ozdes_ise_yeniden_eklenmez` | GEÇTİ | 0.20 |
| `G_EkBaslangic.test_kesinti_sonrasi_ek_deneme_ayni` | GEÇTİ | 0.13 |
| `G_EkBaslangic.test_rc_sifir` | GEÇTİ | 0.00 |
| `G_EkBaslangic.test_surdurmede_farkli_deger_rc2` | GEÇTİ | 0.27 |
| `G_EkBaslangic.test_uzay_disi_ve_aralik_disi_rc2` | GEÇTİ | 0.21 |
| `H_Aktarim.test_aktarim_bellek_uygunluk_geri_cekilme` | GEÇTİ | 0.15 |
| `H_Aktarim.test_b2_aktarim_hedef_veri_tiny` | GEÇTİ | 0.08 |
| `H_Aktarim.test_hatalar` | GEÇTİ | 0.11 |
| `H_Aktarim.test_hedef_val_reddi` | GEÇTİ | 0.05 |
| `H_Aktarim.test_pareto_aktarim_satirlari_epoch_ve_hyp` | GEÇTİ | 0.11 |
| `I_B2HedefMaske.test_aktarim_maskeli_donmusu_okur` | GEÇTİ | 0.05 |
| `I_B2HedefMaske.test_dosyalar_maskeli_db_dolu` | GEÇTİ | 0.18 |
| `I_B2HedefMaske.test_gercek_komut_konsol_maske` | GEÇTİ | 0.00 |
| `J_UzayTur2.test_cli_uzay` | GEÇTİ | 2.31 |
| `J_UzayTur2.test_ek_baslangic_donmus_uzayla_dogrulanir` | GEÇTİ | 0.05 |
| `J_UzayTur2.test_head_lr_ust_formulu` | GEÇTİ | 0.00 |
| `J_UzayTur2.test_hedef_genisletme_kurali` | GEÇTİ | 0.00 |
| `J_UzayTur2.test_kapsama` | GEÇTİ | 0.00 |
| `J_UzayTur2.test_surucu_ayarlar_ve_surdurme` | GEÇTİ | 5.41 |
| `J_UzayTur2.test_varsayilan_eski_uzay_birebir` | GEÇTİ | 0.00 |

Not: C_B2TPE.setUpClass dört sahte çalışmayı (A, B, C-kesintili+sürdürme, D) kurar; G_EkBaslangic.setUpClass dört sahte çalışmayı (E1, E2 --ek-baslangic, E3 kesintili+sürdürme, E4 donmuş=B0) kurar; süreleri sınıfın ilk testine yansır. H_Aktarim: b2_aktarim.py komut üreticisi (SAHTE kalibrasyon; WS/kuyruk ve WS/runs'a yazılmadığı her testte denetlenir). n_dev_say testleri ayrı koşucudadır (test_n_dev.py) ve bu dosyanın sonuna bölüm olarak eklenir.

## n_dev_say testleri (test_n_dev.py)

Koşu: 2026-10-19T22:07:22 · `CUDA_VISIBLE_DEVICES="" $PY scripts/testler/test_n_dev.py` (BelowNormal, 2 iş parçacığı; geçici sahte runs ağacı) · python 3.11.17 · torch içe aktarıldı mı: **False** · toplam süre 5.6 sn

**Özet:** testsRun=21, failures=0, errors=0, skipped=0

| Test | Durum | Süre (sn) |
|---|---|---|
| `A_NDevSayim.test_arguman_hatalari_rc2` | GEÇTİ | 0.00 |
| `A_NDevSayim.test_bitissiz_acik_uclu` | GEÇTİ | 0.02 |
| `A_NDevSayim.test_cli_ciktilar_ve_pareto_pay_uyumu` | GEÇTİ | 0.80 |
| `A_NDevSayim.test_g_atama_sure_gecersiz` | GEÇTİ | 0.00 |
| `A_NDevSayim.test_gpu_sa_ve_dev_sureler` | GEÇTİ | 0.00 |
| `A_NDevSayim.test_her_dislama_nedeni` | GEÇTİ | 0.00 |
| `A_NDevSayim.test_kural_parametreleri_ve_ozellestirme` | GEÇTİ | 0.04 |
| `A_NDevSayim.test_n_dev_ve_sayilan_kume` | GEÇTİ | 0.00 |
| `A_NDevSayim.test_tekrar_dahil_ve_bayrak` | GEÇTİ | 0.00 |
| `A_NDevSayim.test_torch_ice_aktarilmadi` | GEÇTİ | 0.00 |
| `A_NDevSayim.test_uyarilar` | GEÇTİ | 0.00 |
| `B_NDevTestKilidi.test_dislanan_adli_ve_cokmus_kosumda_da_rc3` | GEÇTİ | 0.11 |
| `B_NDevTestKilidi.test_pencere_disi_test_ve_cifar10_replikasyon_rc0` | GEÇTİ | 0.15 |
| `B_NDevTestKilidi.test_pencere_icinde_test_metrigi_rc3` | GEÇTİ | 0.11 |
| `C_GAtamaEsik.test_esik_alti_uyari_oneksiz_ustu_onekli` | GEÇTİ | 0.79 |
| `D_EkDahilKAL2.test_dislamalar` | GEÇTİ | 0.00 |
| `D_EkDahilKAL2.test_ek_dahil_test_kilidi_rc3` | GEÇTİ | 0.08 |
| `D_EkDahilKAL2.test_g_atamasi_ve_pareto_uyumu` | GEÇTİ | 0.75 |
| `D_EkDahilKAL2.test_kapali_eski_kural` | GEÇTİ | 0.07 |
| `D_EkDahilKAL2.test_sayim_ve_bayrak` | GEÇTİ | 0.00 |
| `D_EkDahilKAL2.test_uyari_yok` | GEÇTİ | 0.00 |

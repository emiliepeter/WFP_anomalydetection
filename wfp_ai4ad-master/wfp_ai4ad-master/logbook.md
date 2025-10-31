# Logbook

This logbook is intending to track progress, experiments, and notes.

**Date:** September 1, 2025  
**Task:** AI for Anomaly Detection  
**Details:** Autoencoder machine learning model  
**Author:** Carmen MISA MOREIRA

## Deliverables

### 2025-09-01 | v0.1
**Task:** Autoencoder baseline model  
**Details:** This version uses dataset v1 with 20 features    
**Next Steps:** Improve model performance and use dataset v2 with 100 features  

---

## Experiment Log - v1

| Date       | ID      | Description                   | Parameters                                                    | Results                                                               | Next steps |
|------------|---------|-------------------------------|---------------------------------------------------------------|-----------------------------------------------------------------------| ---------- |
| 2025-08-29 | EXP-001 | Baseline autoencoder training | epochs=30, hidden_dims=(128, 64),  latent_dim=16, dropout 0.3 | Samples 67092, 87368 dominates / degrades performance. MSE(30)=0.0349 | Remove samples 67092, 87368 from training |
| 2025-08-29 | EXP-002 | Removed samples 67092, 87368  | epochs=30, hidden_dims=(128, 64),  latent_dim=16, dropout 0.3 | Now more equilibrated plots but bad performance. MSE(30)=0.0860       | Increase parameters: epochs, latent_dim |
| 2025-08-29 | EXP-003 | Increased epochs, latent_dim  | epochs=50, hidden_dims=(128, 64),  latent_dim=32, dropout 0.3 | Increase training improves performance. MSE(50)=0.0679                | Increase parameters: latent_dim         |
| 2025-08-30 | EXP-004 | Increased latent_dim          | epochs=50, hidden_dims=(128, 64),  latent_dim=64, dropout 0.3 | Increase latent_dim seems to not improve performance. MSE(50)=0.0686  | Increase AE compresion: hidden_dims=(256, 128), latent_dim=16 |
| 2025-09-01 | EXP-005 | Increased AE compression      | epochs=50, hidden_dims=(256, 128), latent_dim=16, dropout 0.3 | Increase AE compression improves performance. MSE(50)=0.0347          | By default MSE Loss is used, try MAE L1 Loss |
| 2025-09-01 | EXP-006 | Used MAE L1 loss criterion    | epochs=50, hidden_dims=(256, 128), latent_dim=16, dropout 0.3 | MAE L1(50)=0.1051                                                     | Try MAE Hubber (Smooth L1) Loss criterion    |
| 2025-09-01 | EXP-007 | Used MAE Huber loss criterion | epochs=50, hidden_dims=(256, 128), latent_dim=16, dropout 0.3 | Hubber Smooth L1(50)=0.0159                                           | Add bool features (3) to pipeline processing |
| 2025-09-01 | EXP-008 | Allowed 3 new features (bool) | epochs=50, hidden_dims=(256, 128), latent_dim=16, dropout 0.3 | Now, input_dim=22 numerical features. Hubber Smooth L1(50)=0.0186     | Remove AVG_REGISTRATION_GAP_DAYS feature from training, it dominates and is not related to HH sizes |
| 2025-09-02 | EXP-009 | Removed AVG_REGISTRATION_GAP_DAYS | epochs=50, hidden_dims=(256, 128), latent_dim=16, dropout 0.3 | The model flags anomalies better, focusing on HH sizes. Hubber Smooth L1(50)=0.0167 | Remove more "unrelated" HH sizes features |
| 2025-09-02 | EXP-010 | Removed DUMMY_RATIO, DEACTIVATED_RATIO, REGISTRATION_SPAN_DAYS, FUTURE_REGISTRATION_COUNT, HOUSEHOLD_REFUGEE_STATUS, HOUSEHOLD_STATUS, TIME_SINCE_REGISTRATION_DAYS, DUPLICATE_RATIO, AVG_REGISTRATION_GAP_DAYS | epochs=50, hidden_dims=(256, 128), latent_dim=16, dropout 0.3 | Now, more focus on HH sizes. Hubber Smooth L1(50)=0.0081 | TBD |
------------

## Experiment Log - v2

| Date       | ID      | Description                   | Parameters                                                    | Results                                                               | Next steps |
|------------|---------|-------------------------------|---------------------------------------------------------------|-----------------------------------------------------------------------| ---------- |
| 2025-09-30 | EXP-001 | Baseline autoencoder training | epochs=50, hidden_dims=(256, 128), latent_dim=16, dropout 0.3 | Samples 62858, 74870, 82358, 67756 dominates / degrades performance. MSE(50)=0.1328 | Remove samples 62858, 74870, 82358, 67756 from training |
| 2025-09-30 | EXP-002 | Removed 4 dominant samples    | epochs=50, hidden_dims=(256, 128), latent_dim=16, dropout 0.3 | MSE(50)=0.1331       |        |
| 2025-09-30 | EXP-003 |         |         |        |        |
| 2025-09-30 | EXP-004 |         |         |        |        |
| 2025-09-30 | EXP-005 |         |         |        |        |
| 2025-09-30 | EXP-006 |         |         |        |        |
| 2025-09-30 | EXP-007 |         |         |        |        |

------------

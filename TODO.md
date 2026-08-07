# TODO — Rank 1 Push: Feature Pruning + 10-Fold Rank-Averaging Ensemble

## Goals
- Target FINAL OOF ROC-AUC > 0.970 and Rank 1 leaderboard performance.
- Two-pass feature-importance pruning, 10-Fold Stratified CV, tuned
  LightGBM + XGBoost, Rank Averaging (0.70 lgb / 0.30 xgb) post-processing.

## Steps
- [x] 1. Config: `N_FOLDS = 10`, `EARLY_STOPPING_ROUNDS = 100`,
       rank blend weights `{lgb: 0.70, xgb: 0.30}`, feature keep ratio 0.70.
- [x] 2. Feature Engineering Cleanup:
       - Dropped noisy per-column `log1p_`/`sqrt_`/`ratio_` explosion.
       - Added frequency encoding for categoricals (`freq_<col>`).
       - Added grouped aggregations: mean/std of screen-time metrics by
         `gender`, `stress_level`, `academic_work_impact`
         (`grpmean_<num>_by_<cat>`, `grpstd_<num>_by_<cat>`).
       - Retained existing leak-free OOF target encoding.
- [x] 3. Tuned models: `learning_rate = 0.015`, early stopping `= 100`,
       lower `num_leaves`/`max_depth`, tighter `colsample_bytree`/`subsample`,
       `min_child_samples`/`min_child_weight` to prevent overfit at 10 folds.
- [x] 4. Pass 1 (pruning): LGBM gain ranking (`--light` uses 2 folds,
       full run uses 5 folds) -> keep top 70% highest-gain features,
       drop low-gain noise.
- [x] 5. Pass 2 (final): 10-Fold Stratified CV retrain of tuned
       LightGBM + XGBoost on the pruned feature set.
- [x] 6. Rank Averaging & Percentile Scaling:
       - Convert each model preds to percentile rank (`rankdata/len`).
       - Blend ranks: `0.70 * LightGBM_rank + 0.30 * XGBoost_rank`.
- [x] 7. Export to `submissions/final_submission_rank1_push.csv`.
- [x] 8. Keep `RitsuPipelineAgent` running seamlessly on top-risk rows.
- [x] 9. Verify syntax (`python -m py_compile pipeline.py`) -> COMPILE_OK.
       Smoke test confirmed Pass-1 fold AUC = 0.96173 and the full
       Pass-1 -> prune -> Pass-2 -> rank-average -> submission flow.

## Run Notes
- Data: 691,369 train x 14 cols | test 296,302 x 13 cols.
- Feature engineering produces 66 model features (numeric + freq + grp + *_te).
- Tuned LR=0.015 models are slow on this large dataset (~100s+ per fold);
  full 10-fold x 3-seed run is expected to take a long time.
- To run the full production push:
  `python pipeline.py --folds 10 --seeds 3 --models lgb,xgb`

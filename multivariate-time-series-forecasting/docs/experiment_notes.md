# Experiment provenance and reproducibility notes

- V1, V2 and V3 correspond to original Praix.py, Praix-1.py and Praix-2.py respectively. The executable model class bodies were identical after removing documentation and comments. The shared models module preserves their computational logic; three independent entry points preserve the feature variants.
- The historical directories contain the original prediction and metric spreadsheets without modification. Original Figure_1..4, Figure_1-1..4-1, and Figure_1-2..4-2 are grouped by inferred suffix correspondence. Exact plot/model-run provenance was not recorded.
- Four identical renamed copies of the V1 local plots were excluded, as were the duplicate raw workbook, source PDFs, draft report, proposal/reviews, course slides and checkpoints. The original course-specific report remains in the previous private archive; its claims and historical date descriptions are not contemporary validation.
- The saved historical V1 and V2 predictions each contain 7,005 rows; V3 contains 6,986 rows. On the common timestamps, all three true target arrays match exactly. The metric audit compares original workbooks with numerically recalculated MAE, RMSE, MAPE and R²; the V3 original metric table is inconsistent. The corrected full-week files use an exclusive June 8 end boundary.
- The aligned protocol fits scaling on the training period and uses a common test boundary. No new benchmark results are included. The quick run uses only the first 1,536 source observations and does not cover the June local window.
- For rigorous future work: use held-out validation for model selection, repeated seeds with variability reported, and simple persistence baselines; consider time-zone-aware lag construction and forecast-available weather covariates. No unperformed experiments are claimed.

## Verification

All Python files passed syntax compilation. Six unit tests passed; the PyTorch forward/backward test was skipped because PyTorch was not installed in the verification environment. All three original workbooks-based data pipelines were executed for both aligned and legacy modes: aligned test counts are 6,986 for all versions; legacy counts are 7,005 / 7,005 / 6,986. Historical metrics were recomputed successfully. Full training was not executed.

# Experiment provenance and reproducibility notes

- V1, V2 and V3 correspond to original Praix.py, Praix-1.py and Praix-2.py respectively. The executable model class bodies were identical after removing documentation and comments. The shared models module preserves their computational logic; three independent entry points preserve the feature variants.
- The historical directories contain the original prediction and metric spreadsheets without modification. Original Figure_1..4, Figure_1-1..4-1, and Figure_1-2..4-2 are grouped by inferred suffix correspondence. Exact plot/model-run provenance was not recorded.
- Four identical renamed copies of the V1 local plots were excluded, as were the duplicate raw workbook, source PDFs, draft report, proposal/reviews, course slides and checkpoints. The original course-specific report remains in the previous private archive; its claims and historical date descriptions are not contemporary validation.
- The saved historical V1 and V2 predictions each contain 7,005 rows; V3 contains 6,986 rows. On the common timestamps, all three true target arrays match exactly. The metric audit compares original workbooks with numerically recalculated MAE, RMSE, MAPE and R²; the V3 original metric table is inconsistent. The corrected full-week files use an exclusive June 8 end boundary.
- The aligned protocol fits scaling on the training period and uses a common test boundary. No new benchmark results are included. The quick run uses only the first 1,536 source observations and does not cover the June local window.
- For rigorous future work: use held-out validation for model selection, repeated seeds with variability reported, and simple persistence baselines; consider time-zone-aware lag construction and forecast-available weather covariates. No unperformed experiments are claimed.

## Verification

All Python files passed syntax compilation. Six unit tests passed; the PyTorch forward/backward test was skipped because PyTorch was not installed in the verification environment. All three original workbooks-based data pipelines were executed for both aligned and legacy modes: aligned test counts are 6,986 for all versions; legacy counts are 7,005 / 7,005 / 6,986. Historical metrics were recomputed successfully. Full training was not executed.


## Training details

- Original model settings: 40 epochs, batch size 32, hidden size 128, Adam learning rate 0.001, joint P/Q MSE, chronological 80/20 split. LSTM/GRU use single-layer recurrent networks; NARX is a flattened-window MLP; TCN uses three residual dilated blocks (1, 2, 4).
- The default aligned protocol fits MinMaxScaler only on training rows and uses the original V3 split boundary. V1/V2 have more training targets than V3. Legacy mode (--protocol legacy) preserves variant-specific splits and full-dataset scaling, which leaks future distribution information; use only for historical comparison. Original weight initialization was not recorded.
- Historical common test interval: 2022-05-20 05:45 to 2022-08-01 00:00. Original training boundaries differ slightly. Stored predictions are exploratory single runs, not new benchmarks or evidence of statistical significance. Original plot-to-version correspondence is inferred from suffixes; verified quantitative comparisons use stored predictions.
- Aligned June 1–7 includes all 672 timestamps; legacy includes 577. Forecasts use observed historical P/Q, not recursive multi-step predictions. For deployment weather covariates must be available by forecast time. The 96-row lag is not guaranteed to align with previous-day wall-clock timestamps across DST; acquisition row order is retained.
- MAE, RMSE, MAPE (%) and R² are calculated after inverse scaling. New runs write predictions.csv, metrics.csv, run_config.json and plots to results/runs/<protocol>/<version>/; quick runs use results/runs/quick/<version>/. Repeated runs replace their own outputs, not historical artifacts. Use --output-dir to retain multiple runs.
- Python 3.10/3.11 recommended. Use --help for available options, --device cuda with compatible GPU PyTorch, --save-weights for optional checkpoints, python -m src.audit to recalculate historical results, and python -m unittest discover -s tests -v for tests. Optional synthetic smoke-test inputs: python -m src.demo_data.
- The project author indicated that the original UNT data may be shared. No software/data license is asserted. Course report, third-party reference PDFs and checkpoints are excluded.

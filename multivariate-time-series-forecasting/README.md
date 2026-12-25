# Multivariate Time-Series Forecasting

A PyTorch comparison of four sequence regression models for 15-minute, multivariate forecasting of building electricity demand. This SMU course project uses historical real and reactive power, outdoor temperature, and academic-calendar features from a university building. The method is transferable to other energy, industrial, and computing workloads.

**Author:** Fengqi Gao · Coursework project (Adaptive Algorithms for Machine Learning)

## Models and experiment versions

The task is one-step-ahead prediction of two outputs, real power (kW) and reactive power (kVAr), from the previous 16 observations (four hours). Each version independently trains LSTM, GRU, NARX-inspired MLP, and TCN models.

| Version | Features | Input shape | Source entry point |
|---|---|---|---|
| 1.0 | P, Q, class status, temperature | 16 × 4 | [forecasting_v1.py](forecasting_v1.py) |
| 2.0 | V1 + season | 16 × 5 | [forecasting_v2.py](forecasting_v2.py) |
| 3.0 | V2 + a four-hour window 96 observations earlier | 16 × 10 | [forecasting_v3.py](forecasting_v3.py) |

The model architectures are unchanged from the original coursework: single-layer LSTM/GRU with a regression head, a flattened-window MLP (NARX-inspired, not a recurrent NARX implementation), and a residual TCN with three dilated blocks (1, 2, 4). The two targets are predicted jointly using MSE loss and Adam. The original default settings are 40 epochs per model, batch size 32, hidden size 128, learning rate 0.001, and a chronological 80/20 split.

## Historical results

The table below was recalculated from the **stored predictions**, restricted to 6,986 common valid timestamps (May 20, 2022 05:45 – August 1, 2022 00:00). These are historical runs, not results of the refactored pipeline. The original per-version training boundaries differ slightly.

| Model | V1 P RMSE (kW) | V2 P RMSE (kW) | V3 P RMSE (kW) | V1 Q RMSE (kVAr) | V2 Q RMSE (kVAr) | V3 Q RMSE (kVAr) |
|---|---:|---:|---:|---:|---:|---:|
| LSTM | 17.162 | **15.647** | 18.057 | 3.919 | **3.795** | 4.029 |
| GRU | 15.902 | 15.903 | 15.933 | 3.986 | 4.069 | 4.063 |
| NARX | 16.506 | 19.231 | 17.467 | 3.979 | 4.156 | 3.920 |
| TCN | 16.733 | 16.586 | 17.774 | 4.128 | 4.353 | 4.446 |

![Historical common-period RMSE comparison](results/summary/common_test_rmse.png)

The stored V2 LSTM results have the lowest P and Q RMSE among these runs. Adding inputs does not uniformly improve all models. The historical results are exploratory single runs, not evidence of statistically significant improvements. No fresh training results are claimed.

See [common-period metrics](results/historical/common_test_metrics.csv) and [metric audit](results/historical/metric_audit.csv). V1 and V2 original metric workbooks match their saved predictions to floating-point precision; the V3 workbook does not. The original V3 metric file is preserved as archival material and the recomputed files are the verified source for the table above.

Each version includes four original plot files (short interval and full test period, for each target) in [V1 figures](results/historical/v1/figures/), [V2 figures](results/historical/v2/figures/), and [V3 figures](results/historical/v3/figures/). The plot-to-version mapping follows the original filename suffixes, not verified run metadata. The figures are archival; the recalculated tables above are the verified quantitative source.

**V2: original short-interval real-power comparison**

![Original V2 short-interval real power forecast](results/historical/v2/figures/local_real.png)

**V2: original full-test real-power comparison**

![Original V2 full-test real power forecast](results/historical/v2/figures/full_test_real.png)

## Quick start

Python 3.10 or 3.11 recommended. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

The two original input workbooks are included in `data/` (see [data format](data/README.md)). No additional data download is required. An optional synthetic smoke-test dataset can also be generated:

```bash
python -m src.demo_data
python -m src.train --version all --quick --data-dir data/demo --output-dir results/runs/synthetic_demo --device cpu
```

Synthetic demo outputs are not benchmark results.

```bash
# Quick smoke training: first 1,536 rows, one epoch per model (not benchmark)
python -m src.train --version v2 --quick --device cpu

# Train all four models using the full original dataset and aligned split
python forecasting_v1.py --benchmark
python forecasting_v2.py --benchmark
python forecasting_v3.py --benchmark

# Run all three versions in sequence; optionally save model weights
python -m src.train --version all --benchmark --save-weights

# Original preprocessing and per-version split (for historical comparison only)
python forecasting_v2.py --protocol legacy --benchmark

# Recalculate historical results using the included prediction workbooks (no PyTorch training)
python -m src.audit

# Run tests
python -m unittest discover -s tests -v
```

Use `--models LSTM GRU`, `--epochs 10`, `--device cuda`, `--data-dir path/to/data`, or `--output-dir path/to/results` as needed. The program auto-selects CUDA when available; CUDA-compatible PyTorch must be installed for GPU training. Use `--help` for all options. Checkpoints are optional and the scaler parameters are written into the run configuration. Exact repeatability across hardware/PyTorch versions is not guaranteed.

## Evaluation protocol

- **Aligned (default):** the test boundary is obtained from the original V3 sequence-based 80/20 split; all three variants use that common target boundary. MinMaxScaler is fitted exclusively on source rows preceding the first test target. The three training windows use all available historical data for their specific variant, so V1/V2 have more training targets than V3.
- **Legacy:** preserves the original per-version 80/20 split after windowing and fits MinMaxScaler on the full dataset. This uses future distribution information, so it is not recommended for a leakage-safe benchmark. A seed is added in the refactor; original model weight initialization was not recorded. Legacy results may therefore differ from archived results.
- In aligned mode the June 1–7 local window includes the entire seventh day (672 samples in the archived full test set). In legacy mode it ends at midnight at the start of June 7 (577 samples).
- These are one-step forecasts using observed historical P/Q, not recursive forecasts of the entire test period. The daily temperature feature is treated as available as in the original dataset; operational deployment should use only weather information available at prediction time.
- The input data spans one year (August 2021–August 2022). The source local timestamps have an overlap and a gap consistent with daylight-saving changes. Acquisition row order is preserved; the 96-row lag is not a guarantee of exact previous-day wall-clock alignment at transitions.
- MAE, RMSE, MAPE (%), and R² are calculated in original units after inverse scaling. Full test periods are about 73 days, not one year.

Each new run writes `predictions.csv`, `metrics.csv`, `run_config.json`, and figures to `results/runs/<protocol>/<version>/` (quick runs use `results/runs/quick/<version>/`). A repeated run to the same path replaces new-run outputs; use a separate output directory to retain multiple experiments. Historical outputs are not overwritten by training.

## Repository structure

```text
forecasting_v1.py / forecasting_v2.py / forecasting_v3.py
src/
  data.py          # Excel ingestion, features, scaling, sequence windows
  models.py        # Original model architectures
  train.py         # Configurable training and prediction pipeline
  evaluation.py    # Metrics and visualization
  audit.py         # Historical prediction/metric consistency checks
  demo_data.py     # Explicitly synthetic smoke-test inputs
data/
  README.md        # Data format and source notes
results/
  historical/      # Archived metrics, prediction tables, and plots
docs/
  experiment_notes.md
tests/
  test_forecasting.py
```

## Data and publication

This is a coursework project, not a peer-reviewed paper. The repository includes the two original UNT input workbooks, timestamped historical predictions, original plots, aggregate evaluation outputs, and source code. The project author has indicated that the UNT data can be shared. Source calendar/weather PDFs, the original course report, third-party reference PDFs, and model checkpoints are not included in this distribution. No software/data license is asserted.

See [experiment notes](docs/experiment_notes.md) for provenance and limitations.

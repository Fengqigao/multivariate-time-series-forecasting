# Multivariate Time-Series Forecasting

A PyTorch project comparing **LSTM, GRU, NARX-inspired MLP and TCN** for 15-minute building electricity demand forecasting using real-world UNT data.

## Experiments

Predict real power (kW) and reactive power (kVAr) one step ahead from 16 historical observations (4 hours).

| Version | Input features | Input shape |
|---|---|---|
| [V1.0](forecasting_v1.py) | Power, class status, temperature | 16 × 4 |
| [V2.0](forecasting_v2.py) | V1 + season | 16 × 5 |
| [V3.0](forecasting_v3.py) | V2 + previous-day window | 16 × 10 |

## Dataset

- **Source:** University of North Texas campus building
- **Period:** August 2021 – August 2022
- **Records:** 35,040 at 15-minute resolution
- **Files:** [Power measurements](data/Union2021-2022.xlsx) and [Calendar and weather](data/UNT%20Class%20status%20with%20temp.xlsx)

## Results

Historical predictions evaluated over 6,986 common test timestamps. V2 LSTM achieved the lowest RMSE: **15.647 kW** (real power) and **3.795 kVAr** (reactive power). Additional features did not consistently improve performance.

![RMSE comparison](results/summary/common_test_rmse.png)

**V2 forecast:**

![Real power forecast comparison](results/historical/v2/figures/local_real.png)

[Detailed metrics](results/historical/common_test_metrics.csv) · [All results and figures](results/historical/) · [Experiment notes](docs/experiment_notes.md)

## Quick Start

```bash
pip install -r requirements.txt

# Quick test
python -m src.train --version v2 --quick

# Full experiments (all four models, all three versions)
python -m src.train --version all --benchmark
```

The included dataset requires no additional download. CPU/GPU selection is automatic. New predictions, metrics and plots are saved under `results/runs/`.

## Repository

```text
forecasting_v1.py / forecasting_v2.py / forecasting_v3.py
src/       # Models, data processing, training and evaluation
data/      # Original datasets
results/   # Predictions, metrics and figures
docs/      # Experiment details
tests/     # Unit tests
```

**Author:** Fengqi Gao | SMU coursework project – Adaptive Algorithms for Machine Learning

"""Metrics and plots for exported forecast tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score

MODELS = ("LSTM", "GRU", "NARX", "TCN")
TARGETS = {"Real": "Real_kW", "Reactive": "Reactive_kVAr"}


def local_mask(timestamps, legacy=False):
    end = pd.Timestamp("2022-06-07" if legacy else "2022-06-08")
    dates = pd.to_datetime(timestamps)
    return (dates >= pd.Timestamp("2022-06-01")) & ((dates <= end) if legacy else (dates < end))


def metrics_table(frame, models=MODELS, legacy=False, full_only=False):
    periods = [("full_test", np.ones(len(frame), dtype=bool))]
    if not full_only:
        mask = local_mask(frame["Timestamp"], legacy)
        if mask.sum() >= 2:
            periods.append(("2022-06-01~2022-06-07", mask))
    rows = []
    for period, mask in periods:
        for target, suffix in TARGETS.items():
            actual = frame.loc[mask, f"True_{suffix}"]
            for model in models:
                pred = frame.loc[mask, f"{model}_Pred_{suffix}"]
                rows.append({"Model": model, "Target": target, "Period": period,
                             "MAE": mean_absolute_error(actual, pred),
                             "RMSE": np.sqrt(mean_squared_error(actual, pred)),
                             "MAPE(%)": mean_absolute_percentage_error(actual, pred)*100,
                             "R2": r2_score(actual, pred)})
    return pd.DataFrame(rows)


def save_plots(frame, output_dir: Path, models=MODELS, legacy=False):
    """Generate four non-interactive figures where the requested date range exists."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output_dir.mkdir(parents=True, exist_ok=True)
    periods = [("full_test", frame),
               ("local", frame.loc[local_mask(frame["Timestamp"], legacy)])]
    for period, sub in periods:
        if sub.empty:
            continue
        for target, suffix in TARGETS.items():
            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(sub["Timestamp"], sub[f"True_{suffix}"], color="black", label="Measured", lw=1)
            for model in models:
                ax.plot(sub["Timestamp"], sub[f"{model}_Pred_{suffix}"], label=model, lw=0.9, alpha=0.8)
            ax.set(title=f"15-minute {target.lower()} power forecast — {period.replace('_', ' ')}",
                   xlabel="Time", ylabel="Power (kW)" if target == "Real" else "Power (kVAr)")
            ax.legend(ncol=min(len(models)+1, 5))
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(output_dir / f"{period}_{target.lower()}.png", dpi=150)
            plt.close(fig)

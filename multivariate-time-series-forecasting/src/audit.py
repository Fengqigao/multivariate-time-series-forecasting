"""Recompute historical metrics without training or loading model weights."""
from pathlib import Path
import numpy as np
import pandas as pd

from .evaluation import metrics_table, MODELS, TARGETS

ROOT = Path(__file__).resolve().parents[1]


def main():
    root = ROOT / "results" / "historical"
    frames, checks, aligned = {}, [], []
    keys = ["Model", "Target", "Period"]
    metrics = ["MAE", "RMSE", "MAPE(%)", "R2"]
    for version in ("v1", "v2", "v3"):
        folder = root / version
        frame = pd.read_excel(folder / "predictions.xlsx")
        frame["Timestamp"] = pd.to_datetime(frame["Timestamp"])
        if frame.Timestamp.duplicated().any():
            raise ValueError(f"Duplicate prediction timestamps in {version}")
        frames[version] = frame.set_index("Timestamp")
        recomputed = metrics_table(frame, legacy=True)
        recomputed.to_csv(folder / "metrics_recomputed_legacy.csv", index=False)
        metrics_table(frame).to_csv(folder / "metrics_recomputed_full_week.csv", index=False)
        original = pd.read_excel(folder / "metrics_original.xlsx")
        check = original.merge(recomputed, on=keys, suffixes=("_original", "_recomputed"), validate="one_to_one")
        if len(check) != len(original) or len(check) != len(recomputed):
            raise ValueError(f"Metric rows do not match for {version}")
        for col in metrics:
            check[col+"_abs_diff"] = abs(check[col+"_original"] - check[col+"_recomputed"])
        check.insert(0, "Version", version)
        checks.append(check)
    pd.concat(checks, ignore_index=True).to_csv(root / "metric_audit.csv", index=False)
    common = frames["v1"].index.intersection(frames["v2"].index).intersection(frames["v3"].index).sort_values()
    for version, frame in frames.items():
        subset = frame.loc[common]
        for suffix in TARGETS.values():
            np.testing.assert_allclose(subset[f"True_{suffix}"], frames["v1"].loc[common, f"True_{suffix}"])
        table = metrics_table(subset.reset_index(), full_only=True)
        table.insert(0, "Version", version)
        table["Samples"] = len(common)
        table["Start"] = common.min()
        table["End"] = common.max()
        aligned.append(table)
    pd.concat(aligned, ignore_index=True).to_csv(root / "common_test_metrics.csv", index=False)
    for check in checks:
        maxdiff = check[[c for c in check if c.endswith("_abs_diff")]].max().max()
        print(f"{check.Version.iloc[0]}: maximum absolute metric difference = {maxdiff:.9g}")
    print(f"Common test points: {len(common)}, {common.min()} to {common.max()}")


if __name__ == "__main__":
    main()

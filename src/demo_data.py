"""Generate explicitly synthetic data for demonstration only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import REAL, REACTIVE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2022-05-20", periods=96*16, freq="15min")
    hours = dates.hour.to_numpy() + dates.minute.to_numpy()/60
    workday = (dates.dayofweek < 5).astype(float)
    rng = np.random.default_rng(42)
    pattern = np.maximum(0, np.sin((hours-6)*np.pi/14))
    p = 100 + 60*pattern*workday + rng.normal(0, 3, len(dates))
    q = 25 + 0.18*p + rng.normal(0, 1, len(dates))
    pd.DataFrame({"Timestamp":dates, REAL:p, REACTIVE:q}).to_excel(
        args.output_dir / "Union2021-2022.xlsx", index=False)
    days = pd.date_range(dates[0].normalize(), dates[-1].normalize(), freq="D")
    pd.DataFrame({"Date":days, "Class Status":(days.dayofweek<5).astype(int),
                  "Temp_F":75+4*np.sin(np.arange(len(days))/3),
                  "Season":"Spring"}).to_excel(args.output_dir / "UNT Class status with temp.xlsx", index=False)
    print(f"SYNTHETIC DEMO ONLY: {args.output_dir}. Not real measurements or benchmark data.")


if __name__ == "__main__":
    main()

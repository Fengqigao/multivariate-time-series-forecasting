"""Read the original workbooks and construct chronological forecasting windows."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

REAL = "Union.Electrical Demand Real Power(kW)"
REACTIVE = "Union.Electrical Demand Reactive Power(kVAr)"
BASE_FEATURES = [REAL, REACTIVE, "Class Status", "Temp_F"]
SEASON_MAPPING = {"Winter": 0, "Spring": 1, "Summer": 2, "Autumn": 3}
VERSIONS = ("v1", "v2", "v3")
LOOK_BACK = 16
DAY_LAG = 96


def load_data(data_dir: Path, version: str):
    """Preserve source row order, including the daylight-saving transition."""
    if version not in VERSIONS:
        raise ValueError(f"Unknown version: {version}")
    union = pd.read_excel(data_dir / "Union2021-2022.xlsx")
    status = pd.read_excel(data_dir / "UNT Class status with temp.xlsx")
    # Accept the duplicate workbook's alternative column spelling, if supplied.
    union = union.rename(columns={"Union.Electrical Demand Reactive Power (kVAr)": REACTIVE})
    union["Timestamp"] = pd.to_datetime(union["Timestamp"], errors="coerce")
    union = union.dropna(subset=["Timestamp"]).reset_index(drop=True)
    union["Date"] = union["Timestamp"].dt.date
    status["Date"] = pd.to_datetime(status["Date"]).dt.date
    features = BASE_FEATURES.copy()
    if version != "v1":
        status["Season"] = status["Season"].map(SEASON_MAPPING)
        features.append("Season")
    merged = union.merge(status, on="Date", how="left", sort=False, validate="many_to_one")
    merged["Class Status"] = merged["Class Status"].fillna(0)
    merged["Temp_F"] = merged["Temp_F"].ffill()
    if version != "v1":
        merged["Season"] = merged["Season"].fillna(0)
    values = merged[features].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite feature values remain after original missing-data handling.")
    timestamps = merged["Timestamp"].reset_index(drop=True)
    if timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
        warnings.warn("Local timestamps include a daylight-saving overlap; preserving acquisition row order.")
    return values, timestamps, features


def make_windows(values, version, look_back=LOOK_BACK, day_lag=DAY_LAG):
    """Predict the next 15-minute P/Q observation from historical measurements."""
    lag = day_lag if version == "v3" else 0
    indices = np.arange(look_back + lag, len(values))
    if len(indices) == 0:
        raise ValueError("Not enough observations to construct a window.")
    windows = np.stack([values[j-look_back:j] for j in indices])
    if lag:
        yesterday = np.stack([values[j-look_back-lag:j-lag] for j in indices])
        windows = np.concatenate((windows, yesterday), axis=2)
    return windows, values[indices, :2], indices


def prepare_data(values, version, protocol="aligned"):
    """Aligned: common chronological target cutoff and train-only scaling.

    Legacy: original per-version 80/20 sequence split and all-data scaling.
    """
    start = LOOK_BACK + (DAY_LAG if version == "v3" else 0)
    n = len(values)
    if n <= LOOK_BACK + DAY_LAG + 5:
        raise ValueError("Dataset too short for the three-version comparison.")
    if protocol == "aligned":
        first_test = LOOK_BACK + DAY_LAG + int(0.8 * (n - LOOK_BACK - DAY_LAG))
        scaler = MinMaxScaler().fit(values[:first_test])
    elif protocol == "legacy":
        first_test = start + int(0.8 * (n - start))
        scaler = MinMaxScaler().fit(values)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")
    x, y, indices = make_windows(scaler.transform(values), version)
    split = int(np.searchsorted(indices, first_test))
    return x[:split], y[:split], x[split:], y[split:], indices[split:], scaler


def inverse_targets(values, scaler):
    """Invert only the two target columns of the feature-wise MinMaxScaler."""
    padded = np.zeros((len(values), scaler.n_features_in_))
    padded[:, :2] = values
    return scaler.inverse_transform(padded)[:, :2]

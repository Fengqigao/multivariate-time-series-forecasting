"""Train and evaluate the three progressively enriched feature configurations."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd

from .data import VERSIONS, load_data, prepare_data, inverse_targets, LOOK_BACK
from .evaluation import MODELS, metrics_table, save_plots

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None, fixed_version=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if fixed_version is None:
        parser.add_argument("--version", choices=(*VERSIONS, "all"), default="v2")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--protocol", choices=("aligned", "legacy"), default="aligned")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--epochs", type=int, default=None, help="Default: 40; quick: 1.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--quick", action="store_true", help="Use 1,536 source rows, one epoch by default; not a benchmark.")
    parser.add_argument("--benchmark", action="store_true", help="Explicitly request the full default 40-epoch experiment.")
    parser.add_argument("--save-weights", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if fixed_version:
        args.version = fixed_version
    if args.quick and args.benchmark:
        parser.error("--quick and --benchmark are mutually exclusive")
    args.epochs = args.epochs if args.epochs is not None else (1 if args.quick else 40)
    if min(args.epochs, args.batch_size, args.hidden_size) <= 0 or args.lr <= 0:
        parser.error("Epochs, batch size, hidden size and learning rate must be positive.")
    args.models = list(dict.fromkeys(args.models))
    return args


def run_version(args, version):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from .models import LSTMModel, GRUModel, NARXModel, TCNModel

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    values, timestamps, features = load_data(args.data_dir, version)
    if args.quick:
        values, timestamps = values[:1536], timestamps.iloc[:1536].reset_index(drop=True)
    xt, yt, xv, yv, indices, scaler = prepare_data(values, version, args.protocol)
    frame = pd.DataFrame({"Timestamp": timestamps.iloc[indices].to_numpy(),
                          "True_Real_kW": inverse_targets(yv, scaler)[:, 0],
                          "True_Reactive_kVAr": inverse_targets(yv, scaler)[:, 1]})
    output = args.output_dir / ("quick" if args.quick else args.protocol) / version
    output.mkdir(parents=True, exist_ok=True)
    dataset = TensorDataset(torch.tensor(xt, dtype=torch.float32), torch.tensor(yt, dtype=torch.float32))
    test = DataLoader(TensorDataset(torch.tensor(xv, dtype=torch.float32)), batch_size=args.batch_size, shuffle=False)
    constructors = {"LSTM": lambda: LSTMModel(xt.shape[2], args.hidden_size, 2),
                    "GRU": lambda: GRUModel(xt.shape[2], args.hidden_size, 2),
                    "NARX": lambda: NARXModel(xt.shape[2], LOOK_BACK, 2),
                    "TCN": lambda: TCNModel(xt.shape[2], args.hidden_size, 2)}
    for name in args.models:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        generator = torch.Generator().manual_seed(args.seed)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
        model = constructors[name]().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        loss_fn = nn.MSELoss()
        for epoch in range(args.epochs):
            model.train()
            loss_sum = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(xb.to(device)), yb.to(device))
                loss.backward()
                optimizer.step()
                loss_sum += loss.item()
            if epoch == 0 or (epoch+1) % 5 == 0 or epoch+1 == args.epochs:
                print(f"{version} {name} epoch {epoch+1}/{args.epochs}: MSE={loss_sum/len(loader):.6f}")
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(xb.to(device)).cpu() for (xb,) in test]).numpy()
        pred = inverse_targets(pred, scaler)
        frame[f"{name}_Pred_Real_kW"] = pred[:, 0]
        frame[f"{name}_Pred_Reactive_kVAr"] = pred[:, 1]
        if args.save_weights:
            torch.save(model.state_dict(), output / f"{name.lower()}.pth")
    metrics = metrics_table(frame, args.models, legacy=args.protocol=="legacy")
    frame.to_csv(output / "predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    if not args.no_plots:
        save_plots(frame, output / "figures", args.models, legacy=args.protocol=="legacy")
    config = {"version": version, "protocol": args.protocol, "quick": args.quick,
              "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
              "hidden_size": args.hidden_size, "lr": args.lr, "models": args.models,
              "features": features, "input_size": xt.shape[2], "device": str(device),
              "training_samples": len(xt), "test_samples": len(xv),
              "test_start": str(frame.Timestamp.iloc[0]), "test_end": str(frame.Timestamp.iloc[-1]),
              "scaler_scale": scaler.scale_.tolist(), "scaler_min": scaler.min_.tolist()}
    (output / "run_config.json").write_text(json.dumps(config, indent=2)+"\n")
    print(metrics.to_string(index=False))
    print(f"Saved: {output}")


def main(argv=None, fixed_version=None):
    args = parse_args(argv, fixed_version)
    for version in VERSIONS if args.version == "all" else (args.version,):
        run_version(args, version)


if __name__ == "__main__":
    main()

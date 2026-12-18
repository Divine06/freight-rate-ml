"""Fit the final model on all labeled data and write the submission files.

Run: python src/predict.py
Outputs: validation_predictions.csv, outputs/december_chart_inputs.csv (filled)
"""
from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import build_features, daily_market_profile, load_frame  # noqa: E402
from model import HybridModel  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    tr = load_frame(ROOT / "data/train_test.csv")
    va = load_frame(ROOT / "data/validation.csv")
    template = pd.read_csv(ROOT / "data/validation_predictions_template.csv")
    dec = pd.read_csv(ROOT / "data/december_chart_inputs.csv")
    dec["date"] = pd.to_datetime(dec["date"])

    profile = daily_market_profile([tr, va])
    model = HybridModel().fit(build_features(tr, profile), tr["posted_rate"])

    # ---- 12,000 validation loads ----
    pred = pd.Series(model.predict(build_features(va, profile)), index=va["load_id"])
    sub = template[["load_id"]].copy()
    sub["predicted_rate"] = sub["load_id"].map(pred).round(2)
    assert sub["predicted_rate"].notna().all() and (sub["predicted_rate"] > 0).all()
    sub.to_csv(ROOT / "validation_predictions.csv", index=False)

    # ---- December chart: only the date changes ----
    # Inputs not given in the chart file are filled as follows (documented in the report):
    #  * coordinates: the city coordinates used throughout the dataset
    #  * market_index: that day's mean market_index across all validation loads
    #  * quote_signal: median over validation Dry Van loads (held constant so only date moves the line)
    coords = {}
    for role in ("pickup", "delivery"):
        g = pd.concat([tr, va]).groupby(role)[[f"{role}_lat", f"{role}_lon"]].first()
        coords[role] = g
    d = dec.copy()
    for role in ("pickup", "delivery"):
        d[f"{role}_lat"] = d[role].map(coords[role][f"{role}_lat"])
        d[f"{role}_lon"] = d[role].map(coords[role][f"{role}_lon"])
    d["market_index"] = np.nan  # -> filled with the day's mean inside build_features
    d["quote_signal"] = va.loc[va.equipment == "Dry Van", "quote_signal"].median()
    d["predicted_rate"] = model.predict(build_features(d, profile)).round(2)
    out = dec.copy()
    out["predicted_rate"] = d["predicted_rate"].values
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(OUT / "december_chart_inputs.csv", index=False)

    print("validation predictions:", sub.predicted_rate.describe().round(1).to_dict())
    print("December:", out.predicted_rate.describe().round(1).to_dict())
    print(out.predicted_rate.round(0).astype(int).tolist())


if __name__ == "__main__":
    main()

"""Time-based validation. Run: python src/validate.py"""
from __future__ import annotations

import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).parent))
from features import build_features, daily_market_profile, load_frame  # noqa: E402
from model import HybridModel, LogRateModel  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Expanding-window folds: always train on the past, validate on the next month.
FOLDS = [("2025-08-01", "2025-09-01"), ("2025-09-01", "2025-10-01"), ("2025-10-01", "2025-11-01")]


def metrics(y, p) -> dict:
    ae = np.abs(y - p)
    return {"MAE": ae.mean(), "MedAE": ae.median(), "MAPE_%": 100 * (ae / y).mean(),
            "MedAPE_%": 100 * (ae / y).median(), "WAPE_%": 100 * ae.sum() / y.sum(),
            "RMSE": float(np.sqrt(((y - p) ** 2).mean()))}


def flag_label_outliers(X, y, seeds=(0,), thresh=0.4):
    """Out-of-fold residual in log space; |resid| > thresh => suspect label."""
    resid = np.zeros(len(X))
    for tr_i, te_i in KFold(5, shuffle=True, random_state=0).split(X):
        m = HybridModel(boost=False)
        m.fit(X.iloc[tr_i], y.iloc[tr_i])
        resid[te_i] = np.log(y.iloc[te_i]) - np.log(m.predict(X.iloc[te_i]))
    return np.abs(resid) > thresh


def main():
    tr = load_frame(ROOT / "data/train_test.csv")
    va = load_frame(ROOT / "data/validation.csv")
    dec = load_frame(ROOT / "data/december_chart_inputs.csv")
    profile = daily_market_profile([tr, va])

    variants = {
        "Baseline: median $/mile by equipment": None,
        "GBM (L1 loss) + raw market_index": dict(kind="gbm", feat=dict(use_time_dev=False, use_raw_mi=True)),
        "GBM (L1 loss), no market_index": dict(kind="gbm", feat=dict(use_time_dev=False)),
        "GBM (L1 loss) + detrended market_index": dict(kind="gbm", feat=dict(use_time_dev=True)),
        "Robust log-linear only (detrended mi)": dict(kind="hybrid", boost=False, feat=dict(use_time_dev=True)),
        "Log-linear + GBM residual boost [FINAL]": dict(kind="hybrid", boost=True, feat=dict(use_time_dev=True)),
    }
    rows = []
    for name, spec in variants.items():
        for a, b in FOLDS:
            t, v = tr[tr.date < a], tr[(tr.date >= a) & (tr.date < b)]
            if spec is None:
                med = (t.posted_rate / t.distance).groupby(t.equipment).median()
                p = v.equipment.map(med) * v.distance
            else:
                Xt, Xv = build_features(t, profile, **spec["feat"]), build_features(v, profile, **spec["feat"])
                if spec["kind"] == "gbm":
                    p = LogRateModel().fit(Xt, t.posted_rate).predict(Xv)
                else:
                    p = HybridModel(boost=spec["boost"]).fit(Xt, t.posted_rate).predict(Xv)
            rows.append({"model": name, "fold": b[:7], **metrics(v.posted_rate, pd.Series(np.asarray(p), index=v.index))})
        print("done:", name, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "validation_by_fold.csv", index=False)
    summary = res.drop(columns="fold").groupby("model", sort=False).mean().round(2)
    summary.to_csv(OUT / "validation_summary.csv")
    print("\nMean over 3 forward-chaining folds (Aug, Sep, Oct 2025 each predicted from prior months):")
    print(summary.to_string())

    # Contrast with a random split (leaky for time series) using the final recipe.
    X = build_features(tr, profile)
    ps = np.zeros(len(tr))
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):
        ps[b] = HybridModel().fit(X.iloc[a], tr.posted_rate.iloc[a]).predict(X.iloc[b])
    rnd = metrics(tr.posted_rate, pd.Series(ps, index=tr.index))
    print("\nFinal recipe, random 5-fold over all months (different rows, not directly comparable):", {k: round(v, 2) for k, v in rnd.items()})
    pd.Series(rnd).round(3).to_csv(OUT / "validation_random_split.csv")

    # Label-noise audit on the full development set
    flag = flag_label_outliers(X, tr.posted_rate)
    fl = tr.assign(flagged=flag, ratio=tr.posted_rate / tr.distance)
    print(f"\nSuspect labels: {flag.sum()} of {len(tr)} ({100*flag.mean():.2f}%)")
    print(fl.groupby(fl.date.dt.to_period("M")).flagged.mean().round(4).to_dict())
    print(fl.groupby("equipment").flagged.mean().round(4).to_dict())
    fl[fl.flagged].to_csv(OUT / "suspect_label_rows.csv", index=False)


if __name__ == "__main__":
    main()

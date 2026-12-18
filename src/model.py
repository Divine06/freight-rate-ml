from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor

LINEAR_COLS = ["log_distance", "weight", "weight_missing", "quote_signal",
               "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "mi_dev"]


def make_model(seed: int = 0, loss: str = "absolute_error", **kw) -> HistGradientBoostingRegressor:
    params = dict(loss=loss, max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                  l2_regularization=1.0, random_state=seed)
    params.update(kw)
    return HistGradientBoostingRegressor(categorical_features=["equipment"], **params)


class LogRateModel:
    """Pure gradient boosting on log(rate), seed-averaged. Used as a comparison model."""

    def __init__(self, seeds=(0, 1, 2), **kw):
        self.models = [make_model(s, **kw) for s in seeds]

    def fit(self, X, rate):
        y = np.log(rate)
        for m in self.models:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.exp(np.mean([m.predict(X) for m in self.models], axis=0))


class HybridModel:
    """Stage 1: robust (Huber) log-linear model. Stage 2: boosted trees on its residuals.

    Rate is almost multiplicative in distance/equipment/region, so a linear model in
    log space captures most of the signal and extrapolates safely into Nov-Dec.
    Trees then pick up the remaining non-linear structure (short-haul, weight, interactions).
    Residuals larger than `clip` (|log error| > 0.2, ~1.4% of rows) are treated as
    suspect labels and excluded from stage 2 so the trees do not chase noise.
    """

    def __init__(self, boost: bool = True, seeds=(0, 1, 2), clip: float = 0.2):
        self.boost, self.seeds, self.clip = boost, seeds, clip

    def _lin(self, X: pd.DataFrame) -> pd.DataFrame:
        L = X[LINEAR_COLS].copy()
        L["weight"] = L["weight"].fillna(self.w_med_)
        L["reefer"] = (X["equipment"] == 1).astype(float)
        L["flatbed"] = (X["equipment"] == 2).astype(float)
        return (L - self.mu_) / self.sd_

    def fit(self, X: pd.DataFrame, rate: pd.Series):
        y = np.log(np.asarray(rate, dtype=float))
        self.w_med_ = float(X["weight"].median())
        L = X[LINEAR_COLS].copy(); L["weight"] = L["weight"].fillna(self.w_med_)
        L["reefer"] = (X["equipment"] == 1).astype(float); L["flatbed"] = (X["equipment"] == 2).astype(float)
        self.mu_, self.sd_ = L.mean(), L.std().replace(0, 1)
        self.lin_ = HuberRegressor(max_iter=1000, alpha=1e-6).fit(self._lin(X), y)
        if self.boost:
            resid = y - self.lin_.predict(self._lin(X))
            keep = np.abs(resid) < self.clip
            self.gbm_ = [make_model(s, loss="squared_error", max_iter=200, learning_rate=0.03,
                                    max_leaf_nodes=15, min_samples_leaf=100)
                         .fit(X[keep], resid[keep]) for s in self.seeds]
        return self

    def predict(self, X: pd.DataFrame):
        p = self.lin_.predict(self._lin(X))
        if self.boost:
            p = p + np.mean([g.predict(X) for g in self.gbm_], axis=0)
        return np.exp(p)

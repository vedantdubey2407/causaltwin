"""Baseline A: XGBoost failure predictor trained on the same observational data as CausalTwin.

Target: 1 if any trip rule fires within the next `horizon` steps. Features: all observed variables at
time t. This is a strong, standard PREDICTIVE model; it says nothing about what would happen under
an intervention.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, roc_auc_score

from causaltwin.common.spec import ObservationalDataset
from causaltwin.engine.observational import failure_labels

# Hyper-parameters chosen by time-ordered cross-validation (3 expanding folds, log-loss) over
# depth {2,3,4} x trees {100,300} x learning rate {0.03,0.1} x min_child_weight {5,50} on dev seed 0.
# CV log-loss 0.391 / AUC 0.83 vs 0.440 / 0.82 for the untuned default.
PARAMS = {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8,
          "colsample_bytree": 0.8, "min_child_weight": 50, "eval_metric": "logloss", "n_jobs": 4}


@dataclass
class FailurePredictor:
    model: xgb.XGBClassifier
    features: list[str]
    metrics: dict

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.features])[:, 1]

    def shap(self, X: pd.DataFrame) -> pd.DataFrame:
        """Exact TreeSHAP contributions (log-odds scale) from XGBoost; explains PREDICTIONS only."""
        contrib = self.model.get_booster().predict(xgb.DMatrix(X[self.features]), pred_contribs=True)
        return pd.DataFrame(contrib[:, :-1], columns=self.features, index=X.index)


def training_table(dataset: ObservationalDataset, horizon: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    y = failure_labels(dataset, horizon)
    ok = y.notna()
    return dataset.df[ok], y[ok].astype(int)


def driver_features(dataset: ObservationalDataset) -> list[str]:
    """Only operator knobs and exogenous drivers (from the spec, no causal knowledge). A predictor on
    these does not freeze mediators like temperature when a knob is changed."""
    act = {a.name for a in dataset.spec.actionable}
    exo = {v.name for v in dataset.spec.variables if v.kind == "exogenous"}
    return [c for c in dataset.df.columns if c in act | exo]


def train_predictor(dataset: ObservationalDataset, horizon: int | None = None, seed: int = 0,
                    holdout_frac: float = 0.2, rows: np.ndarray | None = None,
                    features: list[str] | None = None) -> FailurePredictor:
    """Fit on the first (1 - holdout_frac) of time, report metrics on the final part, then refit on all.
    `rows` optionally gives resampled training row positions (bootstrap)."""
    X, y = training_table(dataset, horizon)
    feats = features or list(X.columns)
    X = X[feats]
    cut = int(len(X) * (1 - holdout_frac))
    metrics = {"positive_rate": float(y.mean()), "n_train": int(cut), "n_holdout": int(len(X) - cut)}
    if 0 < y.iloc[:cut].sum() < cut and 0 < y.iloc[cut:].sum() < len(y) - cut:
        m = xgb.XGBClassifier(**PARAMS, random_state=seed).fit(X.iloc[:cut], y.iloc[:cut])
        p = m.predict_proba(X.iloc[cut:])[:, 1]
        metrics |= {"holdout_auc": float(roc_auc_score(y.iloc[cut:], p)),
                    "holdout_brier": float(brier_score_loss(y.iloc[cut:], p)),
                    "holdout_base_brier": float(brier_score_loss(y.iloc[cut:], np.full(len(p), y.iloc[:cut].mean())))}
    else:
        metrics["note"] = "hold-out has a single class; predictive metrics not computed"
    Xf, yf = (X, y) if rows is None else (X.iloc[rows], y.iloc[rows])
    model = xgb.XGBClassifier(**PARAMS, random_state=seed).fit(Xf, yf)
    return FailurePredictor(model, feats, metrics)


def bootstrap_predictors(dataset: ObservationalDataset, n_boot: int = 10, block: int = 200, seed: int = 0,
                         horizon: int | None = None, features: list[str] | None = None) -> list[FailurePredictor]:
    """Moving-block bootstrap ensemble (gives the baseline the same kind of uncertainty CausalTwin gets)."""
    X, _ = training_table(dataset, horizon)
    n = len(X)
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_boot):
        starts = rng.integers(0, n - block, size=int(np.ceil(n / block)))
        rows = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out.append(train_predictor(dataset, horizon, seed=seed + b, holdout_frac=0.0, rows=rows, features=features))
    return out

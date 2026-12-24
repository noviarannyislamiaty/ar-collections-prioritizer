"""Calibrated late-payment model (P[invoice paid > 30 days beyond due date])."""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, add_labels


@dataclass
class LateModel:
    estimator: object
    features: list = field(default_factory=lambda: list(FEATURES))
    meta: dict = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X[self.features].to_numpy(float))[:, 1]

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "LateModel":
        return joblib.load(path)


MATURITY_DAYS = 100  # max terms (60) + 30 late threshold + margin


def time_split(feats: pd.DataFrame, as_of, split_date):
    """Strict time-based split.

    Train: invoices issued >= MATURITY_DAYS before `split_date`, labelled with
    payments seen up to `split_date` only (no future outcomes). Test: invoices
    issued between `split_date` and `as_of - MATURITY_DAYS`, labelled at `as_of`.
    The maturity window means every label is complete (no selection bias toward
    early payers).
    """
    split_date, as_of = pd.Timestamp(split_date), pd.Timestamp(as_of)
    mature = pd.Timedelta(days=MATURITY_DAYS)
    tr = feats[feats["issue_date"] < split_date - mature].copy()
    # outcomes known at split_date must only use payments up to split_date
    cl = tr["closed_date"]
    tr.loc[cl > split_date, "closed_date"] = pd.NaT
    tr = add_labels(tr, split_date)  # every invoice here is mature, so labels are complete
    train = tr[tr["label_known"]].copy()
    te = feats[(feats["issue_date"] >= split_date) & (feats["issue_date"] < as_of - mature)]
    te = add_labels(te, as_of)
    test = te[te["label_known"]].copy()
    return train, test


def _make_estimator(seed: int = 0):
    base = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=24,
                                          l2_regularization=1.0, random_state=seed)
    return CalibratedClassifierCV(base, method="isotonic", cv=3)


def train_model(train: pd.DataFrame, seed: int = 0) -> LateModel:
    est = _make_estimator(seed)
    est.fit(train[FEATURES].to_numpy(float), train["late30"].to_numpy())
    return LateModel(est, list(FEATURES), {"n_train": int(len(train)),
                                           "train_rate": float(train["late30"].mean())})


def train_baseline(train: pd.DataFrame) -> LateModel:
    est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    est.fit(train[FEATURES].to_numpy(float), train["late30"].to_numpy())
    return LateModel(est, list(FEATURES), {"kind": "logistic_baseline"})


def evaluate(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    y = np.asarray(y)
    p = np.clip(np.asarray(p, float), 0, 1)
    base = float(y.mean())
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    order = np.argsort(-p)
    top = order[: max(1, len(order) // 10)]
    return {
        "n": int(len(y)),
        "positive_rate": round(base, 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "brier_climatology": round(float(brier_score_loss(y, np.full_like(p, base))), 4),
        "ece": round(float(np.mean(np.abs(frac_pos - mean_pred))), 4),
        "top_decile_late_rate": round(float(y[top].mean()), 4),
        "calibration": {"mean_pred": [round(float(v), 4) for v in mean_pred],
                        "frac_pos": [round(float(v), 4) for v in frac_pos]},
    }


def rule_of_thumb_scores(df: pd.DataFrame) -> np.ndarray:
    """What collectors typically use today: the customer's historical late share."""
    return df["hist_share_late30"].to_numpy(float)


def risk_band(p: float) -> str:
    if p >= 0.5:
        return "high"
    if p >= 0.2:
        return "medium"
    return "low"

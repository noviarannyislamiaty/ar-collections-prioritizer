"""Point-in-time feature engineering.

Every feature for an invoice is computed from information available on its
issue date only (prior invoices, prior payments), so there is no look-ahead
leakage. Labels are derived from the ledger observed at an as-of date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import LATE_THRESHOLD_DAYS
from .data import SEGMENTS, Ledger

NUMERIC_FEATURES = [
    "terms_days", "log_amount", "amount_vs_hist_median", "hist_n_closed", "hist_mean_dbt",
    "hist_max_dbt", "hist_share_late30", "hist_share_partial", "hist_avg_days_to_pay",
    "recent_mean_dbt", "open_count_at_issue", "overdue_count_at_issue", "max_days_overdue_at_issue",
    "utilization_at_issue", "overdue_util_at_issue", "tenure_months", "is_q4",
]
FEATURES = NUMERIC_FEATURES + [f"seg_{s}" for s in SEGMENTS]

_EPOCH = pd.Timestamp("2000-01-01")


def _days(s: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(s) - _EPOCH).dt.days).to_numpy(dtype=float)


def build_features(ledger: Ledger) -> pd.DataFrame:
    """Return one row per invoice with FEATURES (computed at issue date)."""
    inv = ledger.invoices.sort_values(["customer_id", "issue_date", "invoice_id"]).reset_index(drop=True)
    cust = ledger.customers.set_index("customer_id")
    issue = _days(inv["issue_date"])
    due = _days(inv["due_date"])
    closed = _days(inv["closed_date"]) if "closed_date" in inv else np.full(len(inv), np.nan)
    closed = np.where(np.isnan(closed), np.inf, closed)
    amount = inv["amount"].to_numpy(float)
    npay = inv["n_payments"].to_numpy(float) if "n_payments" in inv else np.ones(len(inv))
    out = {k: np.zeros(len(inv)) for k in NUMERIC_FEATURES}

    for cid, idx in inv.groupby("customer_id").indices.items():
        idx = np.asarray(idx)
        c = cust.loc[cid]
        limit = float(c["credit_limit"])
        iss, du, cl, am, npy = issue[idx], due[idx], closed[idx], amount[idx], npay[idx]
        dbt = cl - du  # days beyond terms (inf if still open)
        dtp = cl - iss
        for j, gi in enumerate(idx):
            t = iss[j]
            prior = iss < t
            hist = cl < t
            n = int(hist.sum())
            out["hist_n_closed"][gi] = n
            if n:
                h_dbt = dbt[hist]
                out["hist_mean_dbt"][gi] = h_dbt.mean()
                out["hist_max_dbt"][gi] = h_dbt.max()
                out["hist_share_late30"][gi] = (h_dbt > LATE_THRESHOLD_DAYS).mean()
                out["hist_share_partial"][gi] = (npy[hist] > 1).mean()
                out["hist_avg_days_to_pay"][gi] = dtp[hist].mean()
                rec = hist & (cl >= t - 180)
                out["recent_mean_dbt"][gi] = dbt[rec].mean() if rec.any() else h_dbt.mean()
            else:  # neutral priors for brand-new customers
                out["hist_avg_days_to_pay"][gi] = c["payment_terms_days"]
            out["amount_vs_hist_median"][gi] = am[j] / np.median(am[prior]) if prior.any() else 1.0
            open_ = prior & (cl >= t)
            overdue = open_ & (du < t)
            out["open_count_at_issue"][gi] = open_.sum()
            out["overdue_count_at_issue"][gi] = overdue.sum()
            out["max_days_overdue_at_issue"][gi] = (t - du[overdue]).max() if overdue.any() else 0.0
            out["utilization_at_issue"][gi] = am[open_].sum() / limit
            out["overdue_util_at_issue"][gi] = am[overdue].sum() / limit
    out["terms_days"] = inv["terms_days"].to_numpy(float)
    out["log_amount"] = np.log1p(amount)
    tenure0 = inv["customer_id"].map(cust["tenure_months_at_start"]).to_numpy(float)
    first_issue = inv.groupby("customer_id")["issue_date"].transform("min")
    out["tenure_months"] = tenure0 + ((inv["issue_date"] - first_issue).dt.days.to_numpy() / 30.4)
    out["is_q4"] = inv["issue_date"].dt.month.isin([11, 12]).astype(float).to_numpy()
    feats = pd.DataFrame(out)
    seg = inv["customer_id"].map(cust["segment"])
    for s in SEGMENTS:
        feats[f"seg_{s}"] = (seg == s).astype(float).to_numpy()
    base_cols = [c for c in ["invoice_id", "customer_id", "issue_date", "due_date", "amount", "open_amount",
                             "status", "closed_date", "n_payments", "paid_to_date"] if c in inv]
    return pd.concat([inv[base_cols], feats[FEATURES]], axis=1)


def add_labels(feats: pd.DataFrame, as_of) -> pd.DataFrame:
    """Add `label_known` and `late30` (paid >30 days beyond due date) as of `as_of`."""
    as_of = pd.Timestamp(as_of)
    df = feats.copy()
    limit = df["due_date"] + pd.Timedelta(days=LATE_THRESHOLD_DAYS)
    is_closed = df["closed_date"].notna()
    paid_late = is_closed & ((df["closed_date"] - df["due_date"]).dt.days > LATE_THRESHOLD_DAYS)
    open_late = ~is_closed & (as_of > limit)
    df["label_known"] = is_closed | (as_of > limit)
    df["late30"] = (paid_late | open_late).astype(int)
    return df


def customer_dso(ledger: Ledger, as_of, window_days: int = 90) -> pd.Series:
    """Countback-free simple DSO per customer: open AR / credit sales in window * window."""
    as_of = pd.Timestamp(as_of)
    inv = ledger.invoices
    sales = inv[inv["issue_date"] > as_of - pd.Timedelta(days=window_days)].groupby("customer_id")["amount"].sum()
    ar = inv.groupby("customer_id")["open_amount"].sum()
    dso = (ar / sales.reindex(ar.index)).replace([np.inf], np.nan) * window_days
    return dso.fillna(0.0).round(1)


def company_dso(ledger: Ledger, as_of, window_days: int = 90) -> float:
    as_of = pd.Timestamp(as_of)
    inv = ledger.invoices
    sales = inv.loc[inv["issue_date"] > as_of - pd.Timedelta(days=window_days), "amount"].sum()
    ar = inv["open_amount"].sum()
    return float(round(ar / sales * window_days, 1)) if sales > 0 else 0.0

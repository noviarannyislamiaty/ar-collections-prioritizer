"""4-week cash-collection forecast.

For each open invoice we look up the empirical distribution of days-beyond-terms
(dbt) among mature historical invoices in the same model-risk bucket, condition
on "not paid yet" (dbt > current days past due) and read off the probability of
payment in each of the next 4 weeks. Expected cash = open amount x probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BUCKET_EDGES = [0.0, 0.05, 0.1, 0.2, 0.4, 1.01]


def risk_bucket(p) -> np.ndarray:
    return np.clip(np.digitize(np.asarray(p, float), BUCKET_EDGES[1:-1]), 0, len(BUCKET_EDGES) - 2)


def history_distribution(hist: pd.DataFrame, p_hist, as_of, maturity_days: int = 400) -> dict:
    """bucket -> array of dbt values (np.inf = not paid as of `as_of`) from invoices
    issued at least `maturity_days` before as_of (so the tail is observed)."""
    as_of = pd.Timestamp(as_of)
    m = (hist["issue_date"] < as_of - pd.Timedelta(days=maturity_days)).to_numpy()
    closed = hist["closed_date"]
    dbt = np.where(closed.notna() & (closed <= as_of), (closed - hist["due_date"]).dt.days, np.inf)
    b = risk_bucket(p_hist)
    dist = {k: dbt[m & (b == k)] for k in range(len(BUCKET_EDGES) - 1)}
    allv = dbt[m]
    for k, v in dist.items():  # tiny buckets fall back to the portfolio distribution
        if len(v) < 30:
            dist[k] = allv
    return dist


def week_probabilities(dbt_values: np.ndarray, current_dpd: int, weeks: int = 4) -> np.ndarray:
    v = dbt_values[dbt_values > current_dpd]
    if len(v) == 0:
        return np.zeros(weeks)
    edges = current_dpd + 7 * np.arange(weeks + 1)
    return np.array([np.mean((v > edges[w]) & (v <= edges[w + 1])) for w in range(weeks)])


def forecast_collections(scored: pd.DataFrame, dist: dict, as_of, weeks: int = 4) -> pd.DataFrame:
    """scored: open items with p_model, days_past_due, open_amount. Returns weekly totals."""
    as_of = pd.Timestamp(as_of)
    b = risk_bucket(scored["p_model"].to_numpy())
    exp = np.zeros(weeks)
    for k, dpd, amt in zip(b, scored["days_past_due"].to_numpy(), scored["open_amount"].to_numpy()):
        exp += amt * week_probabilities(dist[int(k)], int(dpd), weeks)
    starts = [as_of + pd.Timedelta(days=1 + 7 * w) for w in range(weeks)]
    return pd.DataFrame({"week": np.arange(1, weeks + 1), "week_start": starts,
                         "week_end": [s + pd.Timedelta(days=6) for s in starts],
                         "expected_collections": np.round(exp, 2)})


def due_date_forecast(scored: pd.DataFrame, as_of, weeks: int = 4) -> np.ndarray:
    """Naive 'contractual' baseline: each item is collected on its due date; already
    overdue items are assumed collected in week 1."""
    as_of = pd.Timestamp(as_of)
    days_to_due = (scored["due_date"] - as_of).dt.days.to_numpy()
    wk = np.clip((np.maximum(days_to_due, 1) - 1) // 7, 0, None)
    out = np.zeros(weeks)
    for w, amt in zip(wk, scored["open_amount"].to_numpy()):
        if w < weeks:
            out[int(w)] += amt
    return np.round(out, 2)


def actual_collections(full_payments: pd.DataFrame, invoice_ids, as_of, weeks: int = 4) -> np.ndarray:
    as_of = pd.Timestamp(as_of)
    p = full_payments[full_payments["invoice_id"].isin(set(invoice_ids))]
    d = (p["payment_date"] - as_of).dt.days.to_numpy()
    out = np.zeros(weeks)
    for dd, amt in zip(d, p["amount"].to_numpy()):
        if 1 <= dd <= 7 * weeks:
            out[(dd - 1) // 7] += amt
    return np.round(out, 2)


def wape(actual, pred) -> float:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.abs(actual - pred).sum() / max(actual.sum(), 1e-9))

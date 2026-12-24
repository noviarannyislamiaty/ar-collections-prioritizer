"""End-to-end pipeline: features -> model -> scoring -> worklist -> aging -> forecast -> letters."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import LATE_THRESHOLD_DAYS
from .aging import aging_report, aging_summary
from .data import Ledger, observe
from .dunning import drafts_for_worklist
from .features import add_labels, build_features, company_dso, customer_dso
from .forecast import (actual_collections, due_date_forecast, forecast_collections, history_distribution,
                       wape)
from .model import (MATURITY_DAYS, LateModel, evaluate, rule_of_thumb_scores, time_split, train_baseline,
                    train_model)
from .worklist import Capacity, auto_reminder_queue, build_worklist, capture_rate, customer_priorities, score_open_invoices


@dataclass
class RunResult:
    as_of: pd.Timestamp
    feats: pd.DataFrame
    model: LateModel
    metrics: dict
    scored: pd.DataFrame
    priorities: pd.DataFrame
    worklist: pd.DataFrame
    aging: pd.DataFrame
    aging_summary: pd.DataFrame
    forecast: pd.DataFrame
    drafts: list
    kpis: dict = field(default_factory=dict)
    test_scores: pd.DataFrame = None
    auto_queue: pd.DataFrame = None
    auto_drafts: list = None


def run(observed: Ledger, as_of, cap: Capacity | None = None, split_days: int = 200, seed: int = 0) -> RunResult:
    as_of = pd.Timestamp(as_of)
    cap = cap or Capacity()
    feats = build_features(observed)
    # 1) honest evaluation with a strict time split
    train, test = time_split(feats, as_of, as_of - pd.Timedelta(days=split_days))
    m_eval = train_model(train, seed)
    p_test = m_eval.predict_proba(test)
    metrics = {
        "split_date": str((as_of - pd.Timedelta(days=split_days)).date()),
        "n_train": int(len(train)), "n_test": int(len(test)),
        "model": evaluate(test["late30"], p_test),
        "logistic_baseline": evaluate(test["late30"], train_baseline(train).predict_proba(test)),
        "rule_of_thumb": evaluate(test["late30"], rule_of_thumb_scores(test)),
    }
    test_scores = test[["invoice_id", "late30"]].assign(p=p_test)
    # 2) production model: refit on every mature labelled invoice as of as_of
    mature = add_labels(feats[feats["issue_date"] < as_of - pd.Timedelta(days=MATURITY_DAYS)], as_of)
    model = train_model(mature[mature["label_known"]], seed)
    model.meta.update(as_of=str(as_of.date()), test_metrics={k: v for k, v in metrics["model"].items()
                                                             if k != "calibration"})
    # 3) scoring + worklist
    scored = score_open_invoices(feats, model, as_of)
    pri = customer_priorities(scored, observed.customers, cap)
    wl = build_worklist(pri, cap)
    auto = auto_reminder_queue(pri, wl)
    # 4) aging + DSO
    aging = aging_report(observed.invoices, observed.customers, as_of)
    summ = aging_summary(observed.invoices, as_of)
    dso = customer_dso(observed, as_of)
    pri["dso_90d"] = pri["customer_id"].map(dso).fillna(0.0)
    wl["dso_90d"] = wl["customer_id"].map(dso).fillna(0.0)
    # 5) forecast
    dist = history_distribution(feats, model.predict_proba(feats), as_of)
    fc = forecast_collections(scored, dist, as_of)
    fc["due_date_baseline"] = due_date_forecast(scored, as_of)
    # 6) letters
    drafts = drafts_for_worklist(wl, scored)
    auto_drafts = drafts_for_worklist(auto, scored)
    kpis = {
        "as_of": str(as_of.date()),
        "open_invoices": int(len(scored)),
        "open_ar": round(float(scored["open_amount"].sum()), 2),
        "overdue_ar": round(float(scored.loc[scored["days_past_due"] > 0, "open_amount"].sum()), 2),
        "ar_over_30dpd": round(float(scored.loc[scored["already_late"], "open_amount"].sum()), 2),
        "expected_cash_at_risk": round(float(scored["expected_cash_at_risk"].sum()), 2),
        "expected_cash_at_risk_not_yet_late": round(float(
            scored.loc[~scored["already_late"], "expected_cash_at_risk"].sum()), 2),
        "company_dso_90d": company_dso(observed, as_of),
        "worklist_customers": int(len(wl)),
        "worklist_calls": int((wl["action"] == "call").sum()),
        "worklist_emails": int((wl["action"] == "email").sum()),
        "worklist_minutes": int(wl["minutes"].sum()),
        "auto_reminder_emails": int(len(auto)),
        "capacity_minutes": cap.total_minutes,
        "forecast_4w_total": round(float(fc["expected_collections"].sum()), 2),
    }
    return RunResult(as_of, feats, model, metrics, scored, pri, wl, aging, summ, fc, drafts, kpis, test_scores,
                     auto, auto_drafts)


def _fill(order: pd.DataFrame, cap: Capacity) -> list:
    left, out = cap.total_minutes, []
    for cid, mins in zip(order["customer_id"], order["minutes"]):
        if mins <= left:
            out.append(cid)
            left -= mins
    return out


def backtest(full: Ledger, as_of, horizon_days: int = 28, cap: Capacity | None = None, n_random: int = 200,
             seed: int = 0) -> dict:
    """Run the pipeline `horizon_days` before `as_of` and grade it against what
    actually happened afterwards (from the full synthetic ledger)."""
    cap = cap or Capacity()
    bt = pd.Timestamp(as_of) - pd.Timedelta(days=horizon_days)
    res = run(observe(full, bt), bt, cap, seed=seed)
    sc = res.scored
    actual = actual_collections(full.payments, sc["invoice_id"], bt)
    fc = res.forecast["expected_collections"].to_numpy()
    naive = res.forecast["due_date_baseline"].to_numpy()
    # eventual outcome of each open item from the full ledger
    final = full.payments.groupby("invoice_id")["payment_date"].max()
    fin = sc["invoice_id"].map(final)
    late = ((fin - sc["due_date"]).dt.days > LATE_THRESHOLD_DAYS) | fin.isna()
    outcome_all = pd.DataFrame({"customer_id": sc["customer_id"], "late_amount": sc["open_amount"] * late})
    nyl = ~sc["already_late"].to_numpy()
    outcome_new = outcome_all[nyl]
    pri = res.priorities
    model_c = res.worklist["customer_id"].tolist()
    oldest_c = _fill(pri.sort_values(["max_dpd", "open_amount"], ascending=False), cap)
    largest_c = _fill(pri.sort_values("open_amount", ascending=False), cap)
    rng = np.random.default_rng(seed)
    rand_all, rand_new = [], []
    for _ in range(n_random):
        rc = _fill(pri.sample(frac=1.0, random_state=int(rng.integers(1e9))), cap)
        rand_all.append(capture_rate(rc, outcome_all))
        rand_new.append(capture_rate(rc, outcome_new))
    return {
        "backtest_as_of": str(bt.date()), "horizon_days": horizon_days,
        "open_items": int(len(sc)),
        "forecast_weekly": [round(float(v), 2) for v in fc],
        "actual_weekly": [round(float(v), 2) for v in actual],
        "due_date_baseline_weekly": [round(float(v), 2) for v in naive],
        "forecast_wape": round(wape(actual, fc), 4),
        "due_date_baseline_wape": round(wape(actual, naive), 4),
        "forecast_total_error_pct": round(float((fc.sum() - actual.sum()) / actual.sum()), 4),
        "worklist_customers": len(model_c),
        "capture_all_late_cash": {
            "model_worklist": round(capture_rate(model_c, outcome_all), 4),
            "oldest_first": round(capture_rate(oldest_c, outcome_all), 4),
            "largest_balance_first": round(capture_rate(largest_c, outcome_all), 4),
            "random_mean": round(float(np.mean(rand_all)), 4)},
        "capture_newly_late_cash": {
            "model_worklist": round(capture_rate(model_c, outcome_new), 4),
            "oldest_first": round(capture_rate(oldest_c, outcome_new), 4),
            "largest_balance_first": round(capture_rate(largest_c, outcome_new), 4),
            "random_mean": round(float(np.mean(rand_new)), 4)},
        "newly_late_cash_total": round(float(outcome_new["late_amount"].sum()), 2),
    }

"""Expected-cash-at-risk scoring and the capacity-constrained daily worklist."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import LATE_THRESHOLD_DAYS
from .aging import open_items
from .dunning import stage_for


@dataclass
class Capacity:
    collectors: int = 3
    minutes_per_collector: int = 300
    call_minutes: int = 15
    email_minutes: int = 5
    call_threshold_amount: float = 100000.0  # phone if balance this large AND something is overdue
    call_threshold_dpd: int = 31             # or phone if the oldest item is this overdue

    @property
    def total_minutes(self) -> int:
        return self.collectors * self.minutes_per_collector


def score_open_invoices(feats: pd.DataFrame, model, as_of) -> pd.DataFrame:
    """Score open invoices. Items already >30 days past due are certain late
    (p = 1.0, flagged `already_late`); others get the model probability."""
    items = open_items(feats, as_of)
    p_model = model.predict_proba(items) if len(items) else np.array([])
    items["p_model"] = np.round(p_model, 4)
    items["already_late"] = items["days_past_due"] > LATE_THRESHOLD_DAYS
    items["p_late30"] = np.where(items["already_late"], 1.0, items["p_model"])
    items["expected_cash_at_risk"] = (items["open_amount"] * items["p_late30"]).round(2)
    return items


def urgency(max_dpd: np.ndarray) -> np.ndarray:
    """1.0 for not-yet-due, rising linearly to 2.0 at 90+ days past due."""
    return 1.0 + np.clip(np.asarray(max_dpd, float), 0, 90) / 90.0


def customer_priorities(scored: pd.DataFrame, customers: pd.DataFrame, cap: Capacity) -> pd.DataFrame:
    g = scored.groupby("customer_id").agg(
        open_invoices=("invoice_id", "count"), open_amount=("open_amount", "sum"),
        expected_cash_at_risk=("expected_cash_at_risk", "sum"), max_dpd=("days_past_due", "max"),
        max_p_late30=("p_late30", "max"), invoice_ids=("invoice_id", lambda s: ",".join(s)),
    ).reset_index()
    g["priority_score"] = (g["expected_cash_at_risk"] * urgency(g["max_dpd"])).round(2)
    g["action"] = np.where(((g["open_amount"] >= cap.call_threshold_amount) & (g["max_dpd"] > 0))
                           | (g["max_dpd"] >= cap.call_threshold_dpd),
                           "call", "email")
    g["minutes"] = np.where(g["action"] == "call", cap.call_minutes, cap.email_minutes)
    g["dunning_stage"] = [stage_for(d) for d in g["max_dpd"]]
    g = g.merge(customers[["customer_id", "customer_name", "segment"]], on="customer_id", how="left")
    g["open_amount"] = g["open_amount"].round(2)
    g["expected_cash_at_risk"] = g["expected_cash_at_risk"].round(2)
    return g.sort_values(["priority_score", "customer_id"], ascending=[False, True]).reset_index(drop=True)


def build_worklist(priorities: pd.DataFrame, cap: Capacity, min_priority: float = 1.0) -> pd.DataFrame:
    """Greedy fill of today's collector minutes in priority order; an item that
    does not fit is skipped and smaller items may still fill the remainder."""
    left = cap.total_minutes
    rows = []
    for r in priorities.itertuples(index=False):
        if r.priority_score < min_priority:
            break
        if r.minutes <= left:
            rows.append(r._asdict())
            left -= r.minutes
    wl = pd.DataFrame(rows, columns=priorities.columns)
    wl.insert(0, "rank", np.arange(1, len(wl) + 1))
    # round-robin assignment to collectors, balancing minutes
    loads = [0] * cap.collectors
    who = []
    for m in wl["minutes"]:
        k = int(np.argmin(loads))
        loads[k] += m
        who.append(f"Collector {k + 1}")
    wl["assigned_to"] = who
    wl["reason"] = [
        f"{r.open_invoices} open inv., ${r.open_amount:,.0f} open, max {r.max_dpd} dpd, "
        f"top p(late>30)={r.max_p_late30:.2f}" for r in wl.itertuples()
    ]
    return wl


def capture_rate(worklist_customers, outcome: pd.DataFrame) -> float:
    """Share of eventually-late open cash (outcome: customer_id, late_amount) that
    belongs to customers on the worklist."""
    total = outcome["late_amount"].sum()
    if total <= 0:
        return 0.0
    hit = outcome[outcome["customer_id"].isin(set(worklist_customers))]["late_amount"].sum()
    return float(hit / total)


def auto_reminder_queue(priorities: pd.DataFrame, worklist: pd.DataFrame, due_within_days: int = 7) -> pd.DataFrame:
    """Customers NOT on today's collector worklist whose oldest item is due within
    `due_within_days` or at most 15 days past due: they get an automated
    courtesy/friendly email that uses no collector minutes."""
    taken = set(worklist["customer_id"])
    q = priorities[~priorities["customer_id"].isin(taken)
                   & (priorities["max_dpd"] >= -due_within_days) & (priorities["max_dpd"] <= 15)].copy()
    q["action"] = "auto_email"
    q["minutes"] = 0
    return q.reset_index(drop=True)

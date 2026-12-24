"""AR aging report (current, 1-30, 31-60, 61-90, 90+ days past due)."""
from __future__ import annotations

import numpy as np
import pandas as pd

BUCKETS = ["current", "1-30", "31-60", "61-90", "90+"]


def days_past_due(due_date: pd.Series, as_of) -> pd.Series:
    return (pd.Timestamp(as_of) - pd.to_datetime(due_date)).dt.days


def bucket_for(dpd) -> str:
    if dpd <= 0:
        return "current"
    if dpd <= 30:
        return "1-30"
    if dpd <= 60:
        return "31-60"
    if dpd <= 90:
        return "61-90"
    return "90+"


def open_items(invoices: pd.DataFrame, as_of) -> pd.DataFrame:
    df = invoices[invoices["open_amount"] > 0].copy()
    df["days_past_due"] = days_past_due(df["due_date"], as_of).astype(int)
    df["aging_bucket"] = pd.Categorical([bucket_for(d) for d in df["days_past_due"]], categories=BUCKETS,
                                        ordered=True)
    return df


def aging_report(invoices: pd.DataFrame, customers: pd.DataFrame, as_of) -> pd.DataFrame:
    """Customer x bucket table of open amounts with a TOTAL row."""
    items = open_items(invoices, as_of)
    pv = items.pivot_table(index="customer_id", columns="aging_bucket", values="open_amount", aggfunc="sum",
                           fill_value=0.0, observed=False)
    pv = pv.reindex(columns=BUCKETS, fill_value=0.0)
    pv["total"] = pv[BUCKETS].sum(axis=1)
    pv["share_over_60"] = np.where(pv["total"] > 0, (pv["61-90"] + pv["90+"]) / pv["total"], 0.0)
    pv = pv.sort_values("total", ascending=False)
    pv = pv.join(customers.set_index("customer_id")[["customer_name", "segment"]])
    pv = pv.reset_index()[["customer_id", "customer_name", "segment"] + BUCKETS + ["total", "share_over_60"]]
    tot = {c: pv[c].sum() for c in BUCKETS + ["total"]}
    tot.update(customer_id="TOTAL", customer_name="", segment="",
               share_over_60=(tot["61-90"] + tot["90+"]) / tot["total"] if tot["total"] else 0.0)
    out = pd.concat([pv, pd.DataFrame([tot])], ignore_index=True)
    num = BUCKETS + ["total"]
    out[num] = out[num].round(2)
    out["share_over_60"] = out["share_over_60"].round(4)
    return out


def aging_summary(invoices: pd.DataFrame, as_of) -> pd.DataFrame:
    items = open_items(invoices, as_of)
    g = items.groupby("aging_bucket", observed=False).agg(open_amount=("open_amount", "sum"),
                                                          invoices=("invoice_id", "count"))
    g = g.reindex(BUCKETS).fillna(0)
    g["share"] = (g["open_amount"] / g["open_amount"].sum()).round(4) if g["open_amount"].sum() else 0.0
    g["open_amount"] = g["open_amount"].round(2)
    g["invoices"] = g["invoices"].astype(int)
    return g.reset_index().rename(columns={"aging_bucket": "bucket"})

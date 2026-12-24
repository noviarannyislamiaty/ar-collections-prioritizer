"""Synthetic AR ledger generator.

Produces a *full truth* ledger (every payment, including future ones) and a
helper `observe()` that masks everything after an as-of date, so modelling and
backtests only ever see information that would have existed at that time.
All names are invented; no real companies are represented.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEGMENTS = ["Construction", "Facility Services", "Retail Hardware", "Manufacturing", "Hospitality"]
REGIONS = ["North", "South", "East", "West", "Central"]
_W1 = ["Alder", "Birch", "Cobalt", "Delta", "Ember", "Falcon", "Granite", "Harbor", "Iris", "Juniper",
       "Kestrel", "Lumen", "Maple", "Nimbus", "Orchid", "Pinnacle", "Quarry", "Ridge", "Summit", "Tundra"]
_W2 = ["Fixtures", "Builders", "Hardware", "Works", "Supply", "Contracting", "Facilities", "Fabrication",
       "Interiors", "Logistics"]
_SUFFIX = ["Ltd", "LLC", "Co.", "Group", "Inc."]


@dataclass
class Ledger:
    customers: pd.DataFrame
    invoices: pd.DataFrame
    payments: pd.DataFrame


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_ledger(n_customers: int = 400, start: str = "2024-12-01", end: str = "2027-04-30",
                    seed: int = 42) -> Ledger:
    """Generate customers, invoices and (true) payments.

    Invoices are issued from `start` until `end`; payments can fall after `end`.
    Use `observe(ledger, as_of)` to obtain what the finance team could see.
    """
    rng = np.random.default_rng(seed)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    n_days = (end_ts - start_ts).days

    cust_ids = [f"C{i:04d}" for i in range(1, n_customers + 1)]
    names = [f"{rng.choice(_W1)} {rng.choice(_W2)} {rng.choice(_SUFFIX)} (fictional)" for _ in cust_ids]
    segment = rng.choice(SEGMENTS, n_customers, p=[0.25, 0.2, 0.25, 0.2, 0.1])
    seg_risk = {"Construction": 0.5, "Facility Services": 0.0, "Retail Hardware": 0.2,
                "Manufacturing": -0.3, "Hospitality": 0.6}
    risk = rng.normal(0, 1, n_customers) + np.array([seg_risk[s] for s in segment])
    terms = rng.choice([30, 45, 60], n_customers, p=[0.5, 0.3, 0.2])
    size = rng.lognormal(mean=8.3, sigma=0.8, size=n_customers)  # typical invoice size (USD)
    freq = rng.uniform(1.5, 8.0, n_customers)  # invoices per month
    credit_limit = np.round(size * rng.uniform(3, 8, n_customers), -2)
    tenure = rng.integers(0, 120, n_customers)  # months as customer before start
    # a minority of customers go through a distress episode
    distress = rng.random(n_customers) < 0.15
    d_start = rng.integers(60, max(61, n_days - 120), n_customers)
    d_len = rng.integers(60, 200, n_customers)

    customers = pd.DataFrame({
        "customer_id": cust_ids, "customer_name": names, "segment": segment,
        "region": rng.choice(REGIONS, n_customers), "payment_terms_days": terms,
        "credit_limit": credit_limit, "tenure_months_at_start": tenure,
    })

    inv_rows, pay_rows = [], []
    inv_n = pay_n = 0
    n_months = n_days // 30 + 2
    # customer risk drifts month to month (random walk) -> recent behaviour matters
    drift = np.cumsum(rng.normal(0, 0.22, (n_customers, n_months)), axis=1)
    for ci in range(n_customers):
        n_inv = rng.poisson(freq[ci] * n_days / 30.4)
        days = np.sort(rng.integers(0, n_days, n_inv))
        for d in days:
            issue = start_ts + pd.Timedelta(days=int(d))
            amount = float(np.round(size[ci] * rng.lognormal(0, 0.6), 2))
            rel_amt = np.log(amount / size[ci])
            in_distress = distress[ci] and d_start[ci] <= d < d_start[ci] + d_len[ci]
            q4 = issue.month in (11, 12)
            r_t = risk[ci] + drift[ci, int(d) // 30]
            lin = (-2.4 + 1.0 * r_t + 0.6 * rel_amt + 2.2 * in_distress + 0.35 * q4
                   - 0.004 * tenure[ci] + 0.01 * (terms[ci] - 30))
            p_very_late = _sigmoid(lin)
            if rng.random() < p_very_late:
                days_late = 31 + rng.gamma(2.0, 18.0)
                if rng.random() < 0.06:  # occasional long-tail / near write-off
                    days_late += rng.uniform(90, 250)
            else:
                days_late = rng.normal(-2 + 8 * _sigmoid(r_t), 6)
                days_late = min(days_late, 30.0)
            days_late = int(round(days_late))
            due = issue + pd.Timedelta(days=int(terms[ci]))
            final = max(issue + pd.Timedelta(days=1), due + pd.Timedelta(days=days_late))
            inv_n += 1
            inv_id = f"INV{inv_n:06d}"
            inv_rows.append((inv_id, cust_ids[ci], issue, due, int(terms[ci]), amount))
            # partial payments: riskier customers split payments more often
            if rng.random() < 0.1 + 0.25 * _sigmoid(risk[ci]) and (final - issue).days > 10:
                frac = float(np.round(rng.uniform(0.3, 0.7), 2))
                first = issue + pd.Timedelta(days=int(rng.integers(5, (final - issue).days)))
                pay_n += 1
                pay_rows.append((f"PAY{pay_n:07d}", inv_id, first, round(amount * frac, 2)))
                rest = round(amount - round(amount * frac, 2), 2)
                pay_n += 1
                pay_rows.append((f"PAY{pay_n:07d}", inv_id, final, rest))
            else:
                pay_n += 1
                pay_rows.append((f"PAY{pay_n:07d}", inv_id, final, amount))

    invoices = pd.DataFrame(inv_rows, columns=["invoice_id", "customer_id", "issue_date", "due_date",
                                               "terms_days", "amount"])
    payments = pd.DataFrame(pay_rows, columns=["payment_id", "invoice_id", "payment_date", "amount"])
    return Ledger(customers, invoices, payments)


def observe(ledger: Ledger, as_of) -> Ledger:
    """Return the ledger as visible on `as_of`: invoices issued on/before as_of and
    payments received on/before as_of. Adds paid_to_date / open_amount / status."""
    as_of = pd.Timestamp(as_of)
    inv = ledger.invoices[ledger.invoices["issue_date"] <= as_of].copy()
    pay = ledger.payments[(ledger.payments["payment_date"] <= as_of)
                          & ledger.payments["invoice_id"].isin(inv["invoice_id"])].copy()
    agg = pay.groupby("invoice_id").agg(paid_to_date=("amount", "sum"), last_payment=("payment_date", "max"),
                                        n_payments=("amount", "size"))
    inv = inv.merge(agg, on="invoice_id", how="left")
    inv["paid_to_date"] = inv["paid_to_date"].fillna(0.0).round(2)
    inv["n_payments"] = inv["n_payments"].fillna(0).astype(int)
    inv["open_amount"] = (inv["amount"] - inv["paid_to_date"]).round(2).clip(lower=0)
    closed = inv["open_amount"] <= 0.01
    inv["open_amount"] = inv["open_amount"].where(~closed, 0.0)
    inv["status"] = np.where(closed, "paid", "open")
    inv["closed_date"] = inv["last_payment"].where(closed)
    inv = inv.drop(columns=["last_payment"])
    return Ledger(ledger.customers.copy(), inv.reset_index(drop=True), pay.reset_index(drop=True))


def save_ledger(ledger: Ledger, folder) -> None:
    from pathlib import Path
    p = Path(folder)
    p.mkdir(parents=True, exist_ok=True)
    ledger.customers.to_csv(p / "customers.csv", index=False)
    ledger.invoices.to_csv(p / "invoices.csv", index=False)
    ledger.payments.to_csv(p / "payments.csv", index=False)


def load_ledger(folder) -> Ledger:
    from pathlib import Path
    p = Path(folder)
    cust = pd.read_csv(p / "customers.csv")
    inv = pd.read_csv(p / "invoices.csv", parse_dates=["issue_date", "due_date"])
    if "closed_date" in inv.columns:
        inv["closed_date"] = pd.to_datetime(inv["closed_date"])
    pay = pd.read_csv(p / "payments.csv", parse_dates=["payment_date"])
    return Ledger(cust, inv, pay)

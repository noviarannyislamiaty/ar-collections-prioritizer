import numpy as np
import pandas as pd
import pytest

from arcp.aging import BUCKETS, aging_report, aging_summary, bucket_for
from arcp.forecast import (actual_collections, due_date_forecast, risk_bucket, wape, week_probabilities)
from arcp.worklist import Capacity, build_worklist, capture_rate, urgency
from tests.conftest import AS_OF


@pytest.mark.parametrize("dpd,b", [(-10, "current"), (0, "current"), (1, "1-30"), (30, "1-30"), (31, "31-60"),
                                   (60, "31-60"), (61, "61-90"), (90, "61-90"), (91, "90+"), (400, "90+")])
def test_bucket_boundaries(dpd, b):
    assert bucket_for(dpd) == b


def test_aging_total_matches_open_ar(result, obs):
    tot = result.aging[result.aging["customer_id"] == "TOTAL"].iloc[0]
    assert np.isclose(tot["total"], obs.invoices["open_amount"].sum(), atol=1.0)
    assert np.isclose(sum(tot[b] for b in BUCKETS), tot["total"], atol=1.0)


def test_aging_summary_shares_sum_to_one(result):
    assert np.isclose(result.aging_summary["share"].sum(), 1.0, atol=1e-3)
    assert result.aging_summary["bucket"].astype(str).tolist() == BUCKETS


def test_aging_report_small_example():
    inv = pd.DataFrame({"invoice_id": ["a", "b", "c"], "customer_id": ["X", "X", "Y"],
                        "due_date": pd.to_datetime(["2026-12-30", "2026-11-01", "2026-08-01"]),
                        "open_amount": [100.0, 50.0, 25.0]})
    cust = pd.DataFrame({"customer_id": ["X", "Y"], "customer_name": ["x", "y"], "segment": ["s", "s"]})
    rep = aging_report(inv, cust, "2026-12-22").set_index("customer_id")
    assert rep.loc["X", "current"] == 100 and rep.loc["X", "31-60"] == 50
    assert rep.loc["Y", "90+"] == 25 and rep.loc["TOTAL", "total"] == 175
    s = aging_summary(inv, "2026-12-22").set_index("bucket")
    assert s.loc["90+", "invoices"] == 1


def test_scored_already_late_get_probability_one(result):
    s = result.scored
    assert (s.loc[s["days_past_due"] > 30, "p_late30"] == 1.0).all()
    nl = s[s["days_past_due"] <= 30]
    assert np.allclose(nl["p_late30"], nl["p_model"])


def test_expected_cash_at_risk_formula(result):
    s = result.scored
    assert np.allclose(s["expected_cash_at_risk"], (s["open_amount"] * s["p_late30"]).round(2), atol=0.01)
    assert (s["expected_cash_at_risk"] <= s["open_amount"] + 0.01).all()


def test_only_open_items_scored(result):
    assert (result.scored["open_amount"] > 0).all()


def test_urgency_bounds():
    u = urgency(np.array([-20, 0, 45, 90, 300]))
    assert u.tolist() == [1.0, 1.0, 1.5, 2.0, 2.0]


def test_worklist_respects_capacity(result):
    cap = Capacity()
    assert result.worklist["minutes"].sum() <= cap.total_minutes
    assert result.worklist["customer_id"].is_unique


def test_worklist_sorted_by_priority(result):
    p = result.worklist["priority_score"].to_numpy()
    assert (np.diff(p) <= 1e-9).all()
    assert result.worklist["rank"].tolist() == list(range(1, len(result.worklist) + 1))


def test_worklist_action_rules(result):
    wl, cap = result.worklist, Capacity()
    calls = wl[wl["action"] == "call"]
    assert ((calls["max_dpd"] >= cap.call_threshold_dpd)
            | ((calls["open_amount"] >= cap.call_threshold_amount) & (calls["max_dpd"] > 0))).all()


def test_worklist_collectors_balanced(result):
    loads = result.worklist.groupby("assigned_to")["minutes"].sum()
    assert loads.max() - loads.min() <= Capacity().call_minutes


def test_tiny_capacity_skips_items_that_do_not_fit(result):
    cap = Capacity(collectors=1, minutes_per_collector=12, call_minutes=15, email_minutes=5)
    pri = result.priorities.copy()
    pri["minutes"] = np.where(pri["action"] == "call", 15, 5)
    wl = build_worklist(pri, cap)
    assert wl["minutes"].sum() <= 12
    assert (wl["action"] == "email").all()


def test_auto_reminders_exclude_worklist(result):
    a = result.auto_queue
    assert set(a["customer_id"]).isdisjoint(result.worklist["customer_id"])
    assert ((a["max_dpd"] >= -7) & (a["max_dpd"] <= 15)).all()


def test_capture_rate():
    out = pd.DataFrame({"customer_id": ["A", "B", "C"], "late_amount": [50.0, 30.0, 20.0]})
    assert capture_rate(["A"], out) == 0.5
    assert capture_rate([], out) == 0.0
    assert capture_rate(["A", "B", "C"], out) == 1.0


def test_week_probabilities_conditioning():
    v = np.array([-5, 0, 3, 10, 20, 40, np.inf])
    p = week_probabilities(v, current_dpd=0)
    # remaining (>0): 3,10,20,40,inf -> week1 (0,7]: 3 ; week2 (7,14]: 10 ; week3 (14,21]: 20
    assert np.allclose(p, [0.2, 0.2, 0.2, 0.0])
    assert week_probabilities(np.array([1.0, 2.0]), 5).sum() == 0


def test_risk_bucket_monotone():
    b = risk_bucket([0.01, 0.07, 0.15, 0.3, 0.9])
    assert b.tolist() == [0, 1, 2, 3, 4]


def test_due_date_forecast_puts_overdue_in_week_one():
    s = pd.DataFrame({"due_date": pd.to_datetime(["2026-12-01", "2026-12-25", "2027-01-02", "2027-03-01"]),
                      "open_amount": [10.0, 20.0, 30.0, 40.0]})
    assert due_date_forecast(s, "2026-12-22").tolist() == [30.0, 30.0, 0.0, 0.0]


def test_actual_collections_window():
    pay = pd.DataFrame({"invoice_id": ["a", "a", "b", "c"],
                        "payment_date": pd.to_datetime(["2026-12-22", "2026-12-23", "2027-01-19", "2027-01-20"]),
                        "amount": [5.0, 7.0, 11.0, 13.0]})
    assert actual_collections(pay, ["a", "b", "c"], "2026-12-22").tolist() == [7.0, 0.0, 0.0, 11.0]


def test_wape():
    assert wape([10, 10], [10, 10]) == 0
    assert wape([10, 10], [5, 15]) == 0.5


def test_forecast_shape_and_bounds(result):
    fc = result.forecast
    assert len(fc) == 4 and (fc["expected_collections"] >= 0).all()
    assert fc["expected_collections"].sum() <= result.scored["open_amount"].sum()


def test_backtest_forecast_beats_due_date_baseline(bt):
    assert bt["forecast_wape"] < bt["due_date_baseline_wape"]
    assert bt["forecast_wape"] < 0.35


def test_backtest_worklist_beats_random(bt):
    c = bt["capture_all_late_cash"]
    assert c["model_worklist"] > c["random_mean"]
    assert 0 <= c["model_worklist"] <= 1


def test_kpis_consistent(result):
    k = result.kpis
    assert k["overdue_ar"] <= k["open_ar"]
    assert k["ar_over_30dpd"] <= k["overdue_ar"]
    assert k["worklist_calls"] + k["worklist_emails"] == k["worklist_customers"]
    assert k["as_of"] == AS_OF

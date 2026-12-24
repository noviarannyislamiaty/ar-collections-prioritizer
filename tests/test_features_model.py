import numpy as np
import pandas as pd
import pytest

from arcp.data import observe
from arcp.features import FEATURES, add_labels, build_features, company_dso, customer_dso
from arcp.model import (MATURITY_DAYS, LateModel, evaluate, risk_band, time_split, train_baseline,
                        train_model)
from tests.conftest import AS_OF


@pytest.fixture(scope="module")
def feats(obs):
    return build_features(obs)


def test_feature_columns_present_and_finite(feats):
    assert set(FEATURES) <= set(feats.columns)
    assert np.isfinite(feats[FEATURES].to_numpy(float)).all()


def test_one_row_per_invoice(feats, obs):
    assert len(feats) == len(obs.invoices)
    assert feats["invoice_id"].is_unique


def test_first_invoice_of_customer_has_empty_history(feats):
    first = feats.sort_values("issue_date").groupby("customer_id").head(1)
    assert (first["hist_n_closed"] == 0).all()
    assert (first["open_count_at_issue"] == 0).all()
    assert (first["amount_vs_hist_median"] == 1.0).all()


def test_segment_one_hot_sums_to_one(feats):
    seg = [c for c in FEATURES if c.startswith("seg_")]
    assert (feats[seg].sum(axis=1) == 1).all()


def test_overdue_count_le_open_count(feats):
    assert (feats["overdue_count_at_issue"] <= feats["open_count_at_issue"]).all()


def test_features_are_point_in_time(full):
    """Features of an invoice must not change when we observe the ledger later."""
    early = build_features(observe(full, "2026-06-30")).set_index("invoice_id")
    late = build_features(observe(full, AS_OF)).set_index("invoice_id")
    common = early.index[:500]
    pd.testing.assert_frame_equal(early.loc[common, FEATURES], late.loc[common, FEATURES])


def test_labels_logic():
    df = pd.DataFrame({
        "due_date": pd.to_datetime(["2026-01-01"] * 4),
        "closed_date": pd.to_datetime(["2026-01-20", "2026-02-15", None, None]),
    })
    lab = add_labels(df, "2026-01-25")
    assert lab["label_known"].tolist() == [True, True, False, False]
    assert lab["late30"].tolist()[:2] == [0, 1]
    lab2 = add_labels(df, "2026-03-01")
    assert lab2["label_known"].all()
    assert lab2["late30"].tolist() == [0, 1, 1, 1]


def test_exactly_30_days_is_not_late():
    df = pd.DataFrame({"due_date": pd.to_datetime(["2026-01-01"]), "closed_date": pd.to_datetime(["2026-01-31"])})
    assert add_labels(df, "2026-06-01")["late30"].iloc[0] == 0


def test_time_split_no_overlap_and_order(feats):
    split = pd.Timestamp(AS_OF) - pd.Timedelta(days=200)
    tr, te = time_split(feats, AS_OF, split)
    assert set(tr["invoice_id"]).isdisjoint(te["invoice_id"])
    assert tr["issue_date"].max() < split - pd.Timedelta(days=MATURITY_DAYS)
    assert te["issue_date"].min() >= split
    assert te["issue_date"].max() < pd.Timestamp(AS_OF) - pd.Timedelta(days=MATURITY_DAYS)


def test_train_labels_use_no_future_payments(feats):
    split = pd.Timestamp(AS_OF) - pd.Timedelta(days=200)
    tr, _ = time_split(feats, AS_OF, split)
    assert (tr["closed_date"].dropna() <= split).all()
    assert tr["label_known"].all()


def test_model_beats_climatology(result):
    m = result.metrics["model"]
    assert m["roc_auc"] > 0.65
    assert m["brier"] < m["brier_climatology"]


def test_model_reasonably_calibrated(result):
    assert result.metrics["model"]["ece"] < 0.08


def test_evaluate_perfect_and_random():
    y = np.array([0, 0, 1, 1] * 25)
    assert evaluate(y, y.astype(float))["roc_auc"] == 1.0
    r = evaluate(y, np.full(len(y), 0.5))
    assert r["roc_auc"] == 0.5
    assert r["brier"] == 0.25


def test_model_save_load_roundtrip(result, tmp_path):
    p = tmp_path / "m.joblib"
    result.model.save(p)
    back = LateModel.load(p)
    X = result.scored.head(20)
    assert np.allclose(back.predict_proba(X), result.model.predict_proba(X))


def test_probabilities_in_unit_interval(result):
    p = result.model.predict_proba(result.feats)
    assert ((p >= 0) & (p <= 1)).all()


def test_baseline_trains(feats):
    tr, te = time_split(feats, AS_OF, pd.Timestamp(AS_OF) - pd.Timedelta(days=200))
    b = train_baseline(tr)
    assert len(b.predict_proba(te)) == len(te)


def test_training_is_deterministic(feats):
    tr, te = time_split(feats, AS_OF, pd.Timestamp(AS_OF) - pd.Timedelta(days=200))
    a = train_model(tr, seed=1).predict_proba(te)
    b = train_model(tr, seed=1).predict_proba(te)
    assert np.allclose(a, b)


@pytest.mark.parametrize("p,band", [(0.05, "low"), (0.2, "medium"), (0.49, "medium"), (0.5, "high"), (1.0, "high")])
def test_risk_band(p, band):
    assert risk_band(p) == band


def test_dso_values(obs):
    d = customer_dso(obs, AS_OF)
    assert (d >= 0).all()
    c = company_dso(obs, AS_OF)
    assert 10 < c < 200

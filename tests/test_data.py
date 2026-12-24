import numpy as np
import pandas as pd

from arcp.data import generate_ledger, load_ledger, observe, save_ledger
from tests.conftest import AS_OF


def test_generator_is_deterministic():
    a = generate_ledger(n_customers=10, seed=3)
    b = generate_ledger(n_customers=10, seed=3)
    pd.testing.assert_frame_equal(a.invoices, b.invoices)
    pd.testing.assert_frame_equal(a.payments, b.payments)


def test_different_seed_differs():
    a = generate_ledger(n_customers=10, seed=3)
    b = generate_ledger(n_customers=10, seed=4)
    assert not a.invoices["amount"].equals(b.invoices["amount"])


def test_payments_sum_to_invoice_amount(full):
    s = full.payments.groupby("invoice_id")["amount"].sum()
    inv = full.invoices.set_index("invoice_id")["amount"]
    assert np.allclose(s.reindex(inv.index).to_numpy(), inv.to_numpy(), atol=0.02)


def test_due_date_equals_issue_plus_terms(full):
    d = (full.invoices["due_date"] - full.invoices["issue_date"]).dt.days
    assert (d == full.invoices["terms_days"]).all()


def test_payments_after_issue(full):
    m = full.payments.merge(full.invoices[["invoice_id", "issue_date"]], on="invoice_id")
    assert (m["payment_date"] > m["issue_date"]).all()


def test_customer_names_marked_fictional(full):
    assert full.customers["customer_name"].str.endswith("(fictional)").all()


def test_some_partial_payments_exist(full):
    assert (full.payments.groupby("invoice_id").size() > 1).any()


def test_observe_hides_future(full, obs):
    asof = pd.Timestamp(AS_OF)
    assert (obs.invoices["issue_date"] <= asof).all()
    assert (obs.payments["payment_date"] <= asof).all()
    assert len(obs.payments) < len(full.payments)


def test_observe_open_amount_consistent(obs):
    inv = obs.invoices
    assert np.allclose(inv["open_amount"] + inv["paid_to_date"], inv["amount"], atol=0.02)
    assert (inv.loc[inv["status"] == "paid", "open_amount"] == 0).all()
    assert inv.loc[inv["status"] == "paid", "closed_date"].notna().all()
    assert inv.loc[inv["status"] == "open", "closed_date"].isna().all()


def test_partially_paid_open_invoices_exist(obs):
    inv = obs.invoices
    assert ((inv["status"] == "open") & (inv["paid_to_date"] > 0)).any()


def test_save_and_load_roundtrip(obs, tmp_path):
    save_ledger(obs, tmp_path)
    back = load_ledger(tmp_path)
    assert len(back.invoices) == len(obs.invoices)
    assert back.invoices["due_date"].dtype.kind == "M"
    assert np.isclose(back.invoices["open_amount"].sum(), obs.invoices["open_amount"].sum())

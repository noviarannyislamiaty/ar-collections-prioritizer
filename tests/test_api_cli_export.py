import json

import openpyxl
import pytest
from fastapi.testclient import TestClient

from arcp.api import create_app
from arcp.cli import build_parser, main
from arcp.export import SHEETS, export_excel
from arcp.plots import aging_plot, calibration_plot


@pytest.fixture(scope="module")
def client(result):
    return TestClient(create_app(model=result.model))


GOOD = {"invoice_id": "T1", "amount": 12000, "terms_days": 30, "segment": "Construction", "days_past_due": 5,
        "hist_n_closed": 20, "hist_mean_dbt": 25, "hist_max_dbt": 80, "hist_share_late30": 0.4,
        "open_count_at_issue": 6, "overdue_count_at_issue": 3, "max_days_overdue_at_issue": 40,
        "utilization_at_issue": 0.8, "overdue_util_at_issue": 0.4}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["model_loaded"]


def test_score_valid(client):
    r = client.post("/score", json=GOOD)
    assert r.status_code == 200
    b = r.json()
    assert 0 <= b["p_late30"] <= 1 and b["invoice_id"] == "T1"
    assert abs(b["expected_cash_at_risk"] - 12000 * b["p_late30"]) < 0.02
    assert b["dunning_stage"] == "friendly"


def test_risky_history_scores_higher(client):
    clean = {"amount": 12000, "terms_days": 30, "segment": "Manufacturing", "hist_n_closed": 40,
             "hist_mean_dbt": -3, "hist_max_dbt": 5, "hist_share_late30": 0.0, "hist_avg_days_to_pay": 27,
             "recent_mean_dbt": -3, "tenure_months": 80}
    risky = dict(GOOD, recent_mean_dbt=45, hist_avg_days_to_pay=70)
    pc = client.post("/score", json=clean).json()["p_model"]
    pr = client.post("/score", json=risky).json()["p_model"]
    assert pr > pc


def test_already_late_is_certain(client):
    b = client.post("/score", json=dict(GOOD, days_past_due=45)).json()
    assert b["already_late"] and b["p_late30"] == 1.0 and b["risk_band"] == "high"


def test_open_amount_used(client):
    b = client.post("/score", json=dict(GOOD, open_amount=2000)).json()
    assert b["open_amount"] == 2000 and b["expected_cash_at_risk"] <= 2000


@pytest.mark.parametrize("bad", [{"amount": -5}, {"amount": 100, "segment": "Banking"},
                                 {"amount": 100, "open_amount": 500},
                                 {"amount": 100, "open_count_at_issue": 1, "overdue_count_at_issue": 3},
                                 {"amount": 100, "hist_share_late30": 1.5}])
def test_score_validation_errors(client, bad):
    assert client.post("/score", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/score/batch", json=[GOOD, dict(GOOD, invoice_id="T2", days_past_due=100)])
    assert r.status_code == 200 and [x["invoice_id"] for x in r.json()] == ["T1", "T2"]
    assert r.json()[1]["dunning_stage"] == "escalation"


def test_missing_model_returns_503(tmp_path):
    c = TestClient(create_app(model_path=str(tmp_path / "none.joblib")))
    assert c.post("/score", json=GOOD).status_code == 503


def test_excel_export_has_all_sheets(result, bt, tmp_path):
    p = export_excel(result, tmp_path / "r.xlsx", bt)
    wb = openpyxl.load_workbook(p, read_only=True)
    assert wb.sheetnames == SHEETS
    ws = wb["Worklist"]
    assert ws.max_row == len(result.worklist) + 1


def test_plots_written(result, tmp_path):
    a = calibration_plot(result.metrics, tmp_path / "c.png")
    b = aging_plot(result.aging_summary, tmp_path / "a.png", "2026-12-22")
    for f in (a, b):
        assert f.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_parser_defaults():
    a = build_parser().parse_args(["demo"])
    assert a.as_of == "2026-12-22" and a.collectors == 3


def test_cli_generate(tmp_path, capsys):
    main(["generate", "--customers", "5", "--data", str(tmp_path / "d")])
    out = json.loads(capsys.readouterr().out)
    assert out["customers"] == 5 and (tmp_path / "d" / "invoices.csv").exists()


def test_cli_score(result, tmp_path, capsys):
    mp = tmp_path / "m.joblib"
    result.model.save(mp)
    jp = tmp_path / "inv.json"
    jp.write_text(json.dumps([GOOD]))
    main(["score", str(jp), "--model", str(mp)])
    out = json.loads(capsys.readouterr().out)
    assert out[0]["invoice_id"] == "T1"


def test_example_invoice_file_is_valid(client):
    from pathlib import Path
    payload = json.loads((Path(__file__).resolve().parents[1] / "examples" / "invoice.json").read_text())
    r = client.post("/score", json=payload)
    assert r.status_code == 200 and r.json()["dunning_stage"] == "friendly"

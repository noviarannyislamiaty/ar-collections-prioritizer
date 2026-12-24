"""Excel / CSV / JSON exports."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SHEETS = ["Summary", "Worklist", "Aging", "Aging Summary", "Open Invoices", "Forecast", "Model Metrics",
          "Dunning Drafts", "Auto Reminders"]


def _metrics_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for name in ("model", "logistic_baseline", "rule_of_thumb"):
        m = {k: v for k, v in metrics[name].items() if k != "calibration"}
        rows.append({"scorer": name, **m})
    return pd.DataFrame(rows)


def export_excel(res, path, backtest: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([{"metric": k, "value": v} for k, v in res.kpis.items()])
    if backtest:
        summary = pd.concat([summary, pd.DataFrame([
            {"metric": "backtest_forecast_wape", "value": backtest["forecast_wape"]},
            {"metric": "backtest_due_date_baseline_wape", "value": backtest["due_date_baseline_wape"]},
            {"metric": "backtest_worklist_capture_all_late_cash",
             "value": backtest["capture_all_late_cash"]["model_worklist"]},
        ])], ignore_index=True)
    summary["value"] = summary["value"].astype(str)
    open_cols = ["invoice_id", "customer_id", "issue_date", "due_date", "amount", "paid_to_date", "open_amount",
                 "days_past_due", "aging_bucket", "p_model", "already_late", "p_late30", "expected_cash_at_risk"]
    oi = res.scored[open_cols].sort_values("expected_cash_at_risk", ascending=False).copy()
    oi["aging_bucket"] = oi["aging_bucket"].astype(str)
    drafts = pd.DataFrame([{k: d.get(k) for k in ("customer_id", "customer_name", "action", "stage", "total",
                                                    "subject", "body", "source")} for d in res.drafts + (res.auto_drafts or [])])
    fc = res.forecast.copy()
    for c in ("week_start", "week_end"):
        fc[c] = fc[c].dt.date
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        res.worklist.to_excel(xw, sheet_name="Worklist", index=False)
        res.aging.to_excel(xw, sheet_name="Aging", index=False)
        res.aging_summary.assign(bucket=res.aging_summary["bucket"].astype(str)).to_excel(
            xw, sheet_name="Aging Summary", index=False)
        oi.to_excel(xw, sheet_name="Open Invoices", index=False)
        fc.to_excel(xw, sheet_name="Forecast", index=False)
        _metrics_table(res.metrics).to_excel(xw, sheet_name="Model Metrics", index=False)
        drafts.to_excel(xw, sheet_name="Dunning Drafts", index=False)
        auto = res.auto_queue if res.auto_queue is not None else pd.DataFrame()
        auto.to_excel(xw, sheet_name="Auto Reminders", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = min(60, max(10, max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])))
                ws.column_dimensions[col[0].column_letter].width = width
    return path


def export_json(obj, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path

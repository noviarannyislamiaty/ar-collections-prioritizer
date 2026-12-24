"""Command-line interface: python -m arcp {generate,demo,score,serve}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_AS_OF = "2026-12-22"


def cmd_generate(a):
    from .data import generate_ledger, observe, save_ledger
    full = generate_ledger(n_customers=a.customers, seed=a.seed)
    obs = observe(full, a.as_of)
    save_ledger(obs, a.data)
    if a.with_truth:
        save_ledger(full, Path(a.data) / "_truth")
    print(json.dumps({"customers": len(obs.customers), "invoices": len(obs.invoices),
                      "payments": len(obs.payments), "folder": str(a.data)}))


def cmd_demo(a):
    from .data import generate_ledger, observe, save_ledger
    from .export import export_excel, export_json
    from .pipeline import backtest, run
    from .plots import aging_plot, calibration_plot, capture_plot, forecast_backtest_plot
    from .worklist import Capacity
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    docs = Path(a.docs)
    docs.mkdir(parents=True, exist_ok=True)
    cap = Capacity(collectors=a.collectors, minutes_per_collector=a.minutes)
    full = generate_ledger(n_customers=a.customers, seed=a.seed)
    obs = observe(full, a.as_of)
    save_ledger(obs, a.data)
    res = run(obs, a.as_of, cap, seed=a.seed)
    bt = backtest(full, a.as_of, cap=cap, seed=a.seed)
    res.model.save(out / "model.joblib")
    export_excel(res, out / "ar_collections_report.xlsx", bt)
    res.worklist.to_csv(out / "worklist_today.csv", index=False)
    res.aging.to_csv(out / "aging_report.csv", index=False)
    res.forecast.to_csv(out / "forecast_4w.csv", index=False)
    lines = []
    samples = res.drafts[:3] + [d for d in res.auto_drafts if d["stage"] == "friendly"][:1] + \
        [d for d in res.auto_drafts if d["stage"] == "courtesy"][:1]
    for d in samples:
        lines += [f"## {d['customer_name']} ({d['customer_id']}) - {d['stage']} / {d['action']}",
                  f"**Subject:** {d['subject']}", "", "```", d["body"], "```", ""]
    (out / "sample_dunning_letters.md").write_text("\n".join(lines))
    metrics = {"kpis": res.kpis, "evaluation": res.metrics, "backtest": bt}
    export_json(metrics, out / "metrics.json")
    calibration_plot(res.metrics, docs / "calibration.png")
    aging_plot(res.aging_summary, docs / "aging.png", res.kpis["as_of"])
    forecast_backtest_plot(bt, docs / "forecast_backtest.png")
    capture_plot(bt, docs / "worklist_capture.png")
    m = res.metrics["model"]
    print(json.dumps({"kpis": res.kpis,
                      "holdout": {k: m[k] for k in ("n", "roc_auc", "brier", "brier_climatology", "ece")},
                      "backtest": {k: bt[k] for k in ("forecast_wape", "due_date_baseline_wape",
                                                      "capture_all_late_cash")}}, indent=2))


def cmd_score(a):
    from .api import InvoiceIn, _score
    from .model import LateModel
    m = LateModel.load(a.model)
    payload = json.loads(Path(a.json).read_text() if a.json != "-" else sys.stdin.read())
    items = payload if isinstance(payload, list) else [payload]
    print(json.dumps([_score(m, InvoiceIn(**i)).model_dump() for i in items], indent=2))


def cmd_serve(a):  # pragma: no cover - starts a server
    import os

    import uvicorn
    os.environ["ARCP_MODEL"] = a.model
    uvicorn.run("arcp.api:app", host=a.host, port=a.port)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="arcp", description="AR collections late-pay risk & dunning plan")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="generate synthetic AR ledger (observed as of a date)")
    g.add_argument("--customers", type=int, default=400)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--as-of", default=DEFAULT_AS_OF)
    g.add_argument("--data", default="data")
    g.add_argument("--with-truth", action="store_true", help="also save the full future ledger")
    g.set_defaults(func=cmd_generate)
    d = sub.add_parser("demo", help="end-to-end run: model, worklist, aging, forecast, letters, Excel, charts")
    d.add_argument("--customers", type=int, default=400)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--as-of", default=DEFAULT_AS_OF)
    d.add_argument("--collectors", type=int, default=3)
    d.add_argument("--minutes", type=int, default=300, help="collector minutes per day")
    d.add_argument("--data", default="data")
    d.add_argument("--out", default="outputs")
    d.add_argument("--docs", default="docs")
    d.set_defaults(func=cmd_demo)
    s = sub.add_parser("score", help="score invoice JSON (object or list) with a saved model")
    s.add_argument("json", help="path to JSON file or - for stdin")
    s.add_argument("--model", default="outputs/model.joblib")
    s.set_defaults(func=cmd_score)
    v = sub.add_parser("serve", help="run the FastAPI scoring service")
    v.add_argument("--model", default="outputs/model.joblib")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.set_defaults(func=cmd_serve)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()

# AR Collections: Late-Pay Risk & Dunning Plan

Late-payment risk scoring, a capacity-aware daily call/email worklist, AR aging, a 4-week cash forecast and
escalating dunning drafts for a B2B wholesaler's receivables ledger.

> **Fictional client, synthetic data.** "Northgate Industrial Supply Co." and every customer name are invented
> (marked "(fictional)"). All data is generated in code (`arcp/data.py`); no real company or person is represented.

## Client problem

Northgate (fictional) sells industrial supplies on 30/45/60-day terms to ~400 business customers. Overdue
receivables were growing and the three-person collections team chased invoices in no particular order, so
large, likely-to-slip balances were often reached too late. Finance also had no reliable view of how much cash
would actually arrive over the next few weeks.

## Solution

| Step | What it does | Module |
|---|---|---|
| Synthetic ledger | Customers, invoices, terms, partial and late payments, drifting customer risk, distress episodes. `observe(as_of)` hides everything after a date, so every step only uses data that existed then. | `arcp/data.py` |
| Features | Point-in-time features per invoice at issue date: customer days-beyond-terms history (mean, max, recent 180 days), share paid >30 days late, share of partial payments, average days-to-pay, open and overdue exposure vs credit limit, invoice size vs customer's typical size, tenure, Q4 flag, segment. Customer and company DSO (90-day). | `arcp/features.py` |
| Model | Histogram gradient boosting + isotonic calibration (`CalibratedClassifierCV`) predicting **P(invoice paid >30 days after due date)**. Strict time-based split with a 100-day maturity window, so no label uses future payments. Compared with a logistic baseline and the collector rule of thumb (customer's historical late share). | `arcp/model.py` |
| Cash at risk and worklist | Expected cash at risk = open amount × P(late). Items already >30 days past due get P = 1. Customers are ranked by summed cash at risk × urgency (1.0 to 2.0 by days past due). A greedy fill of collector minutes (default 3 × 300 min; call 15 min, email 5 min) gives today's list, balanced across collectors. Early-stage accounts not on the list get an automated reminder that uses no collector time. | `arcp/worklist.py` |
| Aging | Current / 1-30 / 31-60 / 61-90 / 90+ by customer, with totals and share over 60 days. | `arcp/aging.py` |
| Forecast | For each open item, the empirical days-beyond-terms distribution of mature historical invoices in the same risk bucket, conditioned on "not paid yet", gives the probability of payment in each of the next 4 weeks. | `arcp/forecast.py` |
| Dunning drafts | Five escalating tones (courtesy, friendly, firm, final notice, escalation) from offline templates. An optional LLM adapter takes any `callable(prompt) -> str`, checks the output (exact total, every invoice id, no threats) and falls back to the template otherwise. | `arcp/dunning.py` |
| Outputs | Excel workbook (9 sheets), CSVs, JSON metrics, PNG charts, FastAPI `/score`, CLI. | `arcp/export.py`, `arcp/api.py`, `arcp/cli.py` |

```
generate_ledger ──► observe(as_of) ──► build_features ──► time_split ──► calibrated model ──► metrics
                                              │                                   │
                                              └──────► score open items ◄────────┘
                                                          │
                     aging report ◄───────────────────────┼──► customer priorities ──► worklist + auto reminders ──► dunning drafts
                                                          └──► 4-week forecast
                                                                     │
                                Excel / CSV / JSON / PNG ◄───────────┘      FastAPI /score · CLI
```

## How to run

```bash
python3 -m pip install -r requirements.txt
python3 -m arcp demo                      # data/ + outputs/ + docs/*.png (about 40 s)
python3 -m pytest -q                      # 108 tests
python3 -m arcp score examples/invoice.json --model outputs/model.joblib
python3 -m arcp serve --model outputs/model.joblib   # then POST http://127.0.0.1:8000/score
python3 -m arcp generate --customers 400 --as-of 2026-12-22 --data data
```

Demo options: `--collectors 3 --minutes 300 --customers 400 --seed 42 --as-of 2026-12-22`.

## Measured demo results

From `python3 -m arcp demo` (seed 42, 400 customers, as of 2026-12-22). Full output is in `outputs/metrics.json`
and `outputs/demo_stdout.json`.

**Ledger:** 46,855 invoices and 53,965 payments visible as of the date; 3,468 open invoices, open AR
$21,235,271.74, of which $6,539,642.99 is overdue and $3,377,558.87 is more than 30 days past due. Company DSO
(90-day) is 56.6 days.

**Model (time-based hold-out):** trained on 27,901 invoices issued before 2026-02-25 with labels known by the
2026-06-05 split; tested on 6,280 invoices issued 2026-06-05 to 2026-09-13 (late rate 16.7%).

| Scorer | ROC-AUC | PR-AUC | Brier | ECE | Late rate in top 10% |
|---|---|---|---|---|---|
| **Calibrated gradient boosting** | **0.788** | **0.451** | **0.1166** | **0.020** | **53.8%** |
| Logistic regression baseline | 0.778 | 0.431 | 0.1216 | 0.054 | 51.4% |
| Rule of thumb (customer's historical late share) | 0.764 | 0.415 | 0.1203 | 0.030 | 49.8% |
| Constant base rate | 0.500 | n/a | 0.1391 | n/a | n/a |

**Backtest (pipeline re-run as of 2026-11-24, graded on the next 28 days of the synthetic ledger):**

* 4-week collections forecast: WAPE **6.0%** (total −4.6%), against 68.2% for the "paid on due date" baseline.
* Same collector capacity (60 calls), share of eventually-late open cash on day 1's list:
  model worklist **65.3%**, largest balance first 63.8%, oldest item first 45.6%, random order 22.5% (mean of 200).
  For cash that was *not yet* late on the backtest date, largest-balance-first scored 63.8% and the model
  worklist 60.7%, so the gain over a simple balance sort here comes mainly from accounts that are already late.

**Today's plan:** 60 customer calls (900 of 900 collector minutes), 123 automated reminder emails, expected cash
at risk $7,568,756.74 ($4,191,197.87 of it on items not yet 30 days late). Forecast collections for the next 4
weeks: $9,182,341.30.

![Calibration](docs/calibration.png)
![Aging](docs/aging.png)
![Forecast backtest](docs/forecast_backtest.png)
![Worklist capture](docs/worklist_capture.png)

## Outputs

* `outputs/ar_collections_report.xlsx`: Summary, Worklist, Aging, Aging Summary, Open Invoices, Forecast,
  Model Metrics, Dunning Drafts, Auto Reminders
* `outputs/worklist_today.csv`, `aging_report.csv`, `forecast_4w.csv`, `metrics.json`, `model.joblib`
* `outputs/sample_dunning_letters.md`: sample letters at several tones
* `data/customers.csv`, `invoices.csv`, `payments.csv`: the generated ledger as of 2026-12-22

## API

`POST /score` takes an invoice and the customer history known at issue, and returns `p_model`, `p_late30`,
`already_late`, `risk_band`, `expected_cash_at_risk` and `dunning_stage`. `POST /score/batch` accepts up to 1,000
invoices. `GET /health` reports status. Invalid input (negative amount, unknown segment, open amount above
invoice amount, more overdue than open items, shares outside 0 to 1) returns 422. A missing model file returns 503.

## What is tested and what is not

**Tested (108 pytest tests, about 15 s on an 80-customer ledger):** generator determinism and accounting
identities; `observe` hides future data; point-in-time features (unchanged when the ledger is observed later);
label edge cases (exactly 30 days is not late); time split with no overlap and no future payments in training
labels; the model beats the base rate and is calibrated (ECE < 0.08); save/load; aging bucket boundaries and
totals; cash-at-risk formula; worklist capacity, ordering, call/email rules, collector balance and skipping
items that don't fit; forecast conditioning maths, due-date baseline and WAPE; the backtest beats the baselines;
all dunning tones (lawful wording, totals, invoice ids); LLM adapter accept, reject and error fallback using
**fake** callables; FastAPI endpoints via `TestClient` (valid, batch, already late, validation errors, missing
model); Excel sheets; PNG files; CLI `generate` and `score`.

**Not tested:**
* No real LLM was called. `anthropic_client()` is an optional, untested factory (needs the `anthropic` package,
  an `ANTHROPIC_API_KEY` and a model id you choose).
* `arcp serve` (uvicorn) was not started in tests. The endpoints were exercised in-process.
* No real customer data. All numbers above come from synthetic data with known generating rules, so real ledgers
  will score differently. The model needs retraining and recalibration on the client's own history.
* Forecast limits: it treats the remaining open amount as one payment and does not model new invoices issued
  during the 4 weeks. The model scores an invoice at its issue date; it does not update P(late) as an item ages,
  apart from setting items already >30 days past due to 1.0.

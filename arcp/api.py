"""FastAPI service: score a single open invoice (or a batch)."""
from __future__ import annotations

import math
import os
from typing import List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from . import LATE_THRESHOLD_DAYS, __version__
from .data import SEGMENTS
from .dunning import stage_for
from .features import FEATURES
from .model import LateModel, risk_band


class InvoiceIn(BaseModel):
    invoice_id: str = "ad-hoc"
    amount: float = Field(gt=0)
    open_amount: Optional[float] = Field(default=None, ge=0)
    terms_days: int = Field(default=30, ge=0, le=180)
    segment: Literal[tuple(SEGMENTS)] = "Retail Hardware"  # type: ignore[valid-type]
    days_past_due: int = Field(default=-30, ge=-365, le=3650)
    # customer history known at invoice issue (defaults = brand-new customer)
    hist_n_closed: int = Field(default=0, ge=0)
    hist_mean_dbt: float = 0.0
    hist_max_dbt: float = 0.0
    hist_share_late30: float = Field(default=0.0, ge=0, le=1)
    hist_share_partial: float = Field(default=0.0, ge=0, le=1)
    hist_avg_days_to_pay: Optional[float] = None
    recent_mean_dbt: float = 0.0
    hist_median_amount: Optional[float] = Field(default=None, gt=0)
    open_count_at_issue: int = Field(default=0, ge=0)
    overdue_count_at_issue: int = Field(default=0, ge=0)
    max_days_overdue_at_issue: float = Field(default=0.0, ge=0)
    utilization_at_issue: float = Field(default=0.0, ge=0)
    overdue_util_at_issue: float = Field(default=0.0, ge=0)
    tenure_months: float = Field(default=12.0, ge=0)
    issue_month: int = Field(default=6, ge=1, le=12)

    @model_validator(mode="after")
    def _check(self):
        if self.open_amount is not None and self.open_amount > self.amount + 0.01:
            raise ValueError("open_amount cannot exceed amount")
        if self.overdue_count_at_issue > self.open_count_at_issue:
            raise ValueError("overdue_count_at_issue cannot exceed open_count_at_issue")
        return self

    def to_features(self) -> dict:
        f = {
            "terms_days": float(self.terms_days), "log_amount": math.log1p(self.amount),
            "amount_vs_hist_median": self.amount / self.hist_median_amount if self.hist_median_amount else 1.0,
            "hist_n_closed": float(self.hist_n_closed), "hist_mean_dbt": self.hist_mean_dbt,
            "hist_max_dbt": self.hist_max_dbt, "hist_share_late30": self.hist_share_late30,
            "hist_share_partial": self.hist_share_partial,
            "hist_avg_days_to_pay": self.hist_avg_days_to_pay if self.hist_avg_days_to_pay is not None
            else float(self.terms_days),
            "recent_mean_dbt": self.recent_mean_dbt, "open_count_at_issue": float(self.open_count_at_issue),
            "overdue_count_at_issue": float(self.overdue_count_at_issue),
            "max_days_overdue_at_issue": self.max_days_overdue_at_issue,
            "utilization_at_issue": self.utilization_at_issue, "overdue_util_at_issue": self.overdue_util_at_issue,
            "tenure_months": self.tenure_months, "is_q4": float(self.issue_month in (11, 12)),
        }
        for s in SEGMENTS:
            f[f"seg_{s}"] = float(self.segment == s)
        return f


class ScoreOut(BaseModel):
    invoice_id: str
    p_model: float
    p_late30: float
    already_late: bool
    risk_band: str
    open_amount: float
    expected_cash_at_risk: float
    dunning_stage: str


def _score(model: LateModel, inv: InvoiceIn) -> ScoreOut:
    X = pd.DataFrame([inv.to_features()])[FEATURES]
    p = float(model.predict_proba(X)[0])
    late = inv.days_past_due > LATE_THRESHOLD_DAYS
    pl = 1.0 if late else round(p, 4)
    open_amt = inv.amount if inv.open_amount is None else inv.open_amount
    return ScoreOut(invoice_id=inv.invoice_id, p_model=round(p, 4), p_late30=round(pl, 4), already_late=late,
                    risk_band=risk_band(pl), open_amount=round(open_amt, 2),
                    expected_cash_at_risk=round(open_amt * pl, 2), dunning_stage=stage_for(inv.days_past_due))


def create_app(model: Optional[LateModel] = None, model_path: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="AR Collections Prioritizer", version=__version__,
                  description="Late-payment risk scoring for a fictional wholesaler's receivables.")
    state = {"model": model}

    def get_model() -> LateModel:
        if state["model"] is None:
            path = model_path or os.environ.get("ARCP_MODEL", "outputs/model.joblib")
            if not os.path.exists(path):
                raise HTTPException(status_code=503, detail=f"model not found at {path}; run `python -m arcp demo`")
            state["model"] = LateModel.load(path)
        return state["model"]

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "model_loaded": state["model"] is not None}

    @app.post("/score", response_model=ScoreOut)
    def score(inv: InvoiceIn):
        return _score(get_model(), inv)

    @app.post("/score/batch", response_model=List[ScoreOut])
    def score_batch(invs: List[InvoiceIn]):
        if len(invs) > 1000:
            raise HTTPException(status_code=413, detail="max 1000 invoices per batch")
        m = get_model()
        return [_score(m, i) for i in invs]

    return app


app = create_app()

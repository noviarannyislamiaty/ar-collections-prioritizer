"""Dunning letter drafts at escalating tone.

Offline mode (default) fills deterministic templates and is fully tested.
`LLMDunningWriter` is an optional adapter: give it any `callable(prompt)->str`
(e.g. a real LLM client). Its output is validated (must mention the total and
every invoice id, no forbidden threats) and falls back to the template if not.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from . import CLIENT_NAME

STAGES = ["courtesy", "friendly", "firm", "final_notice", "escalation"]

_SUBJECT = {
    "courtesy": "Upcoming payment reminder - {n} invoice(s), ${total}",
    "friendly": "Friendly reminder: ${total} now past due",
    "firm": "Second notice: ${total} overdue - please arrange payment",
    "final_notice": "FINAL NOTICE: ${total} overdue - account on credit hold review",
    "escalation": "Account escalation: ${total} seriously overdue",
}
_BODY = {
    "courtesy": ("Hello {customer},\n\nThis is a courtesy note that the invoice(s) below fall due soon. "
                 "If payment is already scheduled, thank you - no action is needed."),
    "friendly": ("Hello {customer},\n\nOur records show the invoice(s) below are now {dpd} days past due. "
                 "It may simply have slipped through - could you let us know when we can expect payment?"),
    "firm": ("Dear {customer},\n\nDespite our earlier reminder, the invoice(s) below remain unpaid and are "
             "{dpd} days past due. Please arrange payment within 7 days or contact us to agree a payment plan."),
    "final_notice": ("Dear {customer},\n\nThe invoice(s) below are {dpd} days past due. Unless payment or an "
                     "agreed payment plan is in place within 7 days, new orders will be placed on credit hold "
                     "in line with our terms of sale."),
    "escalation": ("Dear {customer},\n\nThe balance below is {dpd} days past due and has been referred to our "
                   "credit manager. Please contact us within 5 business days to resolve it; otherwise we will "
                   "follow the next steps set out in our terms of sale."),
}
FORBIDDEN = ["arrest", "jail", "police", "lawsuit today", "sue you", "criminal"]


def stage_for(max_dpd: int) -> str:
    if max_dpd <= 0:
        return "courtesy"
    if max_dpd <= 15:
        return "friendly"
    if max_dpd <= 45:
        return "firm"
    if max_dpd <= 90:
        return "final_notice"
    return "escalation"


@dataclass
class LetterInput:
    customer_name: str
    invoices: list  # list of (invoice_id, due_date_str, open_amount)
    max_dpd: int
    sender: str = CLIENT_NAME
    not_yet_due_total: float = 0.0  # other open items, mentioned for information only

    @property
    def total(self) -> float:
        return round(sum(a for _, _, a in self.invoices), 2)


def render_template(li: LetterInput, stage: Optional[str] = None) -> dict:
    stage = stage or stage_for(li.max_dpd)
    total = f"{li.total:,.2f}"
    lines = "\n".join(f"  - {iid}  due {due}  ${amt:,.2f}" for iid, due, amt in li.invoices)
    body = (_BODY[stage].format(customer=li.customer_name, dpd=max(li.max_dpd, 0))
            + f"\n\n{lines}\n  Total {'due' if stage == 'courtesy' else 'overdue'}: ${total}\n"
            + (f"  (A further ${li.not_yet_due_total:,.2f} is not yet due and is not included above.)\n"
               if li.not_yet_due_total > 0 else "")
            + "\n"
            + "If you believe any item is incorrect, reply and we will review it promptly.\n\n"
            + f"Kind regards,\n[Collector name]\nAccounts Receivable, {li.sender}")
    return {"stage": stage, "subject": _SUBJECT[stage].format(n=len(li.invoices), total=total),
            "body": body, "source": "template"}


def validate_letter(text: str, li: LetterInput) -> list:
    problems = []
    if f"{li.total:,.2f}" not in text:
        problems.append("total missing")
    for iid, _, _ in li.invoices:
        if iid not in text:
            problems.append(f"invoice {iid} missing")
    low = text.lower()
    problems += [f"forbidden phrase: {w}" for w in FORBIDDEN if w in low]
    return problems


def build_prompt(li: LetterInput, stage: str) -> str:
    inv = "; ".join(f"{i} due {d} ${a:,.2f}" for i, d, a in li.invoices)
    return (f"Write a concise B2B collections email body. Tone: {stage}. Sender: {li.sender}. "
            f"Customer: {li.customer_name}. Days past due: {li.max_dpd}. Invoices: {inv}. "
            f"Total outstanding: ${li.total:,.2f}. Mention every invoice id and the exact total. "
            "Be professional and lawful; no threats, no legal claims beyond 'our terms of sale'.")


class LLMDunningWriter:
    """Optional LLM adapter. `client` is any callable(prompt) -> str."""

    def __init__(self, client: Callable[[str], str]):
        self.client = client

    def draft(self, li: LetterInput, stage: Optional[str] = None) -> dict:
        stage = stage or stage_for(li.max_dpd)
        fallback = render_template(li, stage)
        try:
            text = self.client(build_prompt(li, stage))
        except Exception as exc:  # network / quota errors -> deterministic fallback
            fallback["note"] = f"llm_error: {type(exc).__name__}"
            return fallback
        problems = validate_letter(text or "", li)
        if problems:
            fallback["note"] = "llm_output_rejected: " + "; ".join(problems)
            return fallback
        return {"stage": stage, "subject": fallback["subject"], "body": text, "source": "llm"}


def anthropic_client(model: str) -> Callable[[str], str]:  # pragma: no cover
    """Real-LLM client factory (NOT exercised by tests; needs `anthropic`, ANTHROPIC_API_KEY and a model id you choose)."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY not set; use offline templates")
    import anthropic

    api = anthropic.Anthropic()

    def call(prompt: str) -> str:
        msg = api.messages.create(model=model, max_tokens=600, messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    return call


def drafts_for_worklist(worklist, scored, writer: Optional[LLMDunningWriter] = None) -> list:
    out = []
    by_cust = scored.groupby("customer_id")
    for r in worklist.itertuples(index=False):
        items = by_cust.get_group(r.customer_id).sort_values("due_date")
        overdue = items[items["days_past_due"] > 0]
        listed = overdue if len(overdue) else items
        rest = float(items.loc[~items.index.isin(listed.index), "open_amount"].sum())
        li = LetterInput(r.customer_name, [(i.invoice_id, i.due_date.strftime("%Y-%m-%d"), float(i.open_amount))
                                           for i in listed.itertuples()], int(r.max_dpd),
                         not_yet_due_total=round(rest, 2))
        d = writer.draft(li) if writer else render_template(li)
        d.update(customer_id=r.customer_id, customer_name=r.customer_name, action=r.action,
                 total=li.total)
        out.append(d)
    return out

import pytest

from arcp.dunning import (FORBIDDEN, LetterInput, LLMDunningWriter, build_prompt, render_template, stage_for,
                          validate_letter)


@pytest.fixture
def li():
    return LetterInput("Test Co (fictional)", [("INV1", "2026-11-01", 1000.0), ("INV2", "2026-11-15", 250.5)], 40)


@pytest.mark.parametrize("dpd,stage", [(-3, "courtesy"), (0, "courtesy"), (1, "friendly"), (15, "friendly"),
                                       (16, "firm"), (45, "firm"), (46, "final_notice"), (90, "final_notice"),
                                       (91, "escalation")])
def test_stage_for(dpd, stage):
    assert stage_for(dpd) == stage


def test_template_contains_total_and_ids(li):
    d = render_template(li)
    assert d["stage"] == "firm" and d["source"] == "template"
    assert "1,250.50" in d["body"] and "1,250.50" in d["subject"]
    assert validate_letter(d["body"], li) == []


@pytest.mark.parametrize("stage", ["courtesy", "friendly", "firm", "final_notice", "escalation"])
def test_all_templates_are_lawful_and_valid(li, stage):
    body = render_template(li, stage)["body"]
    assert not any(w in body.lower() for w in FORBIDDEN)
    assert validate_letter(body, li) == []
    assert "(fictional)" in body


def test_tone_escalates(li):
    assert "FINAL NOTICE" in render_template(li, "final_notice")["subject"]
    assert "Friendly" in render_template(li, "friendly")["subject"]


def test_not_yet_due_note():
    li = LetterInput("X (fictional)", [("INV9", "2026-11-01", 10.0)], 20, not_yet_due_total=99.0)
    assert "99.00 is not yet due" in render_template(li)["body"]


def test_validate_flags_problems(li):
    probs = validate_letter("Pay INV1 now or we call the police", li)
    assert "total missing" in probs
    assert any("INV2" in p for p in probs)
    assert any("police" in p for p in probs)


def test_prompt_contains_facts(li):
    p = build_prompt(li, "firm")
    assert "INV1" in p and "INV2" in p and "$1,250.50" in p and "firm" in p


def test_llm_adapter_accepts_valid_output(li):
    w = LLMDunningWriter(lambda prompt: "Hi, INV1 and INV2 total $1,250.50 are overdue. Thanks.")
    d = w.draft(li)
    assert d["source"] == "llm"


def test_llm_adapter_rejects_invalid_output(li):
    d = LLMDunningWriter(lambda prompt: "Pay up or we sue you").draft(li)
    assert d["source"] == "template" and d["note"].startswith("llm_output_rejected")


def test_llm_adapter_falls_back_on_error(li):
    def boom(prompt):
        raise TimeoutError("offline")
    d = LLMDunningWriter(boom).draft(li)
    assert d["source"] == "template" and "TimeoutError" in d["note"]


def test_pipeline_drafts_one_per_worklist_customer(result):
    assert len(result.drafts) == len(result.worklist)
    for d, r in zip(result.drafts, result.worklist.itertuples()):
        assert d["customer_id"] == r.customer_id
        assert d["stage"] == r.dunning_stage

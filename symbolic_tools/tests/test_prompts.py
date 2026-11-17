import json

import pytest

from symbolic_tools.benchmark_io import load_inputs
from symbolic_tools.prompts import initial_messages, repair_message, final_message, parse_final_answer
from symbolic_tools.query import Registry, Symbol


@pytest.fixture
def registry():
    return Registry("example-v1", frozenset({"Complaint"}),
                    (Symbol("Received", (("Complaint",),), "A complaint was received."),),
                    (Symbol("Acknowledge", (("Complaint",),), "An acknowledgment action."),), False)


def test_text_contains_full_law_and_original_question_only():
    questions, passages = load_inputs()
    messages = initial_messages("TEXT", questions[0], passages)
    payload = json.loads(messages[1]["content"])
    assert set(payload) == {"legal_context", "situation", "hypothesis"}
    assert len(payload["legal_context"]) == 22
    assert payload["situation"] == questions[0].situation
    assert payload["hypothesis"] == questions[0].hypothesis
    assert "Entailment" in messages[0]["content"]  # label definition, never item gold
    assert "query_interface" not in payload


@pytest.mark.parametrize("condition", ["DDL", "NEOD"])
def test_tool_prompt_contains_interface_not_formal_rules_or_gold(registry, condition):
    questions, passages = load_inputs()
    messages = initial_messages(condition, questions[0], passages, registry)
    payload = json.loads(messages[1]["content"])
    assert set(payload) == {"legal_context", "situation", "hypothesis", "query_interface"}
    assert payload["query_interface"]["schema_version"] == registry.version
    assert "Received" in messages[1]["content"]
    for forbidden in ("gold_label", "rationale", "RelevantSections", "reference_query", "rule_body"):
        assert forbidden not in messages[1]["content"]
    assert "up to three submissions" in messages[0]["content"]


def test_condition_boundary_and_full_context_enforced(registry):
    questions, passages = load_inputs()
    with pytest.raises(ValueError):
        initial_messages("TEXT", questions[0], passages, registry)
    with pytest.raises(ValueError):
        initial_messages("DDL", questions[0], passages)
    with pytest.raises(ValueError):
        initial_messages("TEXT", questions[0], passages[:1])
    with pytest.raises(ValueError):
        initial_messages("TEXT", questions[0], (passages[0],) * 22)


def test_repair_has_machine_diagnostics_only():
    message = repair_message(status="arity_error", path="$.facts[0]", diagnostic="expected 2 arguments", completed_attempt=1)
    assert '"remaining_attempts": 2' in message["content"]
    assert "Do not invent facts" in message["content"]
    with pytest.raises(ValueError):
        repair_message(status="Entailment", path="", diagnostic="", completed_attempt=1)
    with pytest.raises(ValueError):
        repair_message(status="arity_error", path="", diagnostic="", completed_attempt=3)


def test_final_result_shows_label_and_checks_without_internal_smt():
    message = final_message(status="Entailment", label="Entailment",
                            checks={"consistency": "sat", "entailment": "unsat", "contradiction": "sat"},
                            hypothesis={"op": "pred", "name": "H", "args": []}, trace_id="trace-1")
    assert '"label": "Entailment"' in message["content"]
    assert '"entailment": "unsat"' in message["content"]
    assert "Tool use is finished" in message["content"]
    with pytest.raises(ValueError):
        final_message(status="inconsistent", label="Entailment", checks={}, hypothesis=None, trace_id="x")


def test_final_failure_does_not_fabricate_label():
    message = final_message(status="solver_timeout", label=None, checks={"consistency": "unknown"}, hypothesis=None, trace_id="x")
    assert '"label": null' in message["content"]
    assert "may answer from the supplied legal text or abstain" in message["content"]


def test_parse_final_answer_is_strict_and_does_not_infer_label():
    good = {"label": "Entailment", "justification": "The supplied clause requires it.", "cited_sections": ["a"]}
    assert parse_final_answer(json.dumps(good), {"a"}) == good
    for invalid in [dict(good, label="yes"), dict(good, cited_sections=["missing"]),
                    dict(good, gold="Entailment"), dict(good, cited_sections=["a", "a"]),
                    dict(good, justification="")]:
        with pytest.raises(ValueError):
            parse_final_answer(json.dumps(invalid), {"a"})

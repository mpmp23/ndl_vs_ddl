"""Model-facing prompt allowlists. No gold, formal legal rules, or reference queries."""
from __future__ import annotations

import json

from .benchmark_io import Passage, Question, model_input
from .query import Registry

LABELS = {"Entailment", "Contradiction", "NotMentioned", "Abstain"}
REPAIR_STATUSES = {"invalid_request", "type_error", "arity_error", "unbound_variable",
                   "unknown_symbol", "query_construction_error", "solver_timeout", "solver_unknown"}

ANSWER_FORMAT = """Return one JSON object, without Markdown, with exactly these fields:
label: Entailment, Contradiction, NotMentioned, or Abstain;
justification: a brief source-grounded explanation;
cited_sections: a list of source passage IDs supporting your answer.
Entailment means the hypothesis follows; Contradiction means its negation follows;
NotMentioned means neither follows. Unknown information is not automatically false.
Abstain is an operational inability to answer, not a synonym for NotMentioned."""

QUERY_FORMAT = """Encode the supplied situation and hypothesis yourself. The legal rules
are fixed inside the tool: do not regenerate, alter, or inject legal rules.
Return one JSON request, without Markdown, with exactly:
schema_version (from interface), entities (list of {id,type}), facts (list of expressions),
hypothesis (one expression). Declare entity identifiers before using them.
Expression syntax:
  predicate: {"op":"pred","name":"<declared symbol>","args":[<terms>]}
  conjunction/disjunction: {"op":"and" or "or","args":[<expressions>]}
  negation: {"op":"not","arg":<expression>}
  obligation/permission/prohibition: {"op":"O" or "P" or "F","arg":<action expression>}
  action quantifier, only if supported by interface:
    {"op":"exists" or "forall","vars":[{"id":"$variable","type":"<type>"}],"arg":<action expression>}
Terms are declared entity identifiers, scoped $variables, or JSON integers as allowed
by the symbol signature. Facts use factual symbols; O/P/F are allowed only in the
hypothesis and contain action symbols. Quantification is allowed only inside action
descriptions when action_quantifiers is true. Do not use implication or add symbols.
Entity declarations specify types, not relationships or occurrences. Encode all
explicitly stated case relationships and event roles using the documented symbols;
do not treat SupplierParty, ConsumerParty, and Agent as interchangeable. For receipt,
the Agent is the receiving supplier. A Case fact states the supplied supplier-consumer-
complaint relationship. Encode it when that relationship is stated in the situation.
Only encode facts actually supplied in the situation. Preserve uncertainty, participants,
negation, and temporal anchors. An obligation does not imply actual occurrence.
You may make up to three submissions, but only retry after an eligible execution error.
Stop after any valid E/C/N result. Do not revise a valid query to seek a preferred answer.
If unable to submit or repair, return {"stop":true,"reason":"<brief reason>"}.
The tool's result classifies your encoded hypothesis; you remain responsible for its fidelity."""


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def initial_messages(condition: str, question: Question, passages: tuple[Passage, ...],
                     registry: Registry | None = None) -> list[dict]:
    if condition not in {"TEXT", "DDL", "NEOD"}:
        raise ValueError("unknown condition")
    if len(passages) != 22 or len({p.passage_id for p in passages}) != 22:
        raise ValueError("all 22 distinct legal passages must be supplied")
    payload = model_input(question, passages)
    if condition == "TEXT":
        if registry is not None:
            raise ValueError("TEXT must not receive a formal interface")
        system = "Answer using the supplied complete legal corpus and stipulated situation.\n" + ANSWER_FORMAT
    else:
        if not isinstance(registry, Registry):
            raise ValueError("tool conditions require an interface registry")
        payload["query_interface"] = registry.interface()
        system = f"You are using the {condition} symbolic legal tool.\n" + QUERY_FORMAT
    return [{"role": "system", "content": system}, {"role": "user", "content": _json(payload)}]


def repair_message(*, status: str, path: str, diagnostic: str,
                   completed_attempt: int) -> dict:
    if status not in REPAIR_STATUSES:
        raise ValueError("a terminal or valid outcome cannot trigger repair")
    if type(completed_attempt) is not int or completed_attempt not in (1, 2):
        raise ValueError("repair is available only after attempts 1 or 2")
    if not all(isinstance(value, str) for value in (path, diagnostic)):
        raise ValueError("diagnostic fields must be text")
    # No gold, whole result object, rules, or suggested replacement query accepted.
    payload = {"execution_error": {"status": status, "path": path, "diagnostic": diagnostic},
               "completed_attempt": completed_attempt, "remaining_attempts": 3 - completed_attempt}
    return {"role": "user", "content": _json(payload) +
            "\nRepair only the reported execution problem while preserving the original situation and hypothesis. "
            "Do not invent facts or weaken the hypothesis. Return one request or the explicit stop object."}


def final_message(*, status: str, label: str | None, checks: dict[str, str],
                  hypothesis: dict | None, trace_id: str) -> dict:
    valid = {"Entailment", "Contradiction", "NotMentioned"}
    allowed_failures = REPAIR_STATUSES | {"inconsistent", "unsupported", "infrastructure_error", "stopped"}
    if status not in valid | allowed_failures or (status in valid and label != status):
        raise ValueError("inconsistent tool status/label")
    if status not in valid and label is not None:
        raise ValueError("failed tool execution must not carry an E/C/N label")
    if set(checks) - {"consistency", "entailment", "contradiction"}:
        raise ValueError("unexpected solver check name")
    if any(value not in {"sat", "unsat", "unknown"} for value in checks.values()):
        raise ValueError("unexpected solver check result")
    payload = {"tool_result": {"status": status, "label": label, "checks": checks,
                               "hypothesis": hypothesis, "trace_id": trace_id}}
    return {"role": "user", "content": _json(payload) +
            "\nTool use is finished. Answer the original natural-language question. "
            "If execution failed, you may answer from the supplied legal text or abstain; "
            "do not claim a failed tool verified your answer. " + ANSWER_FORMAT}


def parse_final_answer(content: str, passage_ids: set[str]) -> dict:
    """Strict output validation, never infer a label from explanation text."""
    value = json.loads(content)
    if not isinstance(value, dict) or set(value) != {"label", "justification", "cited_sections"}:
        raise ValueError("invalid final-answer fields")
    if not isinstance(value["label"], str) or value["label"] not in LABELS:
        raise ValueError("invalid final label")
    if not isinstance(value["justification"], str) or not value["justification"].strip():
        raise ValueError("missing justification")
    refs = value["cited_sections"]
    if not isinstance(refs, list) or any(not isinstance(x, str) or x not in passage_ids for x in refs):
        raise ValueError("unknown cited passage")
    if len(refs) != len(set(refs)):
        raise ValueError("duplicate citation")
    return value

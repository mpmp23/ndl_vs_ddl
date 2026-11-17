"""Checker tests use hand-written Boolean premises, not benchmark gold labels."""
import json
from dataclasses import FrozenInstanceError

import pytest
from z3 import Bool, Context, Implies, Int, Not, Solver, sat, unsat, unknown

import symbolic_tools.checker as checker
from symbolic_tools.checker import FixedProgramChecker


@pytest.mark.parametrize("facts,expected", [("positive", "Entailment"),
                                            ("negative", "Contradiction"),
                                            ("missing", "NotMentioned")])
def test_three_logical_labels(facts, expected):
    h = Bool("hypothesis")
    scenario = {"positive": [h], "negative": [Not(h)], "missing": []}[facts]
    result = FixedProgramChecker((), 1000, include_models=True).check(scenario, h)
    assert result.status == result.label == expected
    assert list(result.checks) == ["consistency", "entailment", "contradiction"]
    assert set(result.models) == {name for name, value in result.checks.items() if value == "sat"}
    assert all(value >= 0 for value in result.check_seconds.values())
    assert result.total_seconds >= sum(result.check_seconds.values())
    assert json.loads(json.dumps(result.to_dict()))["label"] == expected


def test_frozen_rules_activate_only_with_facts_and_queries_are_isolated():
    trigger, duty = Bool("trigger"), Bool("duty")
    mutable_rules = [Implies(trigger, duty)]
    tool = FixedProgramChecker(mutable_rules, 1000)
    mutable_rules.append(duty)
    assert len(tool.rules) == 1
    assert tool.check([trigger], duty).label == "Entailment"
    assert tool.check([], duty).label == "NotMentioned"
    assert tool.check([Not(duty)], duty).label == "Contradiction"
    assert tool.check([], duty).label == "NotMentioned"
    with pytest.raises(FrozenInstanceError):
        tool.rules = (duty,)
    with pytest.raises(TypeError):
        tool.check([], duty, rules=[duty])


def test_inconsistency_short_circuits_before_hypothesis_checks():
    h = Bool("H")
    result = FixedProgramChecker((h,), 1000).check([Not(h)], h)
    assert result.status == "inconsistent"
    assert result.label is None
    assert result.checks == {"consistency": "unsat"}
    assert set(result.smt_inputs) == {"consistency"}


def test_saved_smt_replays_exact_checks():
    h = Bool("H")
    result = FixedProgramChecker((h,), 1000).check([], h)
    for name, smt in result.smt_inputs.items():
        replay = Solver()
        replay.from_string(smt)
        assert str(replay.check()) == result.checks[name]


def test_satisfying_model_is_not_entailed_answer_and_models_are_optional():
    h = Bool("H")
    result = FixedProgramChecker((), 1000).check([], h)
    assert result.checks == {"consistency": "sat", "entailment": "sat", "contradiction": "sat"}
    assert result.status == "NotMentioned"
    assert result.models == {}


def mock_solver(monkeypatch, outcomes, reason="timeout"):
    results = iter(outcomes)
    instances = []
    class FakeSolver:
        def __init__(self, *, ctx):
            self.settings = {}
            self.assertions = []
            instances.append(self)
        def set(self, **kwargs):
            self.settings.update(kwargs)
        def add(self, *args):
            self.assertions.extend(args)
        def to_smt2(self):
            return "mock SMT input"
        def check(self):
            return next(results)
        def reason_unknown(self):
            return reason
        def model(self):
            return "mock witness"
    monkeypatch.setattr(checker, "Solver", FakeSolver)
    return instances


@pytest.mark.parametrize("stage,prefix", [("consistency", []), ("entailment", [sat]),
                                         ("contradiction", [sat, unsat])])
@pytest.mark.parametrize("reason,status", [("timeout", "solver_timeout"),
                                          ("incomplete quantifiers", "solver_unknown"),
                                          ("canceled", "solver_unknown")])
def test_unknown_and_timeout_are_separate_at_every_check(monkeypatch, stage, prefix, reason, status):
    instances = mock_solver(monkeypatch, prefix + [unknown], reason)
    result = FixedProgramChecker((), 17).check([], Bool("H"))
    assert result.status == status
    assert result.label is None
    assert result.reason_unknown == {stage: reason}
    assert result.checks[stage] == "unknown"
    assert len(instances) == len(prefix) + 1
    assert all(instance.settings == {"timeout": 17} for instance in instances)


def test_each_check_has_fresh_solver_and_impossible_state_raises(monkeypatch):
    instances = mock_solver(monkeypatch, [sat, unsat, unsat])
    with pytest.raises(RuntimeError, match="Both hypothesis checks UNSAT"):
        FixedProgramChecker((), 100).check([], Bool("H"))
    assert len(instances) == 3
    assert len(instances[0].assertions) == 0
    assert len(instances[1].assertions) == len(instances[2].assertions) == 1


def test_programming_exception_is_not_returned_as_model_failure(monkeypatch):
    def broken_solver(**kwargs):
        raise RuntimeError("programming defect")
    monkeypatch.setattr(checker, "Solver", broken_solver)
    with pytest.raises(RuntimeError, match="programming defect"):
        FixedProgramChecker((), 100).check([], Bool("H"))


@pytest.mark.parametrize("timeout", [None, 0, -1, True, 1.5, "100"])
def test_timeout_must_be_positive_integer(timeout):
    with pytest.raises(ValueError, match="positive integer"):
        FixedProgramChecker((), timeout)


@pytest.mark.parametrize("bad", ["H", True, Int("number"), None])
def test_non_boolean_rules_facts_and_hypotheses_rejected(bad):
    with pytest.raises(TypeError):
        FixedProgramChecker((bad,), 100)
    with pytest.raises(TypeError):
        FixedProgramChecker((), 100).check([bad], Bool("H"))
    with pytest.raises(TypeError):
        FixedProgramChecker((), 100).check([], bad)


def test_explicit_context_supported_and_mixed_contexts_rejected():
    ctx = Context()
    h = Bool("H", ctx=ctx)
    assert FixedProgramChecker((h,), 1000).check([], h).label == "Entailment"
    with pytest.raises(ValueError, match="different Z3 context"):
        FixedProgramChecker((h,), 1000).check([], Bool("other"))
    with pytest.raises(ValueError, match="different Z3 context"):
        FixedProgramChecker((h, Bool("other")), 1000)
    with pytest.raises(ValueError, match="different Z3 context"):
        FixedProgramChecker((), 1000).check([Bool("other")], h)


def test_negating_hypothesis_exchanges_e_and_c_preserves_n():
    h = Bool("H")
    for premises, pair in [([h], ("Entailment", "Contradiction")),
                           ([Not(h)], ("Contradiction", "Entailment")),
                           ([], ("NotMentioned", "NotMentioned"))]:
        tool = FixedProgramChecker(tuple(premises), 1000)
        assert (tool.check([], h).label, tool.check([], Not(h)).label) == pair

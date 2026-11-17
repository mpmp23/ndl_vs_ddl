"""Trusted Z3 hypothesis checker, independent of the historical pipeline.

No natural-language translation, request parsing, deontic axioms, or law repair
happens here. The tool adapter must validate facts and hypotheses before calling
this module. Only trusted setup supplies the fixed legal rules.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Iterable

from z3 import BoolRef, Not, Solver, sat, unsat, unknown


@dataclass(frozen=True)
class CheckResult:
    """JSON-serializable audit record; models are witnesses, not legal proofs."""
    status: str
    label: str | None
    checks: dict[str, str]
    smt_inputs: dict[str, str]
    models: dict[str, str]
    reason_unknown: dict[str, str]
    check_seconds: dict[str, float]
    total_seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_formula(formula: BoolRef, *, name: str, context=None):
    if not isinstance(formula, BoolRef):
        raise TypeError(f"{name} must be a Z3 Boolean expression")
    if context is not None and formula.ctx != context:
        raise ValueError(f"{name} uses a different Z3 context")


@dataclass(frozen=True)
class FixedProgramChecker:
    """Bind trusted law once; per-query calls cannot replace the legal rules.

    A separate Z3 context per concurrent worker is required. Fresh solvers prevent
    assertion leakage, but do not make shared Z3 contexts thread-safe.
    """
    rules: tuple[BoolRef, ...]
    timeout_ms: int
    include_models: bool = False

    def __post_init__(self):
        if type(self.timeout_ms) is not int or self.timeout_ms <= 0:
            raise ValueError("timeout_ms must be a positive integer per check")
        if type(self.include_models) is not bool:
            raise ValueError("include_models must be Boolean")
        rules = tuple(self.rules)
        for index, rule in enumerate(rules):
            _validate_formula(rule, name=f"rule {index}",
                              context=rules[0].ctx if index else None)
        object.__setattr__(self, "rules", rules)

    def check(self, facts: Iterable[BoolRef], hypothesis: BoolRef) -> CheckResult:
        """Check consistency, K∧¬H, then K∧H with independent fresh solvers.

        UNKNOWN ends this query immediately and is returned as solver_unknown or
        solver_timeout. Invalid arguments and unexpected internal states raise;
        they are not silently reclassified as model errors. Timeout is per check,
        so a complete request can consume up to three such timeouts plus overhead.
        """
        started = time.perf_counter()
        _validate_formula(hypothesis, name="hypothesis")
        context = hypothesis.ctx
        facts = tuple(facts)
        for index, rule in enumerate(self.rules):
            _validate_formula(rule, name=f"rule {index}", context=context)
        for index, fact in enumerate(facts):
            _validate_formula(fact, name=f"fact {index}", context=context)

        checks: dict[str, str] = {}
        smt_inputs: dict[str, str] = {}
        models: dict[str, str] = {}
        reasons: dict[str, str] = {}
        times: dict[str, float] = {}

        def result(status: str) -> CheckResult:
            label = status if status in {"Entailment", "Contradiction", "NotMentioned"} else None
            return CheckResult(status, label, checks, smt_inputs, models, reasons,
                               times, time.perf_counter() - started)

        def run(name: str, extra=None):
            solver = Solver(ctx=context)
            solver.set(timeout=self.timeout_ms)
            solver.add(*self.rules, *facts)
            if extra is not None:
                solver.add(extra)
            smt_inputs[name] = solver.to_smt2()
            before = time.perf_counter()
            outcome = solver.check()
            times[name] = time.perf_counter() - before
            checks[name] = str(outcome)
            if outcome == sat:
                if self.include_models:
                    models[name] = str(solver.model())
            elif outcome == unknown:
                reasons[name] = solver.reason_unknown()
            elif outcome != unsat:
                raise RuntimeError(f"Unexpected Z3 check result: {outcome}")
            return outcome

        def unknown_result(name: str) -> CheckResult:
            # 'canceled' may reflect interruption rather than the configured timer.
            # Do not infer timeout merely from elapsed wall-clock duration.
            status = "solver_timeout" if "timeout" in reasons[name].lower() else "solver_unknown"
            return result(status)

        consistency = run("consistency")
        if consistency == unknown:
            return unknown_result("consistency")
        if consistency == unsat:
            return result("inconsistent")

        entailment = run("entailment", Not(hypothesis))
        if entailment == unknown:
            return unknown_result("entailment")
        contradiction = run("contradiction", hypothesis)
        if contradiction == unknown:
            return unknown_result("contradiction")

        if entailment == unsat and contradiction == sat:
            return result("Entailment")
        if entailment == sat and contradiction == unsat:
            return result("Contradiction")
        if entailment == sat and contradiction == sat:
            return result("NotMentioned")
        raise RuntimeError("Both hypothesis checks UNSAT after consistent premises")

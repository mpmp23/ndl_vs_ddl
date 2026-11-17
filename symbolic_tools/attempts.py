"""Offline error-driven tool policy and prefix metrics; no model/API dependency.

Gold labels enter only ``summarize``. Callbacks must return sanitized diagnostics;
this module cannot determine whether a repair preserves natural-language meaning.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
from typing import Any, Callable


class Status(str, Enum):
    ENTAILMENT = "Entailment"
    CONTRADICTION = "Contradiction"
    NOT_MENTIONED = "NotMentioned"
    INVALID_REQUEST = "invalid_request"
    TYPE_ERROR = "type_error"
    ARITY_ERROR = "arity_error"
    UNBOUND_VARIABLE = "unbound_variable"
    UNKNOWN_SYMBOL = "unknown_symbol"
    QUERY_CONSTRUCTION_ERROR = "query_construction_error"
    SOLVER_TIMEOUT = "solver_timeout"
    SOLVER_UNKNOWN = "solver_unknown"
    INCONSISTENT = "inconsistent"
    UNSUPPORTED = "unsupported"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    STOPPED = "stopped"


VALID = frozenset({Status.ENTAILMENT, Status.CONTRADICTION, Status.NOT_MENTIONED})
RETRYABLE = frozenset({Status.INVALID_REQUEST, Status.TYPE_ERROR, Status.ARITY_ERROR,
                      Status.UNBOUND_VARIABLE, Status.UNKNOWN_SYMBOL,
                      Status.QUERY_CONSTRUCTION_ERROR, Status.SOLVER_TIMEOUT,
                      Status.SOLVER_UNKNOWN})


@dataclass(frozen=True)
class Resources:
    """Measured resources; missing dollars are unknown, never silently zero."""
    dollars: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def __post_init__(self):
        for name in ("dollars", "seconds"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or
                                      not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class Outcome:
    status: Status
    diagnostic: str = ""
    resources: Resources = field(default_factory=Resources)

    def __post_init__(self):
        object.__setattr__(self, "status", Status(self.status))
        if self.status == Status.STOPPED:
            raise ValueError("Use Stop for a model decision, not a tool outcome")
        if not isinstance(self.diagnostic, str):
            raise ValueError("diagnostic must be text")


@dataclass(frozen=True)
class Submission:
    request: Any
    resources: Resources = field(default_factory=Resources)


@dataclass(frozen=True)
class Stop:
    reason: str = "model stopped"
    resources: Resources = field(default_factory=Resources)


@dataclass(frozen=True)
class Attempt:
    index: int
    request_json: str
    request_hash: str
    outcome: Outcome
    generation_resources: Resources


@dataclass(frozen=True)
class Trace:
    attempts: tuple[Attempt, ...]
    termination: str
    entered_attempts: int
    terminal_generation_resources: Resources | None = None

    def __post_init__(self):
        if not 1 <= self.entered_attempts <= 3:
            raise ValueError("entered_attempts must be between 1 and 3")
        if [a.index for a in self.attempts] != list(range(1, len(self.attempts) + 1)):
            raise ValueError("attempt indices must be consecutive")
        if any(a.outcome.status not in RETRYABLE for a in self.attempts[:-1]):
            raise ValueError("a terminal outcome must stop the trace")
        if self.termination == "stopped":
            if self.entered_attempts != len(self.attempts) + 1:
                raise ValueError("stop enters a stage without submitting a request")
        elif self.termination in {"success", "terminal_error", "budget_exhausted"}:
            if not self.attempts or self.entered_attempts != len(self.attempts):
                raise ValueError("submitted termination requires a final attempt")
            status = self.attempts[-1].outcome.status
            if self.termination == "success" and status not in VALID:
                raise ValueError("success requires E/C/N")
            if self.termination == "terminal_error" and status in VALID | RETRYABLE:
                raise ValueError("terminal_error requires a nonretryable failure")
            if self.termination == "budget_exhausted" and status not in RETRYABLE:
                raise ValueError("budget exhaustion requires a retryable failure")
        else:
            raise ValueError("unknown termination")

    @property
    def first_success(self) -> int | None:
        return next((a.index for a in self.attempts if a.outcome.status in VALID), None)

    def status_at(self, budget: int) -> Status:
        _budget(budget)
        if self.termination == "stopped" and budget >= self.entered_attempts:
            return Status.STOPPED
        available = self.attempts[:budget]
        return available[-1].outcome.status if available else Status.STOPPED


def _budget(value: int) -> None:
    if type(value) is not int or not 1 <= value <= 3:
        raise ValueError("attempt budget must be 1, 2, or 3")


def run_attempts(
    propose: Callable[[int, tuple[Attempt, ...]], Submission | Stop],
    execute: Callable[[Any], Outcome],
    *, max_attempts: int = 3,
) -> Trace:
    """Run to first valid/terminal result or cap. Never receives a gold label.

    Transport retries are the caller's responsibility. Callback exceptions propagate
    as infrastructure faults, rather than being misclassified as model errors.
    Malformed text should be returned as Submission(text), and the validator should
    return INVALID_REQUEST. Request objects must be JSON serializable.
    """
    _budget(max_attempts)
    attempts: list[Attempt] = []
    for index in range(1, max_attempts + 1):
        proposal = propose(index, tuple(attempts))
        if isinstance(proposal, Stop):
            return Trace(tuple(attempts), "stopped", index, proposal.resources)
        if not isinstance(proposal, Submission):
            raise TypeError("propose must return Submission or Stop")
        raw = json.dumps(proposal.request, sort_keys=True, ensure_ascii=False, allow_nan=False)
        # Execute a fresh copy: callback mutations cannot rewrite the saved request.
        outcome = execute(json.loads(raw))
        if not isinstance(outcome, Outcome):
            raise TypeError("execute must return Outcome")
        attempts.append(Attempt(index, raw, hashlib.sha256(raw.encode()).hexdigest(),
                                outcome, proposal.resources))
        if outcome.status in VALID:
            return Trace(tuple(attempts), "success", index)
        if outcome.status not in RETRYABLE:
            return Trace(tuple(attempts), "terminal_error", index)
    return Trace(tuple(attempts), "budget_exhausted", max_attempts)


def summarize(traces: list[Trace], gold_labels: list[Status | str]) -> dict:
    """Offline paired evaluation. Include every assigned trace, including failures.

    Cost includes generation and execution through each prefix, plus a stop-generation
    turn when that stage is within budget. Final-answer turns are outside these metrics.
    Zero denominators return None, never a fabricated zero accuracy.
    """
    if len(traces) != len(gold_labels):
        raise ValueError("one gold label is required per trace")
    gold = [Status(value) for value in gold_labels]
    if any(value not in VALID for value in gold):
        raise ValueError("gold labels must be E/C/N")
    ratio = lambda a, b: a / b if b else None
    buckets = {}
    for budget in (1, 2, 3):
        covered = correct = entered = submitted = recovered = errors = 0
        costs: list[Resources] = []
        statuses: dict[str, int] = {}
        for trace, expected in zip(traces, gold):
            status = trace.status_at(budget)
            statuses[status.value] = statuses.get(status.value, 0) + 1
            covered += status in VALID
            correct += status in VALID and status == expected
            entered += trace.entered_attempts >= budget
            recovered += trace.first_success == budget
            if len(trace.attempts) >= budget:
                submitted += 1
                errors += trace.attempts[budget - 1].outcome.status in RETRYABLE
            for attempt in trace.attempts[:budget]:
                costs.extend([attempt.generation_resources, attempt.outcome.resources])
            if trace.terminal_generation_resources is not None and trace.entered_attempts <= budget:
                costs.append(trace.terminal_generation_resources)
        buckets[budget] = {
            "total": len(traces), "covered": covered, "correct": correct,
            "coverage": ratio(covered, len(traces)),
            "tool_accuracy": ratio(correct, len(traces)),
            "selective_accuracy": ratio(correct, covered),
            "entered": entered, "submitted": submitted, "first_successes": recovered,
            "incremental_recovery": ratio(recovered, entered),
            "execution_errors": errors, "execution_error_rate": ratio(errors, submitted),
            "statuses": statuses,
            "known_dollars": sum(c.dollars for c in costs if c.dollars is not None),
            "unpriced_resource_records": sum(c.dollars is None for c in costs),
            "input_tokens": sum(c.input_tokens for c in costs),
            "output_tokens": sum(c.output_tokens for c in costs),
            "seconds": sum(c.seconds for c in costs),
        }
    transitions: dict[str, int] = {}
    for trace in traces:
        for previous, current in zip(trace.attempts, trace.attempts[1:]):
            key = f"{previous.outcome.status.value}->{current.outcome.status.value}"
            transitions[key] = transitions.get(key, 0) + 1
        if trace.termination == "stopped" and trace.attempts:
            key = f"{trace.attempts[-1].outcome.status.value}->stopped"
            transitions[key] = transitions.get(key, 0) + 1
    return {"buckets": buckets, "transitions": transitions}

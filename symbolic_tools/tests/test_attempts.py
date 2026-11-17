"""Independent synthetic traces for the adaptive policy, no legal gold fixtures."""
import json

import pytest

from symbolic_tools.attempts import (
    Attempt, Outcome, Resources, RETRYABLE, Status, Stop, Submission, Trace,
    VALID, run_attempts, summarize,
)


def trace_for(statuses, *, budget=3):
    values = iter(statuses)
    return run_attempts(
        lambda index, history: Submission({"attempt": index}, Resources(0.2, 10, 2, 1)),
        lambda request: Outcome(next(values), resources=Resources(0.1, 0, 0, 0.5)),
        max_attempts=budget,
    )


@pytest.mark.parametrize("status", list(VALID))
def test_valid_result_stops_even_if_wrong_against_gold(status):
    trace = trace_for([status])
    assert len(trace.attempts) == trace.first_success == 1
    expected = Status.CONTRADICTION if status == Status.ENTAILMENT else Status.ENTAILMENT
    metrics = summarize([trace], [expected])
    for bucket in metrics["buckets"].values():
        assert bucket["covered"] == 1
        assert bucket["correct"] == 0
        assert bucket["known_dollars"] == pytest.approx(0.3)


@pytest.mark.parametrize("error", list(RETRYABLE))
def test_each_eligible_error_allows_repair(error):
    trace = trace_for([error, Status.NOT_MENTIONED])
    assert trace.first_success == 2
    assert trace.status_at(1) == error
    assert trace.status_at(2) == trace.status_at(3) == Status.NOT_MENTIONED


@pytest.mark.parametrize("error", [Status.INCONSISTENT, Status.UNSUPPORTED,
                                   Status.INFRASTRUCTURE_ERROR])
def test_terminal_failures_do_not_allow_model_repair(error):
    trace = trace_for([error])
    assert trace.termination == "terminal_error"
    assert trace.first_success is None
    assert all(trace.status_at(k) == error for k in (1, 2, 3))


def test_three_errors_exhaust_cap():
    trace = trace_for([Status.TYPE_ERROR] * 3)
    assert len(trace.attempts) == 3
    assert trace.termination == "budget_exhausted"


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_configured_budget_is_enforced(budget):
    trace = trace_for([Status.TYPE_ERROR] * budget, budget=budget)
    assert len(trace.attempts) == budget


@pytest.mark.parametrize("budget", [0, 4, -1, True, 1.0, "2"])
def test_invalid_budgets_rejected(budget):
    with pytest.raises(ValueError):
        run_attempts(lambda *_: Stop(), lambda _: None, max_attempts=budget)


def test_denominators_carry_forward_and_conditional_recovery():
    traces = [
        trace_for([Status.ENTAILMENT]),
        trace_for([Status.TYPE_ERROR, Status.CONTRADICTION]),
        trace_for([Status.TYPE_ERROR, Status.SOLVER_UNKNOWN, Status.NOT_MENTIONED]),
        trace_for([Status.UNSUPPORTED]),
        trace_for([Status.TYPE_ERROR] * 3),
    ]
    metrics = summarize(traces, [Status.ENTAILMENT, Status.CONTRADICTION,
                                 Status.ENTAILMENT, Status.NOT_MENTIONED,
                                 Status.ENTAILMENT])
    a, b, c = (metrics["buckets"][k] for k in (1, 2, 3))
    assert [x["covered"] for x in (a, b, c)] == [1, 2, 3]
    assert [x["correct"] for x in (a, b, c)] == [1, 2, 2]
    assert [x["submitted"] for x in (a, b, c)] == [5, 3, 2]
    assert [x["execution_errors"] for x in (a, b, c)] == [3, 2, 1]
    assert b["incremental_recovery"] == pytest.approx(1 / 3)
    assert c["selective_accuracy"] == pytest.approx(2 / 3)
    assert c["tool_accuracy"] == 0.4
    assert [x["known_dollars"] for x in (a, b, c)] == pytest.approx([1.5, 2.4, 3.0])
    assert metrics["transitions"]["type_error->type_error"] == 2


def test_explicit_stop_is_not_a_submitted_request():
    trace = run_attempts(
        lambda index, history: Submission("bad", Resources(0.2)) if index == 1
        else Stop("cannot repair", Resources(0.4)),
        lambda _: Outcome(Status.INVALID_REQUEST, resources=Resources(0.1)),
    )
    assert trace.entered_attempts == 2
    assert len(trace.attempts) == 1
    assert trace.status_at(1) == Status.INVALID_REQUEST
    assert trace.status_at(2) == Status.STOPPED
    metrics = summarize([trace], [Status.ENTAILMENT])
    assert metrics["buckets"][2]["entered"] == 1
    assert metrics["buckets"][2]["submitted"] == 0
    assert metrics["buckets"][2]["incremental_recovery"] == 0
    assert metrics["buckets"][2]["execution_error_rate"] is None
    assert metrics["buckets"][1]["known_dollars"] == pytest.approx(0.3)
    assert metrics["buckets"][2]["known_dollars"] == pytest.approx(0.7)
    assert metrics["transitions"] == {"invalid_request->stopped": 1}


def test_stop_before_first_request_and_unknown_cost():
    trace = run_attempts(lambda *_: Stop(), lambda _: pytest.fail("must not execute"))
    result = summarize([trace], [Status.ENTAILMENT])["buckets"][1]
    assert result["total"] == result["entered"] == 1
    assert result["submitted"] == result["covered"] == 0
    assert result["selective_accuracy"] is None
    assert result["unpriced_resource_records"] == 1


def test_malformed_prose_preserved_and_tool_cannot_mutate_history():
    original = {"facts": ["a"]}
    def execute(request):
        request["facts"].append("invented")
        return Outcome(Status.ENTAILMENT)
    trace = run_attempts(lambda *_: Submission(original), execute)
    assert original == {"facts": ["a"]}
    assert json.loads(trace.attempts[0].request_json) == original
    prose = run_attempts(lambda *_: Submission("I cannot format this"),
                         lambda _: Outcome(Status.INVALID_REQUEST), max_attempts=1)
    assert json.loads(prose.attempts[0].request_json) == "I cannot format this"


def test_identical_requests_are_identifiable_and_exception_is_not_model_error():
    statuses = iter([Status.SOLVER_TIMEOUT, Status.ENTAILMENT])
    trace = run_attempts(lambda *_: Submission({"a": 1}), lambda _: Outcome(next(statuses)))
    assert trace.attempts[0].request_hash == trace.attempts[1].request_hash
    def broken(_):
        raise ConnectionError("service failed")
    with pytest.raises(ConnectionError):
        run_attempts(lambda *_: Submission({}), broken)


def test_no_gold_in_generation_history():
    history_seen = []
    outcomes = iter([Status.ARITY_ERROR, Status.ENTAILMENT])
    def propose(index, history):
        history_seen.append(history)
        return Submission({"index": index})
    run_attempts(propose, lambda _: Outcome(next(outcomes)))
    assert history_seen[0] == ()
    assert history_seen[1][0].outcome.status == Status.ARITY_ERROR
    assert not hasattr(history_seen[1][0], "gold")


def test_metrics_reject_misalignment_and_invalid_gold():
    trace = trace_for([Status.ENTAILMENT])
    with pytest.raises(ValueError):
        summarize([trace], [])
    with pytest.raises(ValueError):
        summarize([trace], [Status.UNSUPPORTED])
    assert summarize([], [])["buckets"][1]["coverage"] is None


@pytest.mark.parametrize("kwargs", [{"dollars": -1}, {"seconds": float("nan")},
                                   {"input_tokens": True}, {"output_tokens": 1.2}])
def test_invalid_resource_measurements_rejected(kwargs):
    with pytest.raises(ValueError):
        Resources(**kwargs)


def test_invalid_status_and_trace_are_rejected():
    with pytest.raises(ValueError):
        Outcome("guess")
    with pytest.raises(ValueError):
        Outcome(Status.STOPPED)
    success = trace_for([Status.ENTAILMENT]).attempts[0]
    second = Attempt(2, "{}", "unused", Outcome(Status.TYPE_ERROR), Resources())
    with pytest.raises(ValueError, match="terminal outcome"):
        Trace((success, second), "budget_exhausted", 2)

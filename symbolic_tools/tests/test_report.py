from dataclasses import asdict
import json

import pytest

from symbolic_tools.attempts import Outcome, Resources, Submission, run_attempts
from symbolic_tools.analysis.report import build_report, load_records, paired_scenario_bootstrap, reconstruct_trace


def job(index, condition="DDL", scenario=None, repetition=1):
    return {"run_id": f"m-{condition}-{index}-{repetition}", "model_key": "m", "model_id": "v/m",
            "query_id": str(index), "scenario_id": scenario or f"s{index}",
            "condition": condition, "repetition": repetition}


def record(j, statuses, final="Entailment"):
    values = iter(statuses)
    trace = run_attempts(lambda index, _: Submission({"index": index}, Resources(0.1, 5, 2, 0.2)),
                         lambda _: Outcome(next(values), resources=Resources(seconds=0.01)))
    turns = [{"stage": f"query_{a.index}", "assistant_message": {"content": a.request_json},
              "metadata": {"usage": {"cost": 0.1, "prompt_tokens": 5, "completion_tokens": 2},
                           "elapsed_seconds": 0.2}} for a in trace.attempts]
    turns.append({"stage": "final", "metadata": {"usage": {"prompt_tokens": 9, "completion_tokens": 3},
                                                    "elapsed_seconds": 0.3}})
    return {"job": j, "trace": asdict(trace), "turns": turns, "finished": True,
            "fallback": trace.first_success is None, "final_answer": {"label": final},
            "tool_results": [{"status": a.outcome.status.value,
                              "label": a.outcome.status.value if a.outcome.status.value in
                              {"Entailment", "Contradiction", "NotMentioned"} else None,
                              "seconds": 0.01} for a in trace.attempts]}


def test_all_missing_tasks_fail_without_invented_submissions():
    jobs = [job(1), job(2)]
    report = build_report({"jobs": jobs}, {}, {"1": "Entailment", "2": "Contradiction"}, bootstrap_samples=0)
    assert report["final_scores"][0]["final_accuracy"] == 0
    group = report["groups"][0]
    assert group["missing_records"] == 2
    for bucket in group["tool_prefixes"]["buckets"].values():
        assert bucket["total"] == 2
        assert bucket["coverage"] == bucket["tool_accuracy"] == 0
        assert bucket["entered"] == bucket["submitted"] == 0
        assert bucket["statuses"] == {"missing_record": 2}


def test_prefix_denominators_and_actual_final_resources():
    jobs = [job(1), job(2), job(3)]
    records = {jobs[0]["run_id"]: record(jobs[0], ["Entailment"]),
               jobs[1]["run_id"]: record(jobs[1], ["invalid_request", "Contradiction"], "Contradiction")}
    report = build_report({"jobs": jobs}, records, {"1": "Entailment", "2": "Contradiction", "3": "NotMentioned"}, bootstrap_samples=0)
    group = report["groups"][0]
    one, two, three = [group["tool_prefixes"]["buckets"][k] for k in (1, 2, 3)]
    assert [b["coverage"] for b in (one, two, three)] == [1/3, 2/3, 2/3]
    assert [b["submitted"] for b in (one, two, three)] == [2, 1, 0]
    assert group["resources"]["all"]["calls"] == 5
    assert group["resources"]["query"]["total_dollars"] == pytest.approx(0.3)
    assert group["resources"]["final"]["total_dollars"] is None
    assert group["resources"]["all"]["missing_dollars_calls"] == 2


def test_interrupted_trace_reconstructs_observed_executions():
    j = job(1)
    r = record(j, ["invalid_request", "Entailment"])
    r["trace"] = None
    r["finished"] = False
    r["final_answer"] = None
    r["turns"] = r["turns"][:2]
    trace, quality = reconstruct_trace(r)
    assert quality == "reconstructed_prefix"
    assert trace.first_success == 2
    report = build_report({"jobs": [j]}, {j["run_id"]: r}, {"1": "Entailment"}, bootstrap_samples=0)
    assert report["final_scores"][0]["final_accuracy"] == 0
    assert report["groups"][0]["tool_prefixes"]["buckets"][2]["tool_accuracy"] == 1


def test_generation_without_execution_does_not_invent_tool_attempt():
    j = job(1)
    r = {"job": j, "trace": None, "tool_results": [], "turns": [
        {"stage": "query_1", "assistant_message": {"content": "{}"}, "metadata": {"usage": {"cost": 0.4}}}],
         "final_answer": None, "finished": False}
    report = build_report({"jobs": [j]}, {j["run_id"]: r}, {"1": "Entailment"}, bootstrap_samples=0)
    group = report["groups"][0]
    assert group["tool_prefixes"]["buckets"][1]["submitted"] == 0
    assert group["resources"]["all"]["total_dollars"] == 0.4


def test_foreign_mismatched_and_corrupt_trace_records_rejected():
    j = job(1)
    r = record(j, ["Entailment"])
    with pytest.raises(ValueError):
        build_report({"jobs": [j]}, {"foreign": r}, {"1": "Entailment"})
    bad = dict(r, job={})
    with pytest.raises(ValueError):
        build_report({"jobs": [j]}, {j["run_id"]: bad}, {"1": "Entailment"})
    r["trace"]["attempts"][0]["request_hash"] = "wrong"
    with pytest.raises(ValueError, match="hash"):
        reconstruct_trace(r)


def test_scenario_bootstrap_keeps_pairs_and_repetitions_together():
    jobs = [job(i, c, scenario="shared" if i in (1, 2) else "other", repetition=r)
            for i in (1, 2, 3) for c in ("TEXT", "DDL") for r in (1, 2)]
    gold = {str(i): "Entailment" for i in (1, 2, 3)}
    # One cluster favors DDL; the other favors TEXT. Repetitions are retained.
    records = {j["run_id"]: {"final_answer": {"label": "Entailment" if
               (j["condition"] == "DDL") == (j["scenario_id"] == "shared") else "Contradiction"}} for j in jobs}
    a = paired_scenario_bootstrap(jobs, records, gold, samples=100, seed=7)
    assert a == paired_scenario_bootstrap(jobs, records, gold, samples=100, seed=7)
    assert a[0]["scenario_clusters"] == 2
    assert a[0]["paired_tasks"] == 6
    assert a[0]["accuracy_difference"] == pytest.approx(1/3)
    assert a[0]["percentile_95_interval"] == [-1, 1]
    with pytest.raises(ValueError, match="unpaired"):
        paired_scenario_bootstrap(jobs[:-1], records, gold)


def test_record_directory_rejects_duplicates_and_nonrecords(tmp_path):
    j = job(1)
    r = record(j, ["Entailment"])
    (tmp_path / "one.json").write_text(json.dumps(r))
    assert set(load_records(tmp_path)) == {j["run_id"]}
    (tmp_path / "two.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="duplicate"):
        load_records(tmp_path)

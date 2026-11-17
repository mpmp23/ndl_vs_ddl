"""Offline reporting of an expected inventory and durable task records.

Missing tasks remain failures. Missing tasks never become fictional tool requests.
Prefix buckets describe one adaptive policy, not separately randomized budgets.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random

from ..attempts import Attempt, Outcome, Resources, Status, Trace, VALID, RETRYABLE, summarize
from ..benchmark_io import ROOT
from .score import LABELS, score_records


def load_records(directory: Path) -> dict:
    if not Path(directory).is_dir():
        raise ValueError("task record directory does not exist")
    records = {}
    for path in sorted(Path(directory).glob("*.json")):
        record = json.loads(path.read_text())
        if not isinstance(record, dict) or not isinstance(record.get("job"), dict):
            raise ValueError(f"not a task record: {path.name}")
        run_id = record["job"].get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("missing run ID")
        if run_id in records:
            raise ValueError("duplicate task records")
        records[run_id] = record
    return records


def _resources(value):
    return Resources(**(value or {}))


def reconstruct_trace(record: dict) -> tuple[Trace | None, str]:
    """Return validated complete trace or observed prefix after interruption.

    A saved generation without a corresponding execution result is reported as
    unobserved execution, not assumed to have run or to have returned N.
    """
    saved = record.get("trace")
    results = record.get("tool_results", [])
    if saved is not None:
        attempts = []
        for item in saved["attempts"]:
            raw = item["request_json"]
            if hashlib.sha256(raw.encode()).hexdigest() != item["request_hash"]:
                raise ValueError("request hash mismatch")
            outcome = item["outcome"]
            attempts.append(Attempt(item["index"], raw, item["request_hash"],
                                    Outcome(outcome["status"], outcome.get("diagnostic", ""),
                                            _resources(outcome.get("resources"))),
                                    _resources(item.get("generation_resources"))))
        terminal = saved.get("terminal_generation_resources")
        trace = Trace(tuple(attempts), saved["termination"], saved["entered_attempts"],
                      _resources(terminal) if terminal is not None else None)
        if len(results) != len(attempts):
            raise ValueError("tool results/trace length mismatch")
        for result, attempt in zip(results, attempts):
            if result.get("status") != attempt.outcome.status.value:
                raise ValueError("tool results/trace status mismatch")
            label = result.get("label")
            expected = attempt.outcome.status.value if attempt.outcome.status in VALID else None
            if label != expected:
                raise ValueError("tool result label/status mismatch")
        return trace, "complete_trace"

    query_turns = [t for t in record.get("turns", []) if str(t.get("stage", "")).startswith("query_")]
    if len(results) > len(query_turns) or len(results) > 3:
        raise ValueError("orphaned or excessive execution results")
    if not results:
        return None, "unobserved_execution"
    attempts = []
    for index, (result, turn) in enumerate(zip(results, query_turns), 1):
        if turn.get("stage") != f"query_{index}":
            raise ValueError("nonconsecutive query turns")
        content = turn["assistant_message"]["content"]
        try:
            request = json.loads(content)
        except (ValueError, TypeError):
            request = content
        raw = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False)
        meta = turn.get("metadata") or {}
        usage = meta.get("usage") or {}
        outcome = Outcome(result["status"], resources=Resources(seconds=result.get("seconds", 0)))
        expected = outcome.status.value if outcome.status in VALID else None
        if result.get("label") != expected:
            raise ValueError("partial result label/status mismatch")
        attempts.append(Attempt(index, raw, hashlib.sha256(raw.encode()).hexdigest(), outcome,
                                Resources(usage.get("cost"), usage.get("prompt_tokens", 0),
                                          usage.get("completion_tokens", 0), meta.get("elapsed_seconds", 0))))
    status = attempts[-1].outcome.status
    termination = "success" if status in VALID else "budget_exhausted" if status in RETRYABLE else "terminal_error"
    # 'budget_exhausted' is only a structural prefix representation here, not a
    # claim that an interrupted run actually used its announced three submissions.
    trace = Trace(tuple(attempts), termination, len(attempts))
    return trace, "reconstructed_prefix"


def resource_summary(records: list[dict]) -> dict:
    """Sum actual saved calls once, including final answers and stop generations."""
    totals = {}
    for stage in ("all", "query", "final"):
        turns = [turn for r in records for turn in r.get("turns", [])
                 if stage == "all" or (stage == "final" and turn.get("stage") == "final")
                 or (stage == "query" and str(turn.get("stage", "")).startswith("query_"))]
        group = {"calls": len(turns)}
        for source, name in (("cost", "dollars"), ("prompt_tokens", "input_tokens"),
                             ("completion_tokens", "output_tokens")):
            values = [(turn.get("metadata", {}).get("usage") or {}).get(source) for turn in turns]
            known = [v for v in values if v is not None]
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in known):
                raise ValueError("invalid measured resource")
            group[f"known_{name}"] = sum(known)
            group[f"missing_{name}_calls"] = len(values) - len(known)
            group[f"total_{name}"] = sum(known) if len(known) == len(values) else None
        durations = [t.get("metadata", {}).get("elapsed_seconds") for t in turns]
        if any(v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or
                                  not math.isfinite(v) or v < 0) for v in durations):
            raise ValueError("invalid measured duration")
        group["known_call_seconds"] = sum(v for v in durations if v is not None)
        group["missing_duration_calls"] = sum(v is None for v in durations)
        totals[stage] = group
    return totals


def paired_scenario_bootstrap(jobs, records, gold, *, samples=2000, seed=20261116):
    """Paired scenario-cluster resampling, retaining repetitions within clusters."""
    if type(samples) is not int or samples < 0:
        raise ValueError("samples must be a nonnegative integer")
    by_model = defaultdict(lambda: defaultdict(dict))
    for job in jobs:
        key = (job["query_id"], job["repetition"])
        group = by_model[job["model_key"]][job["condition"]]
        if key in group:
            raise ValueError("duplicate paired task")
        label = ((records.get(job["run_id"]) or {}).get("final_answer") or {}).get("label")
        group[key] = (job["scenario_id"], int(label == gold[job["query_id"]]))
    comparisons = []
    for model, conditions in sorted(by_model.items()):
        for left, right in (("DDL", "TEXT"), ("NEOD", "TEXT"), ("NEOD", "DDL")):
            if left not in conditions or right not in conditions:
                continue
            a, b = conditions[left], conditions[right]
            if set(a) != set(b):
                raise ValueError("unpaired planned conditions")
            clusters = defaultdict(list)
            for key in sorted(a):
                if a[key][0] != b[key][0]:
                    raise ValueError("paired scenario mismatch")
                clusters[a[key][0]].append(a[key][1] - b[key][1])
            ids = sorted(clusters)
            values = [v for group in clusters.values() for v in group]
            point = sum(values) / len(values)
            rng = random.Random(seed)
            estimates = []
            for _ in range(samples):
                draw = [v for cluster in rng.choices(ids, k=len(ids)) for v in clusters[cluster]]
                estimates.append(sum(draw) / len(draw))
            estimates.sort()
            interval = None if not estimates else [estimates[int((len(estimates) - 1) * 0.025)],
                                                   estimates[int((len(estimates) - 1) * 0.975)]]
            comparisons.append({"model": model, "contrast": f"{left}-{right}",
                                "paired_tasks": len(values), "scenario_clusters": len(ids),
                                "accuracy_difference": point, "percentile_95_interval": interval,
                                "bootstrap_samples": samples, "seed": seed,
                                "interpretation": "exploratory; resampling scenarios, not independent repetitions"})
    return comparisons


def build_report(plan: dict, records: dict, gold: dict, *, bootstrap_samples=2000, seed=20261116) -> dict:
    jobs = plan["jobs"]
    final = score_records(jobs, records, gold)  # validates inventory and record identity
    grouped = defaultdict(list)
    for job in jobs:
        grouped[(job["model_key"], job["condition"])].append(job)
    groups = []
    for (model, condition), subset in sorted(grouped.items()):
        present = [records[j["run_id"]] for j in subset if j["run_id"] in records]
        group = {"model": model, "condition": condition, "planned": len(subset),
                 "missing_records": len(subset) - len(present),
                 "unfinished_records": sum(not r.get("finished", False) for r in present),
                 "resources": resource_summary(present)}
        if condition != "TEXT":
            traces, labels, absent = [], [], defaultdict(int)
            quality = defaultdict(int)
            for job in subset:
                record = records.get(job["run_id"])
                if record is None:
                    absent["missing_record"] += 1
                    continue
                trace, provenance = reconstruct_trace(record)
                quality[provenance] += 1
                if trace is None:
                    absent["unobserved_execution"] += 1
                    continue
                traces.append(trace)
                labels.append(gold[job["query_id"]])
            metrics = summarize(traces, labels)
            for bucket in metrics["buckets"].values():
                bucket["total"] = len(subset)
                bucket["coverage"] = bucket["covered"] / len(subset)
                bucket["tool_accuracy"] = bucket["correct"] / len(subset)
                for status, count in absent.items():
                    bucket["statuses"][status] = count
                bucket["unobserved_traces"] = sum(absent.values())
            group["tool_prefixes"] = metrics
            group["trace_provenance"] = dict(quality)
        groups.append(group)
    return {"study_id": plan.get("study_id"), "planned_tasks": len(jobs),
            "present_records": len(records), "final_scores": final, "groups": groups,
            "paired_comparisons": paired_scenario_bootstrap(jobs, records, gold,
                                                            samples=bootstrap_samples, seed=seed),
            "notes": ["Missing tasks count as unsuccessful; no tool submissions are fabricated.",
                      "Prefix metrics concern tool results, not separately generated final answers.",
                      "Partial-prefix resource measurements may omit unobserved execution; actual call totals are separate."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True, help="directory containing task JSON files only")
    parser.add_argument("--gold", type=Path, default=ROOT / "benchmark/gold_labels.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()
    with args.gold.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    gold = {row["query_id"]: row["gold_label"] for row in rows}
    if len(gold) != len(rows):
        raise ValueError("duplicate gold query IDs")
    report = build_report(json.loads(args.plan.read_text()), load_records(args.records), gold,
                          bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()

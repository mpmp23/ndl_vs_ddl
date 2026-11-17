"""Read-only exploratory sensitivity analysis for the five completed models."""
import collections
import csv
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'astra', 'opus', 'deepseek', 'kimi', 'glm'}


def main():
    plan = json.loads((ROOT / 'results/task_inventory.json').read_text())
    if not (ROOT / 'results/recovery_history').is_dir():
        raise ValueError('Recovery history is required for retry sensitivity; obtain the supporting data artifact')
    with (ROOT / 'benchmark/gold_labels.csv').open() as handle:
        gold = {row['query_id']: row['gold_label'] for row in csv.DictReader(handle)}
    rows = {}
    for job in plan['jobs']:
        if job['model_key'] not in MODELS:
            continue
        record = json.loads((ROOT / 'results/records' / (job['run_id'] + '.json')).read_text())
        if (not record.get('finished') or record['job'] != job
                or record['bundle_sha256'] != plan['bundle_sha256']):
            raise ValueError('Incomplete or mismatched task: ' + job['run_id'])
        key = (job['model_key'], job['query_id'], job['repetition'], job['condition'])
        rows[key] = (job['scenario_id'], int(
            (record.get('final_answer') or {}).get('label') == gold[job['query_id']]))
    if len(rows) != 900:
        raise ValueError('Expected exactly 900 tasks')
    comparisons = []
    for left, right in [('DDL', 'TEXT'), ('NEOD', 'TEXT'), ('DDL', 'NEOD')]:
        clusters = collections.defaultdict(list)
        for (model, query, repetition, condition), (scenario, correct) in rows.items():
            if condition == left:
                clusters[scenario].append(correct - rows[(model, query, repetition, right)][1])
        ids = sorted(clusters)
        rng = random.Random(20261116)
        estimates = []
        for _ in range(2000):
            values = [value for scenario in rng.choices(ids, k=len(ids))
                      for value in clusters[scenario]]
            estimates.append(sum(values) / len(values))
        estimates.sort()
        leave_out = {}
        for omitted in ids:
            values = [value for scenario in ids if scenario != omitted
                      for value in clusters[scenario]]
            leave_out[omitted] = sum(values) / len(values)
        values = [value for group in clusters.values() for value in group]
        comparisons.append({'contrast': left + '-' + right,
                            'difference': sum(values) / len(values),
                            'percentile_95_interval': [estimates[49], estimates[1949]],
                            'leave_one_scenario_out': leave_out})
    affected = {}
    for path in (ROOT / 'results/recovery_history').glob('**/*.json'):
        if path.name == 'recovery.json':
            continue
        record = json.loads(path.read_text())
        job = record.get('job', {})
        if (job.get('model_key') in MODELS
                and (record.get('failure') or {}).get('kind') == 'missing_text_content'):
            key = (job['model_key'], job['query_id'], job['repetition'], job['condition'])
            affected[job['run_id']] = {'condition': job['condition'],
                                       'canonical_correct': rows[key][1]}
    print(json.dumps({'models': sorted(MODELS), 'tasks': len(rows),
                      'bootstrap_samples': 2000, 'seed': 20261116,
                      'comparisons': comparisons,
                      'archived_missing_text_tasks': affected}, indent=2))


if __name__ == '__main__':
    main()

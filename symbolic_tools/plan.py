"""Offline plan inventory. This module cannot make API calls."""
import argparse
import json
import random
from .benchmark_io import ROOT, load_inputs, validate_benchmark


def build_plan(config=None):
    config = config or json.loads((ROOT / 'configs/study.json').read_text())
    report = validate_benchmark()
    questions, _ = load_inputs()
    jobs = [dict(run_id=f'{model}__{condition}__{q.query_id}__r{rep}',
                 model_key=model, model_id=model_id, condition=condition,
                 query_id=q.query_id, scenario_id=q.scenario_id, repetition=rep)
            for model, model_id in config['models'].items()
            for condition in config['conditions']
            for q in questions
            for rep in range(1, config['repetitions'] + 1)]
    random.Random(config['run_order_seed']).shuffle(jobs)
    return {'study_id': config['study_id'], 'benchmark': report,
            'task_count': len(jobs), 'api_execution_enabled': False,
            'release_status': config['freeze_status'], 'jobs': jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-plan', action='store_true')
    args = parser.parse_args()
    plan = build_plan()
    if args.write_plan:
        output = ROOT / 'runs/plan.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps({k:v for k,v in plan.items() if k != 'jobs'}, indent=2))


if __name__ == '__main__':
    main()

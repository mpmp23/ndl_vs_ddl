"""Reproduce the paper's Sections 6-7 and Tables 4-7 with six models, offline.

First checks the original five-model results against the supplied manuscript.
No additional hypothesis tests, new runs, or semantic relabeling are performed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from symbolic_tools.analysis.report import build_report, load_records, reconstruct_trace, resource_summary
from symbolic_tools.analysis.score import LABELS, score_records
from symbolic_tools.benchmark_io import ROOT, validate_benchmark

PAPER = ROOT / 'results/provenance/source_paper.pdf'
DESTINATION = ROOT / 'results'
ORDER = ['astra', 'opus', 'deepseek', 'kimi', 'glm', 'gemini']
NAMES = dict(zip(ORDER, ['GPT-6 Astra', 'Claude Opus 5.5', 'DeepSeek V4.1 Flash 1017',
                         'Kimi K3.1 Pro', 'GLM 5.3', 'Gemini 4 Argon']))
CONDITIONS = ('TEXT', 'DDL', 'NEOD')
CONTRASTS = (('DDL', 'TEXT'), ('NEOD', 'TEXT'), ('DDL', 'NEOD'))
SEED = 20261116
SAMPLES = 2000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def correctness(job, records, gold):
    return int(((records.get(job['run_id']) or {}).get('final_answer') or {}).get('label') == gold[job['query_id']])


def pooled_f1(confusion):
    scores = []
    for label in LABELS:
        tp = confusion[label, label]
        fp = sum(n for (actual, predicted), n in confusion.items() if predicted == label and actual != label)
        fn = sum(n for (actual, predicted), n in confusion.items() if actual == label and predicted != label)
        scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
    return sum(scores) / len(scores)


def paired_comparisons(jobs, records, gold, samples=SAMPLES, seed=SEED):
    index = {}
    for job in jobs:
        key = job['model_key'], job['query_id'], job['repetition'], job['condition']
        if key in index:
            raise ValueError('Duplicate paired task')
        index[key] = job
    result = []
    for left, right in CONTRASTS:
        clusters = defaultdict(list)
        for (model, query, repetition, condition), job in index.items():
            if condition != left:
                continue
            other = index.get((model, query, repetition, right))
            if other is None or other['scenario_id'] != job['scenario_id']:
                raise ValueError('Missing or mismatched paired task')
            clusters[job['scenario_id']].append(correctness(job, records, gold) - correctness(other, records, gold))
        ids = sorted(clusters)
        values = [v for group in clusters.values() for v in group]
        if not values:
            raise ValueError('Empty comparison')
        rng = random.Random(seed)
        estimates = []
        for _ in range(samples):
            draw = [v for scenario in rng.choices(ids, k=len(ids)) for v in clusters[scenario]]
            estimates.append(sum(draw) / len(draw))
        estimates.sort()
        leave_out = {}
        for omitted in ids:
            remaining = [v for scenario in ids if scenario != omitted for v in clusters[scenario]]
            if remaining:
                leave_out[omitted] = sum(remaining) / len(remaining)
        result.append({'contrast': left + '-' + right, 'paired_tasks': len(values),
                       'scenario_clusters': len(ids), 'difference': sum(values) / len(values),
                       'percentile_95_interval': [estimates[int((samples - 1) * .025)],
                                                   estimates[int((samples - 1) * .975)]],
                       'leave_one_scenario_out': leave_out,
                       'leave_one_scenario_out_range': [min(leave_out.values()), max(leave_out.values())] if leave_out else None,
                       'bootstrap_samples': samples, 'seed': seed})
    return result


def evaluated_resource_records(records):
    """Include a canonical failed generation once; exclude archived retries.

    The paper counts recorded evaluated calls, not total project expenditure.
    A known no-answer generation is still an evaluated call even without a saved
    assistant turn. Its diagnostic metadata preserve its measured cost/time.
    """
    measured = []
    for record in records:
        turns = list(record.get('turns', []))
        metadata = (((record.get('failure') or {}).get('diagnostic') or {}).get('metadata') or {})
        ids = {t.get('metadata', {}).get('id') for t in turns}
        if metadata and (metadata.get('id') is None or metadata['id'] not in ids):
            stage = 'final' if record.get('job', {}).get('condition')=='TEXT' or record.get('trace') else 'query_failed_generation'
            turns.append({'stage': stage, 'metadata': metadata})
        measured.append({'turns': turns})
    return measured


def evaluated_resources(records):
    return resource_summary(evaluated_resource_records(records))['all']


def analyze(jobs, records, gold):
    scores = score_records(jobs, records, gold)
    per_model = {(s['model'], s['condition']): s for s in scores}
    models = [m for m in ORDER if any(j['model_key'] == m for j in jobs)]
    table4 = []
    for model in models:
        row = {'model': model, 'name': NAMES[model]}
        for c in CONDITIONS:
            cell = per_model[model, c]
            row[c] = cell['correct']
            if cell['total'] != 60:
                raise ValueError('Expected 60 tasks per model-condition')
        for left, right in (('DDL', 'TEXT'), ('NEOD', 'TEXT'), ('NEOD', 'DDL')):
            row[left + '-' + right + '_pp'] = 100 * (row[left] - row[right]) / 60
        table4.append(row)
    table5 = []
    agreement = {c: Counter() for c in ('DDL', 'NEOD')}
    confusion = {c: Counter() for c in CONDITIONS}
    for job in jobs:
        record = records[job['run_id']]
        c = job['condition']
        expected = gold[job['query_id']]
        label = (record.get('final_answer') or {}).get('label')
        confusion[c][expected, label if label in LABELS else 'Failure'] += 1
        if c == 'TEXT':
            continue
        valid = [r['label'] for r in record.get('tool_results', []) if r.get('label') in LABELS]
        if len(valid) > 1:
            raise ValueError('Tool continued after a valid result')
        g = agreement[c]
        if not valid:
            g['no_label'] += 1
            continue
        tool_correct = valid[0] == expected
        final_correct = label == expected
        g[('tool_correct' if tool_correct else 'tool_wrong') + ('_final_correct' if final_correct else '_final_wrong')] += 1
        if tool_correct and not final_correct:
            g['harmful_substantive_overrides' if label in LABELS else 'correct_tool_invalid_final'] += 1
    pooled = []
    table7 = []
    for c in CONDITIONS:
        subset = [records[j['run_id']] for j in jobs if j['condition'] == c]
        total = len(subset)
        correct = sum(correctness(r['job'], records, gold) for r in subset)
        pooled.append({'condition': c, 'total': total, 'correct': correct, 'accuracy': correct / total,
                       'macro_f1': pooled_f1(confusion[c]),
                       'tool_correct': sum(s['tool_correct'] for s in scores if s['condition'] == c) if c != 'TEXT' else None})
        table7.append({'condition': c, 'assigned': total, 'finished': sum(r.get('finished') is True for r in subset),
                       'invalid_final_outputs': sum(r.get('final_error') == 'invalid_final_answer' for r in subset),
                       'generation_failures': sum(bool(r.get('failure')) for r in subset),
                       'token_limit_no_answer': sum((r.get('failure') or {}).get('kind') == 'output_token_limit_no_text' for r in subset),
                       **evaluated_resources(subset)})
    for model in models:
        for c in ('DDL', 'NEOD'):
            subset = [j for j in jobs if j['model_key'] == model and j['condition'] == c]
            row = {'model': model, 'name': NAMES[model], 'condition': c, 'tasks': len(subset)}
            for k in (1, 2, 3):
                covered = correct = 0
                for job in subset:
                    trace, _ = reconstruct_trace(records[job['run_id']])
                    if trace is None:
                        continue
                    status = trace.status_at(k).value
                    covered += status in LABELS
                    correct += status == gold[job['query_id']]
                row[f'valid_k{k}'] = covered
                row[f'correct_k{k}'] = correct
                row[f'coverage_k{k}'] = covered / len(subset)
                row[f'tool_accuracy_k{k}'] = correct / len(subset)
                row[f'selective_accuracy_k{k}'] = correct / covered if covered else None
            table5.append(row)
    table6 = []
    for c, counts in agreement.items():
        keys = ('tool_correct_final_correct', 'tool_correct_final_wrong', 'tool_wrong_final_correct',
                'tool_wrong_final_wrong', 'no_label', 'harmful_substantive_overrides', 'correct_tool_invalid_final')
        table6.append({'condition': c, **{k: counts[k] for k in keys}})
    errors_by_label = []
    for c in CONDITIONS:
        for actual in LABELS:
            cells = {pred: confusion[c][actual, pred] for pred in (*LABELS, 'Failure')}
            errors_by_label.append({'condition': c, 'gold': actual, 'total': sum(cells.values()), **cells})
    return {'tasks': len(jobs), 'models': models, 'pooled_scores': pooled,
            'table4': table4, 'table5': table5, 'table6': table6, 'table7': table7,
            'pooled_tool_prefixes': [{'condition': c, 'tasks': sum(r['tasks'] for r in table5 if r['condition']==c),
                                      **{f'{kind}_k{k}':sum(r[f'{kind}_k{k}'] for r in table5 if r['condition']==c)
                                         for kind in ('valid','correct') for k in (1,2,3)}} for c in ('DDL','NEOD')],
            'neod_cost_increase_over_ddl': table7[2]['known_dollars'] / table7[1]['known_dollars'] - 1,
            'errors_by_label': errors_by_label,
            'paired_comparisons': paired_comparisons(jobs, records, gold)}


def retry_sensitivity(jobs, records, gold, directories):
    expected = {j['run_id']: j for j in jobs}
    affected = {}
    for directory in directories:
        if not directory.is_dir():
            raise ValueError('Recovery history missing: ' + str(directory))
        for path in sorted(directory.rglob('*.json')):
            archived = json.loads(path.read_text())
            job = archived.get('job') or {}
            rid = job.get('run_id')
            if rid not in expected or (archived.get('failure') or {}).get('kind') != 'missing_text_content':
                continue
            if job != expected[rid]:
                raise ValueError('Archived task identity mismatch')
            value = affected.setdefault(rid, {'model': job['model_key'], 'condition': job['condition'],
                                              'canonical_correct': correctness(job, records, gold), 'archive_paths': []})
            value['archive_paths'].append(str(path.relative_to(REPO) if path.is_relative_to(REPO) else path))
    cells = []
    for model in ('pooled', *[m for m in ORDER if any(j['model_key'] == m for j in jobs)]):
        for c in CONDITIONS:
            subset = [j for j in jobs if j['condition'] == c and (model == 'pooled' or j['model_key'] == model)]
            canonical = sum(correctness(j, records, gold) for j in subset)
            adjusted = sum(correctness(j, records, gold) for j in subset if j['run_id'] not in affected)
            cells.append({'model': model, 'condition': c, 'total': len(subset),
                          'canonical_correct': canonical, 'sensitivity_correct': adjusted,
                          'sensitivity_accuracy': adjusted / len(subset),
                          'affected_tasks': sum(j['run_id'] in affected for j in subset)})
    return {'rule': 'Count each task with an archived initial missing_text_content failure as unsuccessful, retaining the assigned denominator and one observation per task.',
            'affected_tasks': affected, 'scores': cells}


def verify_original(analysis, sensitivity):
    """Numbers transcribed from the supplied PDF, Sections 7.1-7.6/Tables 4-7."""
    expected = {'TEXT': (242, .771, 300, 3.7688, 1805.6, 1),
                'DDL': (291, .973, 614, 21.5953, 5247.5, 2),
                'NEOD': (276, .924, 633, 26.8866, 10224.2, 3)}
    for score, resources in zip(analysis['pooled_scores'], analysis['table7']):
        correct, f1, calls, cost, seconds, invalid = expected[score['condition']]
        assert score['correct'] == correct
        assert round(score['macro_f1'], 3) == f1
        assert resources['calls'] == calls
        assert round(resources['known_dollars'], 4) == cost
        assert round(resources['known_call_seconds'], 1) == seconds
        assert resources['invalid_final_outputs'] == invalid
    expected4 = [(54,60,60), (47,59,57), (49,57,55), (48,59,57), (44,56,47)]
    assert [tuple(r[c] for c in CONDITIONS) for r in analysis['table4']] == expected4
    expected5 = [(49,60,60,47,57,57), (60,60,60,52,52,52),
                 (60,60,60,56,56,56), (59,60,60,41,42,42),
                 (60,60,60,54,54,54), (47,60,60,17,24,24),
                 (59,60,60,55,56,56), (48,57,60,23,25,26),
                 (58,60,60,52,53,53), (56,60,60,29,30,30)]
    assert [tuple(r[f'{kind}_k{k}'] for kind in ('valid','correct') for k in (1,2,3)) for r in analysis['table5']] == expected5
    assert [tuple(r[k] for k in ('tool_correct_final_correct','tool_correct_final_wrong','tool_wrong_final_correct','tool_wrong_final_wrong','no_label')) for r in analysis['table6']] == [(271,5,20,4,0), (168,6,108,18,0)]
    expected_ci = [(2.0,37.0), (-4.2,32.2), (2.4,7.8)]
    expected_loso = [(12.3,19.3), (7.4,15.2), (4.1,5.6)]
    assert [tuple(round(100*v,1) for v in r['percentile_95_interval']) for r in analysis['paired_comparisons']] == expected_ci
    assert [tuple(round(100*v,1) for v in r['leave_one_scenario_out_range']) for r in analysis['paired_comparisons']] == expected_loso
    assert set(sensitivity['affected_tasks']) == {'deepseek__NEOD__Q011__r3'}
    assert next(r for r in sensitivity['scores'] if r['model']=='pooled' and r['condition']=='NEOD')['sensitivity_correct'] == 275
    return {'status': 'passed', 'scope': 'Original five-model counts, pooled macro-F1, Tables 4-7, pooled bootstrap intervals, leave-one-scenario-out ranges, and missing-text sensitivity match the supplied paper at its reported precision.'}


def markdown_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows])


def render(analysis):
    a = analysis
    lines = ['# Six-model update using the paper\'s analysis', '',
             'Same analyses as Sections 6-7 and Tables 4-7; 1,080 assigned outcomes, 360 per condition, 60 per model-condition. '
             'The original five-model analysis was reproduced before adding Gemini. '
             'One Gemini TEXT task exhausted its output-token budget without an answer and remains unsuccessful in the denominator.', '',
             '## 7.1 Final-answer accuracy', '',
             markdown_table(['Condition','Correct / assigned','Accuracy','Pooled macro-F1','Correct tool labels'],
                            [[r['condition'],f"{r['correct']}/{r['total']}",f"{r['accuracy']:.1%}",f"{r['macro_f1']:.3f}",
                              '—' if r['tool_correct'] is None else f"{r['tool_correct']}/{r['total']}"] for r in a['pooled_scores']]), '',
             '### Table 4. Correct final answers and paired differences', '',
             markdown_table(['Model','TEXT','DDL','NeoD','DDL−TEXT (pp)','NeoD−TEXT (pp)','NeoD−DDL (pp)'],
                            [[r['name'],r['TEXT'],r['DDL'],r['NEOD'],*[f'{r[k]:+.1f}' for k in ('DDL-TEXT_pp','NEOD-TEXT_pp','NEOD-DDL_pp')]] for r in a['table4']]), '',
             '## 7.2 Tool execution and repair', '',
             *[f"{r['condition']}: valid classifications after submissions 1/2/3: "
               + '/'.join(str(r[f'valid_k{k}']) for k in (1,2,3)) + f" out of {r['tasks']}; correct classifications: "
               + '/'.join(str(r[f'correct_k{k}']) for k in (1,2,3)) + '.' for r in a['pooled_tool_prefixes']], '',
             '### Table 5. Cumulative tool coverage and correct classifications (60 tasks per row)', '',
             markdown_table(['Model','Tool','Valid k=1','Valid k=2','Valid k=3','Correct k=1','Correct k=2','Correct k=3'],
                            [[r['name'],r['condition'],*[r[f'{kind}_k{k}'] for kind in ('valid','correct') for k in (1,2,3)]] for r in a['table5']]), '',
             'These are cumulative prefixes of one adaptive policy. Final answers are generated once after tool use; no final-answer accuracies are inferred for earlier stopping points.', '',
             '## 7.3 When models disagree with the tool', '',
             '### Table 6. Tool versus final-answer correctness (360 tasks per tool)', '',
             markdown_table(['Tool','Tool correct / final correct','Tool correct / final wrong','Tool wrong / final correct','Both wrong','No tool label'],
                            [[r['condition'],*[r[k] for k in ('tool_correct_final_correct','tool_correct_final_wrong','tool_wrong_final_correct','tool_wrong_final_wrong','no_label')]] for r in a['table6']]), '',
             'Invalid final answers count as wrong. A correct final answer following a wrong tool result does not by itself establish faithful symbolic reasoning.', '',
             markdown_table(['Tool','Harmful substantive overrides','Correct tool / invalid final'],
                            [[r['condition'],r['harmful_substantive_overrides'],r['correct_tool_invalid_final']] for r in a['table6']]), '',
             '## 7.4 Error concentration by label', '',
             markdown_table(['Condition','Gold label','Total','Predicted E','Predicted C','Predicted N','Failure'],
                            [[r['condition'],r['gold'],r['total'],*[r[k] for k in (*LABELS,'Failure')]] for r in a['errors_by_label']]), '',
             '## 7.5 Uncertainty and robustness', '',
             'Paired scenario-cluster bootstrap: 2,000 resamples, seed 20261116, 15 scenario clusters. '
             'Each sampled scenario retains all associated questions, six models, repetitions, and conditions.', '',
             markdown_table(['Contrast','Difference (pp)','Exploratory 95% interval (pp)','Leave-one-scenario-out range (pp)'],
                            [[r['contrast'],f"{100*r['difference']:+.1f}",
                              ' to '.join(f'{100*v:+.1f}' for v in r['percentile_95_interval']),
                              ' to '.join(f'{100*v:+.1f}' for v in r['leave_one_scenario_out_range'])] for r in a['paired_comparisons']]), '',
             'The NEOD−TEXT interval includes zero. Removing any one scenario preserves the positive direction of all three pooled contrasts. '
             'These are exploratory within-corpus descriptions, with the same scope as the original paper.', '',
             '### Archived initial missing-text sensitivity', '',
             a['retry_sensitivity']['rule'], '',
             markdown_table(['Model','Condition','Affected tasks','Canonical correct','Sensitivity correct / assigned','Sensitivity accuracy'],
                            [[r['model'],r['condition'],r['affected_tasks'],r['canonical_correct'],f"{r['sensitivity_correct']}/{r['total']}",f"{r['sensitivity_accuracy']:.1%}"]
                             for r in a['retry_sensitivity']['scores'] if r['model']=='pooled' or r['affected_tasks']]), '',
             'Affected task IDs: ' + ', '.join('`' + x + '`' for x in sorted(a['retry_sensitivity']['affected_tasks'])) + '.', '',
             'Duplicated archive copies are deduplicated by task ID. Already-unsuccessful canonical outcomes remain unsuccessful; no task is counted twice.', '',
             '## 7.6 Resource use', '',
             '### Table 7. Recorded evaluated model calls and known charges', '',
             markdown_table(['Condition','Invalid final outputs','Model calls','Known cost (USD)','Summed call seconds','Generation failures','Unpriced saved calls'],
                            [[r['condition'],r['invalid_final_outputs'],r['calls'],f"${r['known_dollars']:.4f}",f"{r['known_call_seconds']:.1f}",r['generation_failures'],r['missing_dollars_calls']] for r in a['table7']]), '',
             f"NEOD's recorded evaluated cost is {a['neod_cost_increase_over_ddl']:.1%} higher than DDL's.", '',
             'All conditions have 360 assigned and 360 finished task records. TEXT includes one known token-limit no-answer generation; '
             'its saved usage is counted once even though no assistant answer turn was saved. Invalid final outputs and no-answer generations are reported separately. '
             'Development activity and archived retries are excluded, following the paper. Some archived charges remain unknown. '
             'Summed call durations are not wall-clock campaign times, and conditions are not compute-matched.', '',
             '## Collection provenance and unchanged limitations', '',
             'Gemini has 145 retained historical outcomes from November 16, 2026 and 35 completion outcomes from December 24, 2026. '
             'The historical provider was google-ai-studio; the completion provider was google-vertex. '
             'Generation settings remain high reasoning effort and 16,384 maximum output tokens. Provider/date differences must be disclosed. '
             'The frozen labels and queries are unchanged. Exhaustive semantic auditing remains future work, as in the supplied paper. '
             'The bootstrap describes this development-exposed corpus, not a random population of legal documents or models.', '']
    return '\n'.join(lines)


def save_outputs(destination, analysis):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'analysis.json').write_text(json.dumps(analysis, indent=2, allow_nan=False) + '\n')
    (destination / 'paper_analysis.md').write_text(render(analysis))
    tables = destination / 'tables'
    tables.mkdir(exist_ok=True)
    for key in ('table4','table5','table6','table7','errors_by_label','pooled_scores'):
        rows = analysis[key]
        with (tables / (key + '.csv')).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader();writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', type=Path, default=PAPER)
    parser.add_argument('--output', type=Path, default=DESTINATION)
    args = parser.parse_args()
    validate_benchmark()
    if not args.paper.is_file():
        parser.error('Source paper not found; supply its local path with --paper')
    result_root = ROOT / 'results'
    plan = json.loads((result_root / 'task_inventory.json').read_text())
    if plan.get('layout_version') != 'six-model-results-v1':
        parser.error('Consolidate the completed data first: python scripts/consolidate_results.py')
    records = load_records(result_root / 'records')
    if len(plan['jobs']) != 1080 or len(records) != 1080:
        raise ValueError('Expected exactly 1,080 tasks and records')
    checksums = json.loads((result_root / 'record_checksums.json').read_text())
    if set(checksums) != {j['run_id']+'.json' for j in plan['jobs']}:
        raise ValueError('Canonical checksum inventory mismatch')
    for name, expected in checksums.items():
        if digest(result_root / 'records' / name) != expected:
            raise ValueError('Record checksum mismatch: ' + name)
    for job in plan['jobs']:
        record = records[job['run_id']]
        if record.get('job') != job or record.get('finished') is not True:
            raise ValueError('Unfinished or mismatched task: ' + job['run_id'])
        expected = plan['record_bundle_sha256'][job['run_id']]
        if record.get('bundle_sha256') != expected:
            raise ValueError('Record bundle mismatch: ' + job['run_id'])
        failure = record.get('failure') or {}
        if failure and failure.get('kind') != 'output_token_limit_no_text':
            raise ValueError('Unresolved infrastructure failure: ' + job['run_id'])
    with (ROOT / 'benchmark/gold_labels.csv').open(newline='') as handle:
        gold = {r['query_id']:r['gold_label'] for r in csv.DictReader(handle)}
    history = [result_root / 'recovery_history']
    original_jobs = [j for j in plan['jobs'] if j['model_key'] != 'gemini']
    original_records = {j['run_id']:records[j['run_id']] for j in original_jobs}
    baseline = analyze(original_jobs, original_records, gold)
    baseline_retry = retry_sensitivity(original_jobs, original_records, gold, history)
    verification = verify_original(baseline, baseline_retry)
    analysis = analyze(plan['jobs'], records, gold)
    analysis['retry_sensitivity'] = retry_sensitivity(plan['jobs'], records, gold, history)
    analysis['original_paper_reproduction'] = verification
    analysis['provenance'] = {'generated_at_utc': datetime.now(timezone.utc).isoformat(),
                              'source_paper': str(args.paper.resolve()), 'source_paper_sha256': digest(args.paper),
                              'analysis_script_sha256': digest(__file__),
                              'original_inventory_sha256': digest(result_root / 'provenance/original_task_inventory.json'),
                              'record_checksums_sha256': digest(result_root / 'record_checksums.json'),
                              'canonical_inventory_sha256': digest(result_root / 'task_inventory.json'),
                              'original_record_checksums_sha256': digest(result_root / 'provenance/five_model/record_checksums.json'),
                              'gemini_record_checksums_sha256': digest(result_root / 'provenance/gemini_completion/record_checksums.json'),
                              'gold_labels_sha256': digest(ROOT / 'benchmark/gold_labels.csv'),
                              'scope': 'Same analyses as the supplied paper, Sections 6-7 and Tables 4-7; no new statistical tests or semantic relabeling.'}
    save_outputs(args.output, analysis)
    summary = build_report(plan, records, gold)
    for group in summary['groups']:
        subset = [records[j['run_id']] for j in plan['jobs'] if j['model_key']==group['model'] and j['condition']==group['condition']]
        group['resources'] = resource_summary(evaluated_resource_records(subset))
    summary.update(collection_complete=True,
                   observed_no_answer_outcomes=sum((r.get('failure') or {}).get('kind')=='output_token_limit_no_text' for r in records.values()),
                   provenance=analysis['provenance'],
                   resource_note='Canonical evaluated calls include known no-answer usage once; archived retries are excluded, following the paper.')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'original_paper_reproduction': verification['status'], 'tasks': analysis['tasks'],
                      'output': str(args.output), 'pooled_scores': analysis['pooled_scores'],
                      'pooled_intervals': [{k:r[k] for k in ('contrast','difference','percentile_95_interval')} for r in analysis['paired_comparisons']]}, indent=2))


if __name__ == '__main__':
    main()

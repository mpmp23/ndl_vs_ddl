"""Finish the original Gemini inventory without rewriting historical observations.

Run from the repository root with the study virtual environment. Preparation and
reporting are offline; only --execute permits requests to OpenRouter.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from dotenv import load_dotenv
from symbolic_tools.analysis.report import build_report, load_records, resource_summary
from symbolic_tools.benchmark_io import ROOT, load_inputs
from symbolic_tools.client import OpenRouterClient
from symbolic_tools.engine import LegalTool
from symbolic_tools.prompts import initial_messages
from symbolic_tools.release import require_release
from symbolic_tools.runner import run_task
from scripts.gemini_transport import DiagnosticClient

DESTINATION = ROOT / 'results/gemini_completion'
ORIGINAL = ROOT / 'results/provenance/original_task_inventory.json'
HISTORICAL = ROOT / 'results/provenance/excluded_records'
# This orchestration-only predecessor remains the immutable inventory's source.
# Later invocations record their actual script and provider in execution manifests.
RECOVERY_V1_SHA256 = '76c59b4027fbfc0b4e36f29c3f9a7d12a5bdd5623efcd541c28f47c2087023f8'
RECOVERY_V2_SHA256 = 'f1fb768736c49d59132b58c0c96464d172a74f542e22ba9c0bd7b265bd5874f4'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def successful(record):
    # Invalid answers and confirmed token exhaustion are observed model outcomes,
    # not retry candidates. Collection completion is distinct from answer coverage.
    failure = record.get('failure') or {}
    return record.get('finished') is True and (not failure or failure.get('kind') == 'output_token_limit_no_text')


def prepare(destination=DESTINATION):
    config = json.loads((ROOT / 'configs/study.json').read_text())
    evidence = json.loads((ROOT / 'evidence/publication.json').read_text())
    bundle = require_release(config, evidence)
    original = json.loads(ORIGINAL.read_text())
    jobs = [j for j in original['jobs'] if j['model_key'] == 'gemini']
    if len(jobs) != 180 or {j['model_id'] for j in jobs} != {'google/gemini-4-argon'}:
        raise ValueError('Unexpected original Gemini inventory')
    if len({j['run_id'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate original Gemini task')
    questions, passages = load_inputs()
    questions = {q.query_id: q for q in questions}
    settings = None
    sources = {}
    failures = []
    for job in jobs:
        path = HISTORICAL / (job['run_id'] + '.json')
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if record['job'] != job or record['bundle_sha256'] != original['bundle_sha256']:
            raise ValueError('Historical record identity mismatch: ' + job['run_id'])
        sources[path.name] = digest(path)
        if not successful(record):
            # These three original failures have no saved billed turns. Do not
            # silently discard a partial observation if other records appear.
            if record.get('turns') or not record.get('failure'):
                raise ValueError('Historical partial task requires inspection: ' + job['run_id'])
            failures.append(job['run_id'])
            continue
        tool = LegalTool(job['condition']) if job['condition'] != 'TEXT' else None
        expected = initial_messages(job['condition'], questions[job['query_id']], passages,
                                    tool.registry if tool else None)
        if not record.get('turns') or record['turns'][0]['input_messages'] != expected:
            raise ValueError('Historical initial prompt mismatch: ' + job['run_id'])
        for turn in record['turns']:
            meta = turn['metadata']
            current = {k: meta[k] for k in ('requested_model', 'requested_provider', 'settings')}
            if settings is not None and current != settings:
                raise ValueError('Inconsistent historical provider settings')
            settings = current
    if settings is None:
        raise ValueError('No historical settings to recover')
    prior_history = {str(p.relative_to(ROOT / 'results/recovery_history')): digest(p)
                     for p in sorted((ROOT / 'results/recovery_history').rglob('gemini*.json'))}
    plan = {
        'study_id': 'fixed-symbolic-tools-gemini-completion',
        'task_count': len(jobs), 'jobs': jobs,
        'historical_bundle_sha256': original['bundle_sha256'],
        'continuation_bundle_sha256': bundle,
        'original_inventory_sha256': digest(ORIGINAL),
        'recovery_script_sha256': digest(__file__),
        'historical_record_sha256': sources,
        'prior_recovery_history_sha256': prior_history,
        'historical_failures_to_retry': failures,
        'provider_settings': settings,
        'transport_timeout_seconds': 180,
        'transport_timeout_note': 'Continuation transport timeout; historical timeout not recoverable from saved turns.',
        'policy': 'Keep historical outcomes; run only absent tasks or archived infrastructure failures; no accuracy-based reruns.',
    }
    destination.mkdir(parents=True, exist_ok=True)
    inventory = destination / 'task_inventory.json'
    if inventory.exists():
        saved = json.loads(inventory.read_text())
        saved_hash = saved.get('recovery_script_sha256')
        expected = {**plan, 'recovery_script_sha256': saved_hash}
        if saved != expected or saved_hash not in {RECOVERY_V1_SHA256, RECOVERY_V2_SHA256, digest(__file__)}:
            raise ValueError('Recovery inventory changed; inspect before making paid calls')
        plan = saved
    else:
        write_json(inventory, plan)
    records = destination / 'records'
    history = destination / 'recovery_history/original'
    records.mkdir(exist_ok=True)
    history.mkdir(parents=True, exist_ok=True)
    for name, checksum in sources.items():
        target = (history if name[:-5] in failures else records) / name
        if target.exists():
            if digest(target) != checksum:
                raise ValueError('Historical copy changed: ' + name)
        else:
            shutil.copy2(HISTORICAL / name, target)
    for relative, checksum in prior_history.items():
        target = destination / 'recovery_history/prior_campaign' / relative
        if target.exists() and digest(target) != checksum:
            raise ValueError('Prior recovery history changed: ' + relative)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / 'results/recovery_history' / relative, target)
    return plan


def pending(plan, destination=DESTINATION):
    observations = load_records(destination / 'records')
    expected = {j['run_id']: j for j in plan['jobs']}
    if observations.keys() - expected.keys():
        raise ValueError('Unplanned recovery observations')
    result = []
    for job in plan['jobs']:
        record = observations.get(job['run_id'])
        if record is None:
            result.append(job)
            continue
        if record['job'] != job:
            raise ValueError('Recovery job mismatch')
        historical = job['run_id'] + '.json' in plan['historical_record_sha256'] and job['run_id'] not in plan['historical_failures_to_retry']
        bundle = plan['historical_bundle_sha256'] if historical else plan['continuation_bundle_sha256']
        if record.get('bundle_sha256') != bundle:
            raise ValueError('Recovery bundle mismatch')
        if not successful(record):
            raise ValueError('Recovery task requires inspection before --retry-failed: ' + job['run_id'])
    return result


def archive_failures(plan, destination):
    expected = {j['run_id']: j for j in plan['jobs']}
    for path in sorted((destination / 'records').glob('*.json')):
        record = json.loads(path.read_text())
        if record.get('job') != expected.get(path.stem):
            raise ValueError('Recovery job mismatch')
        if successful(record):
            continue
        if not record.get('failure'):
            raise ValueError('Interrupted task requires manual inspection: ' + path.stem)
        archive = destination / 'recovery_history' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        archive.mkdir(parents=True)
        path.rename(archive / path.name)


def preflight():
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key:
        raise RuntimeError('OPENROUTER_API_KEY missing; update the local .env file')
    try:
        with urlopen(Request('https://openrouter.ai/api/v1/key',
                             headers={'Authorization': 'Bearer ' + key}), timeout=30) as response:
            json.load(response)
    except HTTPError as error:
        raise RuntimeError(f'OpenRouter credential check failed: HTTP {error.code}') from None
    except (URLError, OSError):
        raise RuntimeError('OpenRouter credential check failed: network error') from None


def ensure_provider_available(model, provider):
    try:
        with urlopen('https://openrouter.ai/api/v1/models/' + model + '/endpoints', timeout=30) as response:
            endpoints = json.load(response)['data']['endpoints']
    except HTTPError as error:
        raise RuntimeError(f'OpenRouter endpoint check failed: HTTP {error.code}') from None
    except (URLError, OSError, ValueError, KeyError, TypeError):
        raise RuntimeError('OpenRouter endpoint check failed; no paid task started') from None
    available = {e.get('tag', '').split('/')[0] for e in endpoints}
    if provider not in available:
        raise RuntimeError(f'Provider {provider} is unavailable for {model}. '
                           f'Available providers: {", ".join(sorted(available))}. '
                           'Use --provider explicitly to record a provider change.')


def execution_manifest(plan, provider, jobs, destination=DESTINATION):
    path = destination / 'execution_manifests' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
    path.parent.mkdir(exist_ok=True)
    value = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'recovery_script_sha256': digest(__file__),
        'transport_adapter_sha256': digest(Path(__file__).with_name('gemini_transport.py')),
        'source_inventory_sha256': digest(destination / 'task_inventory.json'),
        'continuation_bundle_sha256': plan['continuation_bundle_sha256'],
        'model': plan['provider_settings']['requested_model'],
        'historical_provider': plan['provider_settings']['requested_provider'],
        'requested_provider': provider,
        'generation_settings': plan['provider_settings']['settings'],
        'transport_timeout_seconds': plan['transport_timeout_seconds'],
        'planned_run_ids': [j['run_id'] for j in jobs],
        'note': 'Provider and collection-period changes must be disclosed; this is an extension of the historical campaign.',
        'no_text_policy': 'Confirmed finish_reason=length with no answer is retained as an unsuccessful observed outcome, not retried. Other missing text stops dispatch for inspection.',
    }
    write_json(path, value)
    return digest(path)


class ManifestClient:
    def __init__(self, client, manifest_sha256):
        self.client = client
        self.manifest_sha256 = manifest_sha256

    def complete(self, messages):
        completion = self.client.complete(messages)
        return replace(completion, metadata={**completion.metadata,
                                             'execution_manifest_sha256': self.manifest_sha256})


def report(plan, destination=DESTINATION):
    records = load_records(destination / 'records')
    with (ROOT / 'benchmark/gold_labels.csv').open(newline='') as handle:
        gold = {row['query_id']: row['gold_label'] for row in csv.DictReader(handle)}
    summary = build_report(plan, records, gold)
    complete = len(records) == len(plan['jobs']) and all(successful(r) for r in records.values())
    summary['collection_complete'] = complete
    summary['collection_note'] = 'Historical observations and later completion must be disclosed as separate collection periods.'
    summary['reporting_script_sha256'] = digest(__file__)
    dates = {}
    for record in records.values():
        period = 'historical' if record['bundle_sha256'] == plan['historical_bundle_sha256'] else 'continuation'
        metadata = [t.get('metadata', {}) for t in record.get('turns', [])]
        metadata.append(((record.get('failure') or {}).get('diagnostic') or {}).get('metadata') or {})
        dates.setdefault(period, []).extend(m['started_at'] for m in metadata if m.get('started_at'))
    summary['collection_periods_utc'] = {k: {'first_call': min(v), 'last_call': max(v)} for k, v in dates.items() if v}
    provider_calls = Counter(t.get('metadata', {}).get('requested_provider', 'unknown')
                             for r in records.values() for t in r.get('turns', []))
    summary['provider_saved_calls'] = dict(provider_calls)
    summary['provider_change_note'] = 'Provider and collection period can affect results; preserve these differences when interpreting the extension.'
    archived = [json.loads(p.read_text()) for p in (destination / 'recovery_history').rglob('*.json')]
    summary['recovery_history_resources'] = resource_summary(archived)
    logged = records.values()
    saved_diagnostics = {t.get('metadata', {}).get('response_diagnostic_sha256')
                         for r in list(logged) + archived for t in r.get('turns', [])}
    unlogged_responses = []
    for path in (destination / 'response_diagnostics').rglob('*.json'):
        if digest(path) not in saved_diagnostics:
            diagnostic = json.loads(path.read_text())
            unlogged_responses.append({'turns': [{'metadata': diagnostic['metadata']}]})
    summary['response_resources_without_saved_turns'] = resource_summary(unlogged_responses)
    summary['all_saved_call_resources'] = resource_summary(list(records.values()) + archived + unlogged_responses)
    summary['observed_no_answer_outcomes'] = sum((r.get('failure') or {}).get('kind') == 'output_token_limit_no_text' for r in records.values())
    summary['recovery_history_note'] = 'Failed calls without saved usage can have unknown cost; archived resources are not a complete billing total.'
    write_json(destination / 'summary.json', summary)
    write_json(destination / 'record_checksums.json', {p.name: digest(p) for p in sorted((destination / 'records').glob('*.json'))})
    status = 'COMPLETE' if complete else 'INCOMPLETE — do not present as completed Gemini results'
    lines = ['# Gemini completion results', '', status, '',
             '| Condition | Planned | Valid final answers | Correct | Accuracy (planned denominator) |',
             '|---|---:|---:|---:|---:|']
    for score in summary['final_scores']:
        lines.append(f"| {score['condition']} | {score['total']} | {score['valid_final']} | {score['correct']} | {score['final_accuracy']:.1%} |")
    denominator_note = ('No-answer and invalid-answer outcomes count as failures in the planned denominator.' if complete else
                        'Missing and invalid observations count as failures in this interim table; completed-only accuracy would be biased.')
    lines += ['', denominator_note, '',
              'Collection provenance: 145 historical successful tasks were retained byte for byte. '
              'The continuation was planned for 32 absent tasks and 3 archived provider failures. '
              'Initial prompts match every historical successful record; model, generation settings, '
              'and the three-submission tool policy are preserved. The original provider was google-ai-studio; '
              'explicit continuation provider selections are recorded in execution_manifests and turn metadata. '
              'New observations retain the current publication '
              'bundle hash; historical records retain their V3 hashes. Disclose the later collection period '
              'and provider changes when adding Gemini to the paper.', '',
              'A confirmed token limit with no visible answer is retained as an unsuccessful observed outcome; '
              'it is not retried or silently dropped. Collection completion does not imply full answer coverage.', '',
              'Saved calls by requested provider: ' + json.dumps(dict(provider_calls), sort_keys=True) + '.', '']
    (destination / 'paper_results.md').write_text('\n'.join(lines))
    if complete:
        original = json.loads(ORIGINAL.read_text())
        checksums = json.loads((ROOT / 'results/record_checksums.json').read_text())
        # Accept manifests keyed by filenames or run IDs.
        for name, checksum in checksums.items():
            filename = name if name.endswith('.json') else name + '.json'
            if digest(ROOT / 'results/records' / filename) != checksum:
                raise ValueError('Five-model historical checksum mismatch: ' + name)
        combined = load_records(ROOT / 'results/records')
        if combined.keys() & records.keys():
            raise ValueError('Duplicate records while pooling models')
        combined.update(records)
        pooled = build_report(original, combined, gold)
        write_json(destination / 'six_model_summary.json', pooled)
        lines = ['# Six-model results after Gemini completion', '',
                 '| Condition | Correct final answers | Final accuracy | Correct tool classifications |',
                 '|---|---:|---:|---:|']
        for condition in ('TEXT', 'DDL', 'NEOD'):
            scores = [s for s in pooled['final_scores'] if s['condition'] == condition]
            total = sum(s['total'] for s in scores)
            correct = sum(s['correct'] for s in scores)
            tool = '—' if condition == 'TEXT' else f"{sum(s['tool_correct'] for s in scores)}/{total}"
            lines.append(f'| {condition} | {correct}/{total} | {correct/total:.1%} | {tool} |')
        lines += ['', 'The six-model extension contains 1,080 tasks (60 per model-condition). '
                  'Gemini includes observations collected after the original manuscript cutoff. '
                  'Report this completion and its collection dates explicitly; the original five-model analysis '
                  'and its post-hoc cutoff restriction remain available as sensitivity results. '
                  'The original Gemini provider was google-ai-studio; any Vertex completion also changes '
                  'the provider, so its effect cannot be separated from the later collection period. '
                  'Per-model paired scenario-cluster intervals are in six_model_summary.json. '
                  'The 15 scenarios, rather than repetitions, are the resampling units.', '']
        (destination / 'six_model_paper_results.md').write_text('\n'.join(lines))
    return {'planned': len(plan['jobs']), 'retained_or_completed': sum(successful(r) for r in records.values()),
            'missing': len(plan['jobs']) - len(records), 'collection_complete': complete,
            'remaining_tasks': len(plan['jobs']) - sum(successful(r) for r in records.values())}


def consolidated_status():
    root = ROOT / 'results'
    path = root / 'task_inventory.json'
    if not path.exists():
        return None
    plan = json.loads(path.read_text())
    if plan.get('layout_version') != 'six-model-results-v1':
        return None
    jobs = [j for j in plan['jobs'] if j['model_key']=='gemini']
    if len(jobs) != 180:
        raise ValueError('Consolidated Gemini inventory differs')
    for job in jobs:
        record = json.loads((root / 'records' / (job['run_id']+'.json')).read_text())
        if record.get('job') != job or not successful(record):
            raise ValueError('Consolidated observation requires inspection; restore it from your data backup')
    return {'planned':180,'retained_or_completed':180,'missing':0,'collection_complete':True,
            'remaining_tasks':0,'results':str(root),
            'analysis_command':'symbolic_tools/.venv/bin/python scripts/paper_analysis.py'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--max-tasks', type=int, help='Run at most this many pending tasks, for a diagnostic check')
    parser.add_argument('--provider', choices=('google-ai-studio', 'google-vertex'),
                        help='Explicit continuation provider; defaults to the historical provider. Changes are recorded.')
    parser.add_argument('--retry-failed', action='store_true', help='Archive inspected infrastructure failures, retaining their usage, before retrying')
    args = parser.parse_args()
    if args.retry_failed and not args.execute:
        parser.error('--retry-failed requires --execute')
    if args.max_tasks is not None and args.max_tasks < 1:
        parser.error('--max-tasks must be positive')
    status = consolidated_status()
    if status is not None:
        print(json.dumps(status), flush=True)
        return
    DESTINATION.mkdir(parents=True, exist_ok=True)
    lock = DESTINATION / 'coordinator.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(str(os.getpid()))
        plan = prepare()
        print(json.dumps(report(plan)), flush=True)
        if not args.execute:
            return
        load_dotenv(REPO / '.env', override=False)
        preflight()  # Invalid credentials must not create failed task observations.
        settings = plan['provider_settings']
        provider = args.provider or settings['requested_provider']
        ensure_provider_available(settings['requested_model'], provider)
        if args.retry_failed:
            archive_failures(plan, DESTINATION)
        jobs = pending(plan)
        if args.max_tasks is not None:
            jobs = jobs[:args.max_tasks]
        if not jobs:
            return
        manifest_sha256 = execution_manifest(plan, provider, jobs)
        questions, passages = load_inputs()
        questions = {q.query_id: q for q in questions}
        for index, job in enumerate(jobs, 1):
            print(f"Starting {index}/{len(jobs)}: {job['run_id']}", flush=True)
            client = DiagnosticClient.from_environment(
                model=settings['requested_model'], provider=provider,
                settings=settings['settings'], timeout_seconds=plan['transport_timeout_seconds'], enabled=True,
                diagnostics_directory=DESTINATION / 'response_diagnostics' / job['run_id'])
            client = ManifestClient(client, manifest_sha256)
            observation = run_task(job, questions[job['query_id']], passages, client,
                                   output_path=DESTINATION / 'records' / (job['run_id'] + '.json'),
                                   bundle_sha256=plan['continuation_bundle_sha256'])
            print(json.dumps({'run_id': job['run_id'], 'failure': observation['failure'],
                              'final_error': observation['final_error']}), flush=True)
            if observation['failure'] and not successful(observation):
                failure = observation['failure']
                raise RuntimeError(f"Infrastructure circuit open: {job['run_id']}: "
                                   f"{failure.get('kind')} HTTP {failure.get('http_status')}; "
                                   'inspect the saved task before --retry-failed')
    finally:
        try:
            if (DESTINATION / 'task_inventory.json').exists():
                print(json.dumps(report(json.loads((DESTINATION / 'task_inventory.json').read_text()))), flush=True)
        finally:
            lock.unlink()


if __name__ == '__main__':
    main()

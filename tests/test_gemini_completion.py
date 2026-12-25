import importlib.util
import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

spec = importlib.util.spec_from_file_location('complete_gemini', Path(__file__).resolve().parents[1] / 'scripts/complete_gemini.py')
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def fixture_plan():
    job = {'run_id': 'gemini__TEXT__Q001__r1', 'model_key': 'gemini',
           'model_id': 'google/gemini-4-argon', 'condition': 'TEXT',
           'query_id': 'Q001', 'scenario_id': 'S001', 'repetition': 1}
    return {'jobs': [job], 'historical_record_sha256': {}, 'historical_failures_to_retry': [],
            'historical_bundle_sha256': 'old', 'continuation_bundle_sha256': 'new'}


def save_record(tmp_path, record):
    directory = tmp_path / 'records'
    directory.mkdir(exist_ok=True)
    (directory / 'gemini__TEXT__Q001__r1.json').write_text(json.dumps(record))


def test_pending_never_reruns_invalid_model_answer(tmp_path):
    plan = fixture_plan()
    save_record(tmp_path, {'job': plan['jobs'][0], 'finished': True, 'failure': None,
                           'final_answer': None, 'final_error': 'invalid_final_answer', 'bundle_sha256': 'new'})
    assert recovery.pending(plan, tmp_path) == []


def test_confirmed_token_exhaustion_is_retained_without_retry(tmp_path):
    plan = fixture_plan()
    record = {'job': plan['jobs'][0], 'finished': True,
              'failure': {'kind': 'output_token_limit_no_text'},
              'final_answer': None, 'bundle_sha256': 'new'}
    save_record(tmp_path, record)
    assert recovery.successful(record)
    assert recovery.pending(plan, tmp_path) == []
    recovery.archive_failures(plan, tmp_path)
    assert not (tmp_path / 'recovery_history').exists()


def test_failed_task_requires_explicit_archiving(tmp_path):
    plan = fixture_plan()
    record = {'job': plan['jobs'][0], 'finished': True, 'failure': {'kind': 'http_error'},
              'turns': [{'metadata': {'usage': {'cost': 0.1}}}], 'bundle_sha256': 'new'}
    save_record(tmp_path, record)
    with pytest.raises(ValueError, match='requires inspection'):
        recovery.pending(plan, tmp_path)
    recovery.archive_failures(plan, tmp_path)
    assert recovery.pending(plan, tmp_path) == plan['jobs']
    archived = list((tmp_path / 'recovery_history').rglob('*.json'))
    assert len(archived) == 1 and json.loads(archived[0].read_text()) == record


def test_interrupted_task_cannot_be_automatically_retried(tmp_path):
    plan = fixture_plan()
    save_record(tmp_path, {'job': plan['jobs'][0], 'finished': False, 'failure': None})
    with pytest.raises(ValueError, match='manual inspection'):
        recovery.archive_failures(plan, tmp_path)


def test_new_observations_cannot_claim_historical_bundle(tmp_path):
    plan = fixture_plan()
    save_record(tmp_path, {'job': plan['jobs'][0], 'finished': True, 'failure': None, 'bundle_sha256': 'old'})
    with pytest.raises(ValueError, match='bundle mismatch'):
        recovery.pending(plan, tmp_path)


def test_invalid_credentials_stop_before_task_creation(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-secret')
    def rejected(*args, **kwargs):
        raise HTTPError('https://openrouter.ai/api/v1/key', 401, 'Unauthorized', {}, None)
    monkeypatch.setattr(recovery, 'urlopen', rejected)
    with pytest.raises(RuntimeError, match='HTTP 401') as error:
        recovery.preflight()
    assert 'test-secret' not in str(error.value)


def test_unavailable_historical_provider_stops_before_task_creation(monkeypatch):
    payload = {'data': {'endpoints': [{'tag': 'google-vertex/global'}]}}
    monkeypatch.setattr(recovery, 'urlopen', lambda *args, **kwargs: io.StringIO(json.dumps(payload)))
    with pytest.raises(RuntimeError, match='google-ai-studio is unavailable'):
        recovery.ensure_provider_available('google/gemini-4-argon', 'google-ai-studio')
    recovery.ensure_provider_available('google/gemini-4-argon', 'google-vertex')


def test_execution_manifest_records_explicit_provider_change(tmp_path):
    plan = fixture_plan()
    plan.update(provider_settings={'requested_model': 'google/gemini-4-argon',
                                  'requested_provider': 'google-ai-studio',
                                  'settings': {'max_tokens': 16384, 'reasoning': {'effort': 'high'}}},
                transport_timeout_seconds=180)
    recovery.write_json(tmp_path / 'task_inventory.json', plan)
    before = (tmp_path / 'task_inventory.json').read_bytes()
    checksum = recovery.execution_manifest(plan, 'google-vertex', plan['jobs'], tmp_path)
    path = next((tmp_path / 'execution_manifests').glob('*.json'))
    value = json.loads(path.read_text())
    assert recovery.digest(path) == checksum
    assert value['historical_provider'] == 'google-ai-studio'
    assert value['requested_provider'] == 'google-vertex'
    assert value['generation_settings'] == plan['provider_settings']['settings']
    assert (tmp_path / 'task_inventory.json').read_bytes() == before


def test_manifest_reference_persisted_in_completion_metadata():
    from symbolic_tools.client import Completion
    original = Completion('answer', {'role': 'assistant', 'content': 'answer'}, {'id': 'call-one'})
    class Client:
        def complete(self, messages):
            return original
    result = recovery.ManifestClient(Client(), 'manifest-hash').complete([])
    assert result.metadata == {'id': 'call-one', 'execution_manifest_sha256': 'manifest-hash'}
    assert original.metadata == {'id': 'call-one'}


def test_consolidated_completion_never_starts_paid_calls(monkeypatch,tmp_path):
    status={'planned':180,'collection_complete':True,'remaining_tasks':0}
    monkeypatch.setattr(recovery,'consolidated_status',lambda:status)
    monkeypatch.setattr(recovery,'preflight',lambda:pytest.fail('Network check attempted after consolidation'))
    monkeypatch.setattr(recovery,'DESTINATION',tmp_path/'old_gemini_folder')
    monkeypatch.setattr('sys.argv',['complete_gemini.py','--execute','--provider','google-vertex','--retry-failed'])
    recovery.main()
    assert not (tmp_path/'old_gemini_folder').exists()


def test_preparation_preserves_historical_bytes_and_release(tmp_path):
    if not recovery.ORIGINAL.exists():
        pytest.skip('Local historical observations are required for integration verification')
    plan = recovery.prepare(tmp_path)
    assert len(recovery.pending(plan, tmp_path)) == 35
    assert len(list((tmp_path / 'records').glob('*.json'))) == 145
    assert len(list((tmp_path / 'recovery_history/original').glob('*.json'))) == 3
    assert recovery.prepare(tmp_path) == plan
    # A routing-only update must preserve the original frozen inventory bytes.
    plan['recovery_script_sha256'] = recovery.RECOVERY_V1_SHA256
    recovery.write_json(tmp_path / 'task_inventory.json', plan)
    before = (tmp_path / 'task_inventory.json').read_bytes()
    assert recovery.prepare(tmp_path) == plan
    assert (tmp_path / 'task_inventory.json').read_bytes() == before
    for path in (tmp_path / 'records').glob('*.json'):
        assert recovery.digest(path) == plan['historical_record_sha256'][path.name]
    status = recovery.report(plan, tmp_path)
    assert status == {'planned': 180, 'retained_or_completed': 145, 'missing': 35,
                      'collection_complete': False, 'remaining_tasks': 35}
    assert not (tmp_path / 'six_model_summary.json').exists()

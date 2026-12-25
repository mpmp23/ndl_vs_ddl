import io
import json

import pytest

from scripts.gemini_transport import DiagnosticClient
from symbolic_tools.client import ClientError


def response(content=None, finish='length'):
    return {'id': 'test-generation', 'model': 'google/gemini-4-argon', 'provider': 'Google',
            'usage': {'prompt_tokens': 100, 'completion_tokens': 16384, 'cost': .125,
                      'completion_tokens_details': {'reasoning_tokens': 16384}},
            'choices': [{'finish_reason': finish, 'native_finish_reason': 'MAX_TOKENS',
                         'message': {'role': 'assistant', 'content': content,
                                     'reasoning': 'PRIVATE_REASONING_TEXT'}}]}


def client(tmp_path, data, requests=None):
    def opener(request, **kwargs):
        if requests is not None:
            requests.append(json.loads(request.data))
        return io.BytesIO(json.dumps(data).encode())
    return DiagnosticClient(api_key='PRIVATE_TEST_KEY', model='google/gemini-4-argon',
                            provider='google-vertex', settings={'max_tokens': 16384, 'reasoning': {'effort': 'high'}},
                            timeout_seconds=180, enabled=True, opener=opener,
                            diagnostics_directory=tmp_path / 'response_diagnostics/test')


@pytest.mark.parametrize('content,finish,kind', [(None, 'length', 'output_token_limit_no_text'),
                                              ('', 'length', 'output_token_limit_no_text'),
                                              (None, 'stop', 'missing_text_content'),
                                              ('', 'stop', 'empty_text_content')])
def test_missing_text_preserves_diagnostics_without_guessing(tmp_path, content, finish, kind):
    requests = []
    obj = client(tmp_path, response(content, finish), requests)
    with pytest.raises(ClientError) as error:
        obj.complete([{'role': 'user', 'content': 'PRIVATE_PROMPT'}])
    assert error.value.kind == kind
    metadata = error.value.diagnostic['metadata']
    assert metadata['finish_reason'] == finish
    assert metadata['id'] == 'test-generation'
    assert metadata['usage']['cost'] == .125
    assert metadata['usage']['completion_tokens_details']['reasoning_tokens'] == 16384
    path = next((tmp_path / 'response_diagnostics/test').glob('*.json'))
    saved = path.read_text()
    assert 'PRIVATE_REASONING_TEXT' not in saved
    assert 'PRIVATE_TEST_KEY' not in saved
    assert 'PRIVATE_PROMPT' not in saved
    assert 'PRIVATE_REASONING_TEXT' not in repr(error.value.diagnostic)
    assert len(requests) == 1
    assert requests[0]['max_tokens'] == 16384
    assert requests[0]['reasoning'] == {'effort': 'high'}
    assert requests[0]['provider']['allow_fallbacks'] is False
    assert requests[0]['stream'] is False


def test_text_blocks_are_returned_as_existing_text(tmp_path):
    data = response([{'type': 'text', 'text': 'one'}, {'type': 'text', 'text': ' two'}], 'stop')
    result = client(tmp_path, data).complete([{'role': 'user', 'content': 'test'}])
    assert result.content == 'one two'
    assert result.metadata['response_diagnostic_sha256']
    assert json.loads(next((tmp_path / 'response_diagnostics/test').glob('*.json')).read_text())['normalized_text_blocks']


def test_reasoning_blocks_are_never_used_as_answer(tmp_path):
    data = response([{'type': 'reasoning', 'text': 'PRIVATE_REASONING_TEXT'}], 'stop')
    with pytest.raises(ClientError, match='missing_text_content'):
        client(tmp_path, data).complete([{'role': 'user', 'content': 'test'}])


@pytest.mark.parametrize('content', [None, 'invalid answer'])
def test_failed_and_successful_call_costs_are_counted_once(tmp_path, content):
    from scripts.complete_gemini import report
    from symbolic_tools.benchmark_io import load_inputs
    from symbolic_tools.runner import run_task
    questions, passages = load_inputs()
    q = questions[0]
    job = {'run_id': f'gemini__TEXT__{q.query_id}__r1', 'model_key': 'gemini',
           'model_id': 'google/gemini-4-argon', 'condition': 'TEXT',
           'query_id': q.query_id, 'scenario_id': q.scenario_id, 'repetition': 1}
    other = {**job, 'run_id': f'gemini__TEXT__{q.query_id}__r2', 'repetition': 2}
    plan = {'jobs': [job, other], 'historical_bundle_sha256': 'old'}
    obj = client(tmp_path, response(content, 'length' if content is None else 'stop'))
    record = run_task(job, q, passages, obj, output_path=tmp_path / 'records' / (job['run_id'] + '.json'), bundle_sha256='new')
    assert record['finished']
    report(plan, tmp_path)
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['all_saved_call_resources']['all']['known_dollars'] == .125
    assert summary['all_saved_call_resources']['all']['calls'] == 1
    assert summary['observed_no_answer_outcomes'] == (1 if content is None else 0)
    metadata = record['failure']['diagnostic']['metadata'] if content is None else record['turns'][0]['metadata']
    assert summary['collection_periods_utc']['continuation']['first_call'] == metadata['started_at']

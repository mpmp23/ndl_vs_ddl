import json
import shutil
import pytest
from symbolic_tools.benchmark_io import BENCHMARK, load_inputs, model_input, validate_benchmark
from symbolic_tools.plan import build_plan


def test_frozen_existing_benchmark():
    assert validate_benchmark() == {'questions':20, 'scenarios':15, 'passages':22,
        'labels':{'Entailment':7, 'Contradiction':7, 'NotMentioned':6}}


def test_model_inputs_exclude_gold_and_relevance_metadata():
    questions, passages = load_inputs()
    for q in questions:
        data = model_input(q, passages)
        assert set(data) == {'legal_context','situation','hypothesis'}
        assert len(data['legal_context']) == 22
        assert data['situation'] == q.situation
        assert all(set(p) == {'passage_id','text'} for p in data['legal_context'])


def test_question_loading_does_not_require_gold_or_auxiliary_csv(tmp_path):
    for name in ['queries.xml','snippets.xml']:
        shutil.copy(BENCHMARK/name, tmp_path/name)
    questions, _ = load_inputs(tmp_path)
    assert len(questions) == 20
    assert 'not advised' in questions[3].situation


def test_changed_question_rejected(tmp_path):
    shutil.copytree(BENCHMARK, tmp_path/'data')
    path = tmp_path/'data/queries.xml'
    path.write_text(path.read_text().replace('by email', 'by telephone', 1))
    with pytest.raises(ValueError, match='hash mismatch'):
        validate_benchmark(tmp_path/'data')


def test_plan_is_complete_unique_and_reproducible():
    a, b = build_plan(), build_plan()
    assert a == b
    assert a['task_count'] == 900
    assert len({j['run_id'] for j in a['jobs']}) == 900
    assert sum(j['condition'] == 'TEXT' for j in a['jobs']) == 300
    assert sum(j['condition'] != 'TEXT' for j in a['jobs']) == 600
    assert not a['api_execution_enabled']
    assert all('gold_label' not in j for j in a['jobs'])

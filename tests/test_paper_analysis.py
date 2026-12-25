from collections import Counter
import json

import pytest

from scripts.paper_analysis import paired_comparisons, pooled_f1, evaluated_resources, retry_sensitivity


def job(model, query, repetition, condition):
    return {'run_id': f'{model}__{condition}__{query}__r{repetition}', 'model_key': model,
            'model_id': 'vendor/model', 'query_id': query,
            'scenario_id': 'A' if query in ('Q1', 'Q2') else 'B',
            'repetition': repetition, 'condition': condition}


def test_macro_f1_retains_no_answer_as_false_negative():
    confusion = Counter({('Entailment','Entailment'): 1, ('Contradiction','Contradiction'): 1,
                         ('NotMentioned','NotMentioned'): 1, ('NotMentioned','Failure'): 1})
    assert pooled_f1(confusion) == pytest.approx(8/9)


def test_bootstrap_keeps_all_models_and_repetitions_in_scenario_clusters():
    def sample(repetitions):
        jobs = [job(m,q,r,c) for m in ('astra','gemini') for q in ('Q1','Q2','Q3')
                for r in repetitions for c in ('TEXT','DDL','NEOD')]
        records = {}
        for j in jobs:
            correct = (j['condition']=='TEXT') == (j['scenario_id']=='B')
            records[j['run_id']] = {'final_answer': {'label': 'Entailment' if correct else 'Contradiction'}}
        return jobs, records
    gold = {q:'Entailment' for q in ('Q1','Q2','Q3')}
    jobs, records = sample((1,2))
    original = paired_comparisons(jobs, records, gold, samples=100)
    jobs2, records2 = sample((1,2,3,4))
    duplicated = paired_comparisons(jobs2, records2, gold, samples=100)
    for a,b in zip(original,duplicated):
        assert a['scenario_clusters'] == b['scenario_clusters'] == 2
        assert a['difference'] == b['difference']
        assert a['percentile_95_interval'] == b['percentile_95_interval']
    assert original[0]['difference'] == pytest.approx(1/3)
    assert original[0]['percentile_95_interval'] == [-1,1]
    with pytest.raises(ValueError, match='paired task'):
        paired_comparisons([j for j in jobs if not (j['query_id']=='Q1' and j['condition']=='TEXT')], records, gold)


def test_canonical_no_answer_resources_count_once():
    metadata = {'id':'generation-one','usage':{'cost':.3,'prompt_tokens':10,'completion_tokens':100},'elapsed_seconds':2}
    no_answer = {'turns':[], 'failure':{'diagnostic':{'metadata':metadata}}}
    assert evaluated_resources([no_answer])['known_dollars'] == .3
    also_saved = {**no_answer, 'turns':[{'stage':'final','metadata':metadata}]}
    assert evaluated_resources([also_saved])['calls'] == 1
    assert evaluated_resources([also_saved])['known_dollars'] == .3


def test_retry_sensitivity_deduplicates_archives_and_keeps_denominators(tmp_path):
    jobs = [job('gemini',q,1,c) for q in ('Q1','Q2') for c in ('TEXT','DDL','NEOD')]
    records = {j['run_id']:{'final_answer':{'label':'Entailment' if j['query_id']=='Q1' else 'Contradiction'}} for j in jobs}
    a=tmp_path/'a';b=tmp_path/'b';a.mkdir();b.mkdir()
    targets = [j for j in jobs if j['condition']=='TEXT']
    for j in targets:
        archived = {'job':j,'failure':{'kind':'missing_text_content'}}
        (a/(j['run_id']+'.json')).write_text(json.dumps(archived))
        (b/(j['run_id']+'.json')).write_text(json.dumps(archived))
    report = retry_sensitivity(jobs,records,{'Q1':'Entailment','Q2':'Entailment'},[a,b])
    assert len(report['affected_tasks']) == 2
    text = next(r for r in report['scores'] if r['model']=='pooled' and r['condition']=='TEXT')
    assert text['total'] == 2
    assert text['canonical_correct'] == 1
    assert text['sensitivity_correct'] == 0
    assert text['affected_tasks'] == 2

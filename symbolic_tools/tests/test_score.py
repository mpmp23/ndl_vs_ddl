import pytest
from symbolic_tools.analysis.score import score_records


def jobs():return [{'run_id':str(i),'query_id':str(i),'model_key':'m','condition':'DDL'} for i in range(3)]

def test_missing_abstention_and_fallback_are_retained():
    js=jobs();gold={'0':'Entailment','1':'Contradiction','2':'NotMentioned'}
    records={'0':{'job':js[0],'final_answer':{'label':'Entailment'},'fallback':True,'tool_results':[]},
             '1':{'job':js[1],'final_answer':{'label':'Abstain'},'fallback':False,
                  'tool_results':[{'label':'Contradiction'}]}}
    r=score_records(js,records,gold)[0]
    assert r['total']==3 and r['present']==2
    assert r['final_accuracy']==1/3
    assert r['fallback_correct']==1 and r['tool_correct']==1
    assert r['tool_final_agree']==0
    assert sum(x['count'] for x in r['confusion'])==3
    assert r['macro_f1']==pytest.approx(1/3)


def test_rejects_foreign_runs_and_mismatched_jobs():
    js=jobs();gold={str(i):'Entailment' for i in range(3)}
    with pytest.raises(ValueError):score_records(js,{'foreign':{}},gold)
    with pytest.raises(ValueError):score_records(js,{'0':{'job':{}}},gold)


def test_all_missing_is_zero_not_dropped():
    r=score_records(jobs(),{},{str(i):'Entailment' for i in range(3)})[0]
    assert r['total']==3 and r['final_accuracy']==0 and r['macro_f1']==0

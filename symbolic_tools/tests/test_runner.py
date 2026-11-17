import json
from symbolic_tools.encodings.vocabulary import REGISTRIES
from symbolic_tools.runner import run_task
from symbolic_tools.client import Completion, ClientError
from symbolic_tools.benchmark_io import load_inputs

class FakeClient:
    def __init__(self,contents):self.contents=iter(contents);self.calls=0
    def complete(self,messages):
        self.calls+=1
        content=next(self.contents)
        if isinstance(content,Exception):raise content
        return Completion(content,{'role':'assistant','content':content},{'usage':{},'elapsed_seconds':0})

def job(condition):return {'query_id':'Q001','condition':condition,'run_id':'test'}
def answer():return json.dumps({'label':'Entailment','justification':'Acknowledgment deadline.','cited_sections':['8.2.1.a.i']})

def acknowledgment_request():
    def pred(name,*args):return {'op':'pred','name':name,'args':list(args)}
    return {'schema_version':REGISTRIES['DDL'].version,
            'entities':[{'id':n,'type':t} for n,t in [('s','Supplier'),('c','Consumer'),('q','Complaint'),('r','Event')]],
            'facts':[pred('Case','s','c','q'),pred('Received','s','c','q','r'),pred('Email','r')],
            'hypothesis':{'op':'O','arg':pred('AcknowledgeWithin','s','c','q','r',2)}}

def test_text_task(tmp_path):
    qs,ps=load_inputs();r=run_task(job('TEXT'),qs[0],ps,FakeClient([answer()]),output_path=tmp_path/'run.json')
    assert r['final_answer']['label']=='Entailment'
    assert r['trace'] is None

def test_error_repair_then_success(tmp_path):
    qs,ps=load_inputs()
    request=acknowledgment_request()
    client=FakeClient(['invalid',json.dumps(request),answer()])
    r=run_task(job('DDL'),qs[0],ps,client,output_path=tmp_path/'run.json')
    assert len(r['trace']['attempts'])==2
    assert r['trace']['termination']=='success'
    assert not r['fallback']
    assert client.calls==3
    assert json.loads((tmp_path/'run.json').read_text())['final_answer']==r['final_answer']

def test_exhaustion_and_source_fallback(tmp_path):
    qs,ps=load_inputs();r=run_task(job('DDL'),qs[0],ps,FakeClient(['bad']*3+[answer()]),output_path=tmp_path/'run.json')
    assert r['trace']['termination']=='budget_exhausted'
    assert r['fallback'] and r['final_answer']['label']=='Entailment'

def test_infrastructure_failure_is_saved(tmp_path):
    qs,ps=load_inputs();r=run_task(job('TEXT'),qs[0],ps,FakeClient([ClientError('transport_error')]),output_path=tmp_path/'run.json')
    assert r['failure']['kind']=='transport_error'
    assert r['final_answer'] is None

def test_no_overwrite(tmp_path):
    import pytest
    qs,ps=load_inputs();path=tmp_path/'run.json';path.write_text('existing')
    with pytest.raises(FileExistsError):run_task(job('TEXT'),qs[0],ps,FakeClient([]),output_path=path)


def test_final_stage_system_requests_answer_not_query(tmp_path):
    qs,ps=load_inputs()
    request=acknowledgment_request()
    r=run_task(job('DDL'),qs[0],ps,FakeClient([json.dumps(request),answer()]),output_path=tmp_path/'task.json')
    final_system=r['turns'][-1]['input_messages'][0]['content']
    assert 'Tool use is finished' in final_system
    assert 'Return one JSON request' not in final_system


def test_http_status_survives_runner_failure_record(tmp_path):
    qs,ps=load_inputs()
    r=run_task(job('TEXT'),qs[0],ps,FakeClient([ClientError('http_error',http_status=429,diagnostic={'retry_after':'60'})]),output_path=tmp_path/'task.json')
    assert r['failure']['http_status']==429
    assert r['failure']['diagnostic']['retry_after']=='60'

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import pytest
from symbolic_tools.launch import pending_jobs, dispatch
from symbolic_tools.release import require_release, snapshot
from symbolic_tools.benchmark_io import ROOT


def test_default_config_cannot_launch_paid_calls():
    config=json.loads((ROOT/'configs/study.json').read_text())
    config['api_execution_enabled']=False
    with pytest.raises(ValueError,match='disabled or not released'):
        require_release(config,{})


def test_resume_requires_finished_matching_bundle(tmp_path):
    job={'run_id':'one','model_key':'m'}
    assert pending_jobs([job],tmp_path,'hash')==[job]
    path=tmp_path/'one.json'
    path.write_text(json.dumps({'job':job,'bundle_sha256':'hash','finished':False}))
    with pytest.raises(ValueError,match='Incomplete'):pending_jobs([job],tmp_path,'hash')
    path.write_text(json.dumps({'job':job,'bundle_sha256':'hash','finished':True}))
    assert pending_jobs([job],tmp_path,'hash')==[]
    with pytest.raises(ValueError,match='mismatch'):pending_jobs([job],tmp_path,'new')
    path.write_text('{')
    with pytest.raises(ValueError,match='Corrupt'):pending_jobs([job],tmp_path,'hash')


def test_bounded_dispatch_runs_one_task_per_model():
    jobs=[{'run_id':str(i),'model_key':str(i%3)} for i in range(12)]
    active=set();lock=threading.Lock();peak=0
    def worker(job):
        nonlocal peak
        with lock:
            assert job['model_key'] not in active
            active.add(job['model_key']);peak=max(peak,len(active))
        time.sleep(.005)
        with lock:active.remove(job['model_key'])
        return job['run_id']
    results=dispatch(jobs,worker,max_workers=2,executor_factory=ThreadPoolExecutor)
    assert set(results)=={str(i) for i in range(12)}
    assert peak==2 and not active


def test_snapshot_covers_rules_queries_settings_and_tests():
    hashes=snapshot()['sha256']
    for path in ['encodings/law.py','encodings/vocabulary.py','query.py','runner.py',
                 'configs/study.json','benchmark/queries.xml','env/requirements.lock.txt',
                 'tests/test_launch.py']:
        assert path in hashes
    assert not any('runs/' in path or '.env'==path for path in hashes)


def test_interrupted_task_is_not_marked_finished(tmp_path):
    from symbolic_tools.runner import run_task
    from symbolic_tools.benchmark_io import load_inputs
    class Interrupted:
        def complete(self,messages):raise KeyboardInterrupt()
    qs,ps=load_inputs();path=tmp_path/'task.json'
    with pytest.raises(KeyboardInterrupt):
        run_task({'query_id':'Q001','condition':'TEXT','run_id':'one'},qs[0],ps,Interrupted(),output_path=path)
    assert json.loads(path.read_text())['finished'] is False


def test_first_infrastructure_failure_stops_new_dispatches():
    started=[]
    def worker(job):
        started.append(job['run_id'])
        return {'failure':{'kind':'http_error','http_status':429}}
    jobs=[{'run_id':str(i),'model_key':str(i)} for i in range(10)]
    with pytest.raises(RuntimeError,match='circuit open'):
        dispatch(jobs,worker,max_workers=1,executor_factory=ThreadPoolExecutor)
    assert started==['0']

"""Bounded process launcher. Release gates are mandatory before API execution."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import multiprocessing
import os
from dotenv import load_dotenv
from pathlib import Path
from .benchmark_io import ROOT, load_inputs
from .plan import build_plan
from .release import require_release, snapshot
from .client import OpenRouterClient
from .runner import run_task


def pending_jobs(jobs,directory,bundle_hash):
    """Never silently rerun incomplete/corrupt tasks, including billed partial turns."""
    pending=[]
    for job in jobs:
        path=directory/(job['run_id']+'.json')
        if not path.exists():pending.append(job);continue
        try:record=json.loads(path.read_text())
        except (OSError,ValueError):raise ValueError(f'Corrupt task requires inspection: {job["run_id"]}') from None
        if record.get('job')!=job or record.get('bundle_sha256')!=bundle_hash:
            raise ValueError('Resume job/bundle mismatch')
        if record.get('finished') is not True:
            raise ValueError(f'Incomplete task requires inspection: {job["run_id"]}')
    return pending


def dispatch(jobs,worker,*,max_workers=2,executor_factory=ProcessPoolExecutor):
    """At most max_workers total and one active job per model; submit incrementally."""
    if type(max_workers) is not int or max_workers<1:raise ValueError('positive workers required')
    queued=list(jobs);active={};models=set();completed=[]
    with executor_factory(max_workers=max_workers) as pool:
        while queued or active:
            for job in list(queued):
                if len(active)>=max_workers:break
                if job['model_key'] in models:continue
                queued.remove(job);models.add(job['model_key'])
                active[pool.submit(worker,job)]=job
            if not active:raise RuntimeError('No schedulable jobs')
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                job=active.pop(future);models.remove(job['model_key'])
                result=future.result()
                completed.append(result)
                if isinstance(result,dict) and result.get('failure'):
                    failure=result['failure']
                    raise RuntimeError('Infrastructure circuit open: '+str(failure.get('kind'))+
                                       ' HTTP '+str(failure.get('http_status'))+
                                       '; inspect '+job['run_id'])
    return completed


class PaidWorker:
    def __init__(self,config,directory,bundle_hash):
        self.config=config;self.directory=directory;self.bundle_hash=bundle_hash
    def __call__(self,job):
        # Spawn isolates Z3 global contexts and query state across processes.
        cfg=self.config['provider_settings'][job['model_key']]
        client=OpenRouterClient.from_environment(model=job['model_id'],provider=cfg['provider'],
            settings=cfg['generation'],timeout_seconds=cfg['timeout_seconds'],enabled=True)
        questions,passages=load_inputs();question=next(q for q in questions if q.query_id==job['query_id'])
        result=run_task(job,question,passages,client,output_path=self.directory/(job['run_id']+'.json'),
                        bundle_sha256=self.bundle_hash)
        return {'run_id':job['run_id'],'failure':result['failure']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--smoke',action='store_true',help='Q001, repetition 1, all configured models and conditions; separate pilot')
    parser.add_argument('--credential-file',type=Path,default=ROOT/'.env')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--run-name',default='main')
    parser.add_argument('--release-evidence',type=Path)
    args=parser.parse_args()
    config=json.loads((ROOT/'configs/study.json').read_text());plan=build_plan(config)
    if not args.execute:
        print(json.dumps({'tasks':len(plan['jobs']),'api_calls':0,'snapshot':snapshot()['bundle_sha256'],
                          'status':config['freeze_status']},indent=2));return
    if not args.release_evidence:parser.error('--release-evidence is required')
    bundle=require_release(config,json.loads(args.release_evidence.read_text()))
    if args.credential_file.exists():load_dotenv(args.credential_file,override=False)
    if not os.environ.get('OPENROUTER_API_KEY'):parser.error('OPENROUTER_API_KEY missing')
    if not args.run_name.isidentifier():parser.error('run-name must be an identifier')
    directory=ROOT/'runs'/args.run_name;directory.mkdir(parents=True,exist_ok=True)
    # Exclusive coordinator lock prevents two launchers creating duplicate paid jobs.
    lock=directory/'coordinator.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode());os.close(fd)
        planned=[j for j in plan['jobs'] if not args.smoke or (j['query_id']=='Q001' and j['repetition']==1)]
        plan_path=ROOT/'runs'/(args.run_name+'.plan.json')
        saved_plan={**plan,'jobs':planned,'task_count':len(planned),'pilot':args.smoke,'bundle_sha256':bundle}
        if plan_path.exists() and json.loads(plan_path.read_text())!=saved_plan:
            raise ValueError('Existing run inventory mismatch')
        if not plan_path.exists():plan_path.write_text(json.dumps(saved_plan,indent=2)+'\n')
        jobs=pending_jobs(planned,directory,bundle)
        from functools import partial
        executor=partial(ProcessPoolExecutor,mp_context=multiprocessing.get_context('spawn'))
        results=dispatch(jobs,PaidWorker(config,directory,bundle),max_workers=args.workers,executor_factory=executor) if jobs else []
        print(json.dumps({'completed_this_invocation':len(results),'total_planned':len(plan['jobs'])}))
    finally:lock.unlink()


if __name__=='__main__':main()

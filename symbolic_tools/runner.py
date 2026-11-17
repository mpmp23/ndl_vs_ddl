"""One-task runtime with injectable clients, durable turn logs, and no gold access."""
from dataclasses import asdict
import json
import time
import copy
import hashlib
import sys
import os
from .attempts import run_attempts, Submission, Stop, Outcome, Resources
from .engine import LegalTool
from .prompts import initial_messages, repair_message, final_message, parse_final_answer, ANSWER_FORMAT


def run_task(job, question, passages, client, *, output_path, max_attempts=3, bundle_sha256=None):
    """Persist every completed turn before executing it. Never silently overwrite.

    The caller owns provider release gates and process isolation. Infrastructure
    and final-format errors become recorded failures, not dropped observations.
    """
    if job['query_id'] != question.query_id:
        raise ValueError('job/question mismatch')
    condition=job['condition']
    tool=LegalTool(condition) if condition in {'DDL','NEOD'} else None
    messages=initial_messages(condition,question,passages,tool.registry if tool else None)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    handle=output_path.open('x',encoding='utf-8')
    record={'job':job,'turns':[],'tool_results':[], 'trace':None,'final_answer':None,
            'final_error':None,'failure':None,'fallback':False,
            'bundle_sha256':bundle_sha256,'finished':False}
    def save():
        handle.seek(0);json.dump(record,handle,ensure_ascii=False,indent=2);handle.truncate();handle.flush();os.fsync(handle.fileno())
    def complete(stage):
        completion=client.complete(messages)
        record['turns'].append({'stage':stage,'input_messages':copy.deepcopy(messages),
                                'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),
                                'assistant_message':completion.assistant_message,
                                'metadata':completion.metadata})
        messages.append(completion.assistant_message)
        save()
        return completion
    def resources(completion):
        usage=completion.metadata.get('usage') or {}
        return Resources(dollars=usage.get('cost'),input_tokens=usage.get('prompt_tokens',0),
                         output_tokens=usage.get('completion_tokens',0),
                         seconds=completion.metadata.get('elapsed_seconds',0))
    try:
        save()
        if tool:
            def propose(index,history):
                if history:
                    previous=history[-1].outcome
                    messages.append(repair_message(status=previous.status.value,path='request',
                        diagnostic=previous.diagnostic,completed_attempt=index-1))
                completion=complete(f'query_{index}')
                try:request=json.loads(completion.content)
                except (ValueError,TypeError):request=completion.content
                if isinstance(request,dict) and set(request)=={'stop','reason'} and request['stop'] is True and isinstance(request['reason'],str):
                    return Stop(request['reason'],resources(completion))
                return Submission(request,resources(completion))
            def execute(request):
                result=tool.execute(request)
                record['tool_results'].append(asdict(result));save()
                return Outcome(result.status,json.dumps(result.diagnostics),Resources(seconds=result.seconds))
            trace=run_attempts(propose,execute,max_attempts=max_attempts)
            record['trace']=asdict(trace)
            status=trace.status_at(max_attempts).value
            result=record['tool_results'][-1] if record['tool_results'] else {}
            record['fallback']=trace.first_success is None
            messages.append(final_message(status=status,label=status if trace.first_success else None,
                checks=result.get('checks',{}),hypothesis=result.get('hypothesis'),trace_id=job['run_id']))
            messages[0]={'role':'system','content':'Tool use is finished. Produce the final answer to the original natural-language question. Do not emit a tool request or stop object.\n'+ANSWER_FORMAT}
            completion=complete('final')
        else:
            completion=complete('final')
        try:record['final_answer']=parse_final_answer(completion.content,{p.passage_id for p in passages})
        except (ValueError,TypeError):record['final_error']='invalid_final_answer'
    except Exception as exc:
        # Error text may contain credentials/provider bodies; persist class only.
        record['failure']={'type':type(exc).__name__,'kind':getattr(exc,'kind','internal_error'),
                           'http_status':getattr(exc,'http_status',None),
                           'diagnostic':getattr(exc,'diagnostic',{})}
    finally:
        record['finished']=sys.exc_info()[0] is None
        save();handle.close()
    return record

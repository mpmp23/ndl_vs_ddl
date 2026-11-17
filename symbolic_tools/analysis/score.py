"""Score complete or partial task inventories without dropping missing runs."""
from collections import Counter
import csv
from ..benchmark_io import ROOT

LABELS=('Entailment','Contradiction','NotMentioned')


def score_records(jobs,records,gold):
    """Every planned task contributes once; missing/invalid results are failures.

    Records are keyed by run_id. Reject unknown or mismatched results to prevent
    accidental pooling of models, repetitions, or historical experiments.
    """
    index={job['run_id']:job for job in jobs}
    if len(index)!=len(jobs):raise ValueError('duplicate planned run ID')
    if set(records)-set(index):raise ValueError('unplanned records')
    groups={}
    for run_id,job in index.items():
        expected=gold[job['query_id']]
        if expected not in LABELS:raise ValueError('invalid gold')
        record=records.get(run_id)
        if record is not None and record.get('job')!=job:raise ValueError('record/job mismatch')
        condition=job['condition'];key=(job['model_key'],condition)
        group=groups.setdefault(key,{'total':0,'present':0,'correct':0,'valid_final':0,
                                    'fallback_correct':0,'tool_valid':0,'tool_correct':0,
                                    'tool_final_agree':0,'confusion':Counter()})
        group['total']+=1
        final=(record.get('final_answer') or {}).get('label') if record else None
        if record:group['present']+=1
        if final in LABELS:group['valid_final']+=1
        if final==expected:
            group['correct']+=1
            if record.get('fallback'):group['fallback_correct']+=1
        group['confusion'][(expected,final if final in LABELS else 'Failure')]+=1
        if record and condition!='TEXT':
            valid=[r for r in record.get('tool_results',[]) if r.get('label') in LABELS]
            if len(valid)>1:raise ValueError('trace continued after valid result')
            if valid:
                tool=valid[0]['label'];group['tool_valid']+=1
                group['tool_correct']+=tool==expected
                group['tool_final_agree']+=tool==final
    result=[]
    for (model,condition),g in sorted(groups.items()):
        confusion=g.pop('confusion');f1=[]
        for label in LABELS:
            tp=confusion[(label,label)]
            fp=sum(n for (actual,pred),n in confusion.items() if pred==label and actual!=label)
            fn=sum(n for (actual,pred),n in confusion.items() if actual==label and pred!=label)
            f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        result.append({'model':model,'condition':condition,**g,
                       'final_accuracy':g['correct']/g['total'],
                       'final_coverage':g['valid_final']/g['total'],
                       'macro_f1':sum(f1)/3,
                       'tool_accuracy':g['tool_correct']/g['total'] if condition!='TEXT' else None,
                       'confusion':[{'gold':a,'prediction':p,'count':n} for (a,p),n in sorted(confusion.items())]})
    return result

"""Draft full-corpus fixed-rule execution; no LLM or gold access.

Both bundles share the checker and open-world normative abstraction. This engine
is not release-frozen until interpretation and source-derived tests are complete.
"""
from dataclasses import dataclass
import hashlib
import json
import time
from z3 import (Bool, BoolSort, StringSort, IntSort, StringVal, IntVal, Function,
                Const, And, Or, Not, Implies, Exists, ForAll, Solver, unsat, unknown)
from .query import validate_query, QueryError
from .checker import FixedProgramChecker
from .encodings.vocabulary import REGISTRIES
from .encodings.law import instantiate


def _key(value):return json.dumps(value,sort_keys=True,separators=(',',':'))
def _atom(namespace,value):return Bool(namespace+'_'+hashlib.sha256(_key(value).encode()).hexdigest())


class ActionLogic:
    """Independent action-world FOL for proving sound modal weakening bridges.

    Factual scenario assertions never enter this action-world implication check.
    Failure/unknown to prove an implication does not license adding a bridge.
    """
    def __init__(self,entity_types):
        self.entity_types=entity_types
        self.functions={}
        self.types={t:Function('action_type_'+t,StringSort(),BoolSort()) for t in set(entity_types.values())|set(REGISTRIES['NEOD'].types)}
        self.clock=Function('action_working_day',StringSort(),IntSort())
        self.signature={s.name:s for s in REGISTRIES['NEOD'].actions}
        self.axioms=[self.types[t](StringVal(n)) for n,t in entity_types.items()]

    def compile(self,node,variables=None):
        variables=variables or {}
        op=node['op']
        if op=='pred':
            def term(value):
                if type(value) is int:return IntVal(value)
                return variables[value] if value.startswith('$') else StringVal(value)
            terms=[term(v) for v in node['args']];name=node['name']
            if name in {'WithinWorkingDays','BeforeWorkingDay'}:
                delta=self.clock(terms[0])-self.clock(terms[1])
                return And(delta>=0,delta<=terms[2] if name=='WithinWorkingDays' else delta<terms[2])
            if name not in self.functions:
                sig=self.signature[name]
                sorts=[IntSort() if t==('Integer',) else StringSort() for t in sig.arguments]
                self.functions[name]=Function('action_'+name,*sorts,BoolSort())
            return self.functions[name](*terms)
        if op in {'and','or'}:
            return (And if op=='and' else Or)(*[self.compile(a,variables) for a in node['args']])
        if op=='not':return Not(self.compile(node['arg'],variables))
        if op in {'exists','forall'}:
            bound=[Const(v['id'],StringSort()) for v in node['vars']]
            extended=dict(variables)|{v['id']:b for v,b in zip(node['vars'],bound)}
            guard=And(*[self.types[v['type']](b) for v,b in zip(node['vars'],bound)])
            body=self.compile(node['arg'],extended)
            return Exists(bound,And(guard,body)) if op=='exists' else ForAll(bound,Implies(guard,body))
        raise QueryError('unsupported','hypothesis','unsupported action-world operator')

    def implies(self,left,right,timeout_ms):
        solver=Solver();solver.set(timeout=timeout_ms)
        solver.add(*self.axioms,self.compile(left),Not(self.compile(right)))
        outcome=solver.check()
        return outcome==unsat,str(outcome),solver.reason_unknown() if str(outcome)=='unknown' else None


def _ddl_atom_implies(left,right):
    # This is a specified restricted action entailment relation, not a name heuristic.
    if _key(left)==_key(right):return True
    if left['op']!='pred' or right['op']!='pred':return False
    ln,rn=left['name'],right['name'];la,ra=left['args'],right['args']
    timed={'AcknowledgeWithin','AdviseProposedResolutionWithin','ImplementUrgentResolutionWithin',
           'SendWrittenConfirmationWithin','AdviseDelayReasonsBefore','AdviseCompletionTimeframeBefore',
           'AdviseExternalOptionsBefore','CompleteAllNecessaryWithin'}
    if ln==rn and ln in timed:return la[:-1]==ra[:-1] and la[-1]<=ra[-1]
    if (ln,rn)==('AdviseExternalOptionsBefore','AdviseExternalOptions'):return la[:3]==ra
    if (ln,rn)==('AdviseResolutionEverydayPracticable','AdviseResolutionEveryday'):return la[:3]==ra
    return False


def ddl_implies(left,right):
    """Classical Boolean entailment over compact actions and licensed bridges."""
    atoms={}
    def compile(node):
        op=node['op']
        if op=='pred':
            key=_key(node);atoms[key]=node
            return _atom('ddl_action',node)
        if op in {'and','or'}:return (And if op=='and' else Or)(*[compile(x) for x in node['args']])
        if op=='not':return Not(compile(node['arg']))
        raise QueryError('unsupported','hypothesis','DDL actions support predicates and Boolean operators')
    a,b=compile(left),compile(right)
    solver=Solver()
    for source in atoms.values():
        for target in atoms.values():
            if _ddl_atom_implies(source,target):
                solver.add(Implies(_atom('ddl_action',source),_atom('ddl_action',target)))
    solver.add(a,Not(b))
    return solver.check()==unsat


@dataclass(frozen=True)
class ToolResult:
    status: str
    label: str | None
    checks: dict
    hypothesis: dict | None
    diagnostics: dict
    solver_record: dict | None
    program_sections: tuple[str,...]
    seconds: float

    def feedback(self):
        # Do not expose rule bodies, SMT inputs, or reference-query material to LLM.
        return {'status':self.status,'label':self.label,'checks':self.checks,
                'hypothesis':self.hypothesis,'diagnostics':self.diagnostics}


class LegalTool:
    def __init__(self,representation,*,timeout_ms=2000,bridge_timeout_ms=250,max_norms=10000,max_bridge_checks=512):
        if representation not in REGISTRIES:raise ValueError('expected DDL or NEOD')
        if any(type(x) is not int or x<=0 for x in [timeout_ms,bridge_timeout_ms,max_norms,max_bridge_checks]):
            raise ValueError('timeouts and bounds must be positive integers')
        self.representation=representation;self.registry=REGISTRIES[representation]
        self.timeout_ms=timeout_ms;self.bridge_timeout_ms=bridge_timeout_ms;self.max_norms=max_norms;self.max_bridge_checks=max_bridge_checks

    def execute(self,request):
        started=time.perf_counter()
        if isinstance(request,str):
            try:request=json.loads(request)
            except json.JSONDecodeError as error:
                return ToolResult('invalid_request',None,{},None,
                    {'path':'$','message':f'JSON syntax error: {error.msg}',
                     'line':error.lineno,'column':error.colno,'offset':error.pos},
                     None,(),time.perf_counter()-started)
        try:
            q=validate_query(request,self.registry,max_entities=24)
        except QueryError as e:
            return ToolResult(e.status,None,{},None,{'path':e.path,'message':str(e)},None,(),time.perf_counter()-started)
        norms=instantiate(self.representation,q['entities'])
        if len(norms)>self.max_norms:
            return ToolResult('invalid_request',None,{},q['hypothesis'],
                              {'path':'entities','message':'grounding resource bound exceeded'},None,(),time.perf_counter()-started)
        rules=[];modalities={};queried=set()
        def modal(op,description,query=False):
            # F(A) is the same normative proposition as O(not A).
            while description['op']=='not' and op in {'O','F'}:

                op='F' if op=='O' else 'O';description=description['arg']
            key=_key([op,description]);modalities[key]=(op,description,_atom('norm',[op,description]))
            if query:queried.add(key)
            return modalities[key][2]
        def convert(node,query=False):
            op=node['op']
            if op=='pred':return _atom('fact',node)
            if op in {'and','or'}:return (And if op=='and' else Or)(*[convert(a,query) for a in node['args']])
            if op=='not':return Not(convert(node['arg'],query))
            if op in {'O','F','P'}:return modal(op,node['arg'],query)
            raise QueryError('unsupported','hypothesis','quantification requires a normative action scope')
        try:
            for norm in norms:rules.append(Implies(convert(norm.condition),modal(norm.operator,norm.action)))
            facts=[convert(f) for f in q['facts']]
            hypothesis=convert(q['hypothesis'],True)
        except QueryError as e:
            return ToolResult(e.status,None,{},q['hypothesis'],{'path':e.path,'message':str(e)},None,(),time.perf_counter()-started)
        # Inconsistent premises are terminal before expensive action matching.
        consistency_solver=Solver();consistency_solver.set(timeout=self.timeout_ms)
        consistency_solver.add(*rules,*facts)
        consistency=consistency_solver.check()
        if consistency in (unsat,unknown):
            reason=consistency_solver.reason_unknown() if consistency==unknown else None
            status=('solver_timeout' if reason and 'timeout' in reason.lower() else 'solver_unknown') if consistency==unknown else 'inconsistent'
            audit={'checks':{'consistency':str(consistency)},
                   'smt_inputs':{'consistency':consistency_solver.to_smt2()},'reason_unknown':reason}
            return ToolResult(status,None,audit['checks'],q['hypothesis'],{},audit,
                              tuple(sorted({n.section for n in norms})),time.perf_counter()-started)
        action_logic=ActionLogic({e['id']:e['type'] for e in q['entities']}) if self.representation=='NEOD' else None
        bridge_diagnostics=[]
        bridge_count=0
        for key in queried:
            qop,qaction,qexpr=modalities[key]
            for source_key,(op,description,expr) in list(modalities.items()):
                if source_key==key or op!=qop or op=='P':continue
                bridge_count+=1
                if bridge_count>self.max_bridge_checks:
                    return ToolResult('solver_timeout',None,{},q['hypothesis'],
                        {'stage':'action_subsumption','message':'fixed action comparison budget exceeded'},None,
                        tuple(sorted({n.section for n in norms})),time.perf_counter()-started)
                left,right=(qaction,description) if op=='F' else (description,qaction)
                if self.representation=='DDL':valid=ddl_implies(left,right)
                else:
                    valid,outcome,reason=action_logic.implies(left,right,self.bridge_timeout_ms)
                    if outcome=='unknown':bridge_diagnostics.append({'reason':reason})
                if valid:rules.append(Implies(expr,qexpr))
        # Unknown bridge proofs can affect classification; never silently report N.
        if bridge_diagnostics:
            return ToolResult('solver_timeout' if all('timeout' in str(x['reason']).lower() for x in bridge_diagnostics) else 'solver_unknown',None,{},q['hypothesis'],
                {'stage':'action_subsumption','unknown_checks':len(bridge_diagnostics),
                 'reasons':sorted({str(x['reason']) for x in bridge_diagnostics})},None,
                tuple(sorted({n.section for n in norms})),time.perf_counter()-started)
        result=FixedProgramChecker(tuple(rules),self.timeout_ms).check(facts,hypothesis)
        return ToolResult(result.status,result.label,result.checks,q['hypothesis'],{},result.to_dict(),
                          tuple(sorted({n.section for n in norms})),time.perf_counter()-started)

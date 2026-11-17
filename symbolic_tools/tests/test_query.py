from copy import deepcopy
import pytest
from symbolic_tools.query import QueryError, validate_query
from symbolic_tools.encodings.vocabulary import REGISTRIES


def pred(name, *args):
    return {'op': 'pred', 'name': name, 'args': list(args)}


def request():
    return {'schema_version':REGISTRIES['DDL'].version,
        'entities':[{'id':n,'type':t} for n,t in [('s','Supplier'),('c','Consumer'),('q','Complaint'),('r','Event')]],
        'facts':[pred('Received','s','c','q','r'),pred('Email','r')],
        'hypothesis':{'op':'O','arg':pred('AcknowledgeWithin','s','c','q','r',2)}}


def test_normalizes_without_inventing_premises_and_detaches():
    raw = request(); normalized = validate_query(raw, REGISTRIES['DDL'])
    assert normalized == raw
    raw['facts'][0]['args'][0] = 'changed'
    assert normalized['facts'][0]['args'][0] == 's'


@pytest.mark.parametrize('change,status',[
    (lambda r:r.update(rules=[]),'invalid_request'),
    (lambda r:r['facts'].append(r['hypothesis']),'invalid_request'),
    (lambda r:r['facts'][0].update(name='Invented'),'unknown_symbol'),
    (lambda r:r['facts'][0].update(args=['s']),'arity_error'),
    (lambda r:r['facts'][0]['args'].__setitem__(0,'c'),'type_error'),
    (lambda r:r['facts'][0]['args'].__setitem__(0,'missing'),'unbound_variable'),
    (lambda r:r['facts'][0]['args'].__setitem__(0,'$free'),'unbound_variable'),
    (lambda r:r['hypothesis']['arg']['args'].__setitem__(-1,True),'type_error'),
    (lambda r:r['hypothesis']['arg']['args'].__setitem__(-1,-1),'type_error'),
    (lambda r:r['entities'].append({'id':'s','type':'Supplier'}),'invalid_request'),
    (lambda r:r.update(hypothesis={'op':'implies','args':[]}),'invalid_request'),
])
def test_rejects_bad_request(change,status):
    raw=request(); change(raw)
    with pytest.raises(QueryError) as err:
        validate_query(raw, REGISTRIES['DDL'])
    assert err.value.status == status


def test_does_not_parse_natural_language():
    with pytest.raises(QueryError):
        validate_query('The consumer sent a complaint.', REGISTRIES['DDL'])


def test_scope_does_not_escape_quantifier():
    raw=request(); raw['schema_version']=REGISTRIES['NEOD'].version; raw['facts']=[]
    raw['hypothesis']={'op':'O','arg':{'op':'and','args':[
        {'op':'exists','vars':[{'id':'$e','type':'Event'}], 'arg':pred('Acknowledge','$e')},
        pred('Agent','$e','s')]}}
    with pytest.raises(QueryError) as err:
        validate_query(raw, REGISTRIES['NEOD'])
    assert err.value.status == 'unbound_variable'


def test_rejects_resource_exhaustion():
    raw=request()
    with pytest.raises(QueryError,match='resource limit'):
        validate_query(raw, REGISTRIES['DDL'],max_nodes=1)


def test_interface_contains_signatures_not_rules():
    for registry in REGISTRIES.values():
        assert set(registry.interface()) == {'schema_version','entity_types','fact_symbols','action_symbols','action_quantifiers'}

"""Strict, structural-only query validation. No natural-language interpretation.

Registries contain interface signatures, never rule bodies. Fixed programs own
registries. Requests cannot add symbols or legal axioms. This module deliberately
does not infer omitted entities, types, facts, roles, or temporal anchors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Symbol:
    name: str
    arguments: tuple[tuple[str, ...], ...]
    description: str
    minimum_integer: int | None = None


@dataclass(frozen=True)
class Registry:
    version: str
    types: frozenset[str]
    facts: tuple[Symbol, ...]
    actions: tuple[Symbol, ...]
    action_quantifiers: bool

    def __post_init__(self):
        for symbols in (self.facts, self.actions):
            if len({s.name for s in symbols}) != len(symbols):
                raise ValueError('duplicate registry symbol')
            for symbol in symbols:
                if any(not set(a) <= self.types | {'Integer'} for a in symbol.arguments):
                    raise ValueError('unknown registry argument type')

    def interface(self):
        """Model-visible signature allowlist; contains no rule implementations."""
        def export(symbol):
            return {'name': symbol.name, 'argument_types': symbol.arguments,
                    'description': symbol.description, 'minimum_integer': symbol.minimum_integer}
        return {'schema_version': self.version, 'entity_types': sorted(self.types),
                'fact_symbols': [export(s) for s in self.facts],
                'action_symbols': [export(s) for s in self.actions],
                'action_quantifiers': self.action_quantifiers}


class QueryError(ValueError):
    def __init__(self, status, path, message):
        self.status, self.path = status, path
        super().__init__(f'{path}: {message}')


def validate_query(request: Any, registry: Registry, *, max_nodes=512, max_entities=64):
    """Return a detached normalized JSON tree, or a classified execution error.

    facts: literals/conjunction/disjunction over declared factual predicates.
    hypothesis: factual formulas or O/P/F action formulas and Boolean combinations.
    Action quantification is supported only when the representation declares it.
    Variables use '$name'; entities use plain identifiers. Integer arguments must
    be JSON integers, never booleans. No implication or normative fact injection.
    """
    def fail(status, path, message):
        raise QueryError(status, path, message)

    def keys(obj, required, path):
        if not isinstance(obj, dict) or set(obj) != set(required):
            fail('invalid_request', path, f'expected exactly {sorted(required)}')

    keys(request, {'schema_version', 'entities', 'facts', 'hypothesis'}, '$')
    if request['schema_version'] != registry.version:
        fail('invalid_request', '$.schema_version', 'wrong query schema version')
    entities = request['entities']
    if not isinstance(entities, list) or len(entities) > max_entities:
        fail('invalid_request', '$.entities', 'expected bounded entity list')
    env = {}
    normalized = []
    for i, item in enumerate(entities):
        path = f'$.entities[{i}]'
        keys(item, {'id', 'type'}, path)
        name, typ = item['id'], item['type']
        if not isinstance(name, str) or not name.isidentifier() or name.startswith('$'):
            fail('invalid_request', path, 'entity id must be an identifier')
        if name in env:
            fail('invalid_request', path, 'duplicate entity id')
        if not isinstance(typ, str) or typ not in registry.types:
            fail('type_error', path, 'unknown entity type')
        env[name] = typ
        normalized.append({'id': name, 'type': typ})
    facts = {s.name:s for s in registry.facts}
    actions = {s.name:s for s in registry.actions}
    nodes = 0

    def visit(expr, mode, variables, path, depth=0):
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes or depth > 32:
            fail('invalid_request', path, 'expression resource limit exceeded')
        if not isinstance(expr, dict) or not isinstance(expr.get('op'), str):
            fail('invalid_request', path, 'expected expression with op')
        op = expr['op']
        if op == 'pred':
            keys(expr, {'op','name','args'}, path)
            symbol_table = actions if mode == 'action' else facts
            if not isinstance(expr['name'], str) or expr['name'] not in symbol_table:
                fail('unknown_symbol', path, f'unknown {mode} predicate')
            symbol = symbol_table[expr['name']]
            args = expr['args']
            if not isinstance(args, list) or len(args) != len(symbol.arguments):
                fail('arity_error', path, f'expected {len(symbol.arguments)} arguments')
            for j, (term, permitted) in enumerate(zip(args, symbol.arguments)):
                if type(term) is int:
                    typ = 'Integer'
                    if symbol.minimum_integer is not None and term < symbol.minimum_integer:
                        fail('type_error', f'{path}.args[{j}]', 'integer below permitted minimum')
                elif isinstance(term, str):
                    if term.startswith('$'):
                        if term not in variables:
                            fail('unbound_variable', f'{path}.args[{j}]', 'unbound variable')
                        typ = variables[term]
                    else:
                        if term not in env:
                            fail('unbound_variable', f'{path}.args[{j}]', 'undeclared entity')
                        typ = env[term]
                else:
                    fail('type_error', f'{path}.args[{j}]', 'term must be entity, variable, or integer')
                if typ not in permitted:
                    fail('type_error', f'{path}.args[{j}]', f'expected one of {permitted}')
            return {'op':'pred','name':symbol.name,'args':list(args)}
        if op in {'and','or'}:
            keys(expr, {'op','args'}, path)
            if not isinstance(expr['args'], list) or not expr['args']:
                fail('invalid_request', path, 'Boolean group must not be empty')
            return {'op':op, 'args':[visit(x, mode, variables, f'{path}.args[{i}]', depth+1)
                                    for i,x in enumerate(expr['args'])]}
        if op == 'not':
            keys(expr, {'op','arg'}, path)
            return {'op':op, 'arg':visit(expr['arg'], mode, variables, path+'.arg', depth+1)}
        if op in {'O','P','F'}:
            if mode != 'hypothesis':
                fail('invalid_request', path, 'normative operators are only allowed in the hypothesis')
            keys(expr, {'op','arg'}, path)
            return {'op':op, 'arg':visit(expr['arg'], 'action', {}, path+'.arg', depth+1)}
        if op in {'exists','forall'}:
            if mode != 'action' or not registry.action_quantifiers:
                fail('invalid_request', path, 'quantification is not supported here')
            keys(expr, {'op','vars','arg'}, path)
            declarations = expr['vars']
            if not isinstance(declarations,list) or not declarations:
                fail('invalid_request', path, 'expected bound variable declarations')
            nested = dict(variables)
            clean = []
            for dec in declarations:
                keys(dec, {'id','type'}, path+'.vars')
                name, typ = dec['id'], dec['type']
                if not isinstance(name,str) or not name.startswith('$') or not name[1:].isidentifier():
                    fail('invalid_request', path, 'bound variable must use $identifier')
                if name in nested:
                    fail('invalid_request', path, 'variable shadowing or duplicate binding')
                if not isinstance(typ,str) or typ not in registry.types:
                    fail('type_error', path, 'unknown quantified type')
                nested[name] = typ
                clean.append({'id':name,'type':typ})
            return {'op':op,'vars':clean,'arg':visit(expr['arg'],'action',nested,path+'.arg',depth+1)}
        fail('invalid_request', path, 'unsupported operator')

    if not isinstance(request['facts'], list):
        fail('invalid_request', '$.facts', 'expected facts list')
    return {'schema_version':registry.version, 'entities':normalized,
            'facts':[visit(f,'fact',{},f'$.facts[{i}]') for i,f in enumerate(request['facts'])],
            'hypothesis':visit(request['hypothesis'],'hypothesis',{},'$.hypothesis')}

"""Frozen benchmark loading; gold is never part of model-facing inputs."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / 'benchmark'


@dataclass(frozen=True)
class Question:
    query_id: str
    scenario_id: str
    situation: str
    hypothesis: str


@dataclass(frozen=True)
class Passage:
    passage_id: str
    text: str


def _unique(values, what):
    if len(values) != len(set(values)):
        raise ValueError(f'Duplicate {what}')


def load_inputs(directory: Path = BENCHMARK):
    """Load only natural-language sources/questions; never open gold here."""
    directory = Path(directory)
    questions = tuple(Question(
        q.get('queryId', '').strip(), q.get('scenarioId', '').strip(),
        (q.findtext('Situation') or '').strip(),
        (q.findtext('Hypothesis') or '').strip(),
    ) for q in ET.parse(directory / 'queries.xml').getroot().findall('Query'))
    passages = tuple(Passage(
        p.get('paragraphLabel', '').strip(),
        (p.findtext('RelevantText') or '').strip(),
    ) for p in ET.parse(directory / 'snippets.xml').getroot().findall('Paragraph'))
    if not questions or not passages:
        raise ValueError('Empty benchmark')
    if any(not all(asdict(x).values()) for x in (*questions, *passages)):
        raise ValueError('Missing benchmark fields')
    _unique([q.query_id for q in questions], 'query ID')
    _unique([p.passage_id for p in passages], 'passage ID')
    return questions, passages


def model_input(question: Question, passages: tuple[Passage, ...]):
    """Explicit allowlist: no relevant-section hints, gold, or encodings."""
    return {'legal_context': [asdict(p) for p in passages],
            'situation': question.situation, 'hypothesis': question.hypothesis}


def validate_benchmark(directory: Path = BENCHMARK):
    """Offline integrity check, including gold joins; return aggregate metadata."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    required = {'queries.xml', 'gold_labels.csv', 'snippets.xml'}
    if set(manifest['sha256']) != required:
        raise ValueError('Unexpected manifest file set')
    for name, expected in manifest['sha256'].items():
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Frozen benchmark hash mismatch: {name}')
    questions, passages = load_inputs(directory)
    with (directory / 'gold_labels.csv').open(newline='') as handle:
        gold = list(csv.DictReader(handle))
    _unique([g['query_id'] for g in gold], 'gold query ID')
    index = {g['query_id']: g for g in gold}
    if set(index) != {q.query_id for q in questions}:
        raise ValueError('Gold/question ID mismatch')
    if any(index[q.query_id]['scenario_id'] != q.scenario_id for q in questions):
        raise ValueError('Gold/scenario ID mismatch')
    counts = dict(Counter(g['gold_label'] for g in gold))
    if counts != manifest['expected_labels']:
        raise ValueError('Gold label distribution mismatch')
    expected_ids = {f'Q{i:03}' for i in range(1, 21)}
    if set(index) != expected_ids:
        raise ValueError('Only existing Q001–Q020 are allowed')
    report = {'questions': len(questions),
              'scenarios': len({q.scenario_id for q in questions}),
              'passages': len(passages), 'labels': counts}
    for name in ('questions', 'scenarios', 'passages'):
        if report[name] != manifest[f'expected_{name}']:
            raise ValueError(f'Unexpected {name} count')
    return report

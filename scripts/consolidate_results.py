"""Move the completed six-model dataset into symbolic_tools/results, offline.

A checksummed move journal permits resuming an interrupted consolidation. Raw
observations are renamed without editing their bytes. Historical summaries and
Gemini collection metadata remain under provenance.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from symbolic_tools.benchmark_io import ROOT

RESULTS = ROOT / 'results'
LAYOUT = 'six-model-results-v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def move_checked(source, target, checksum):
    source, target = Path(source), Path(target)
    if target.exists():
        if digest(target) != checksum:
            raise ValueError('Consolidation target differs: ' + str(target))
        if source.exists():
            raise ValueError('Both consolidation source and target exist: ' + str(source))
        return
    if not source.exists() or digest(source) != checksum:
        raise ValueError('Consolidation source differs or is missing: ' + str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)
    if digest(target) != checksum:
        raise ValueError('Consolidation changed bytes: ' + str(target))


def prepare_journal(root):
    gemini = root / 'gemini_completion'
    if (gemini / 'coordinator.lock').exists():
        raise ValueError('A Gemini coordinator lock exists; do not move active task files')
    original = json.loads((root / 'provenance/original_task_inventory.json').read_text())
    gemini_plan = json.loads((gemini / 'task_inventory.json').read_text())
    checksums = json.loads((root / 'record_checksums.json').read_text())
    new_checksums = json.loads((gemini / 'record_checksums.json').read_text())
    if len(checksums) != 900 or len(new_checksums) != 180 or set(checksums) & set(new_checksums):
        raise ValueError('Expected disjoint 900-task and 180-task checksum manifests')
    combined = {**checksums, **new_checksums}
    jobs = {j['run_id']: j for j in original['jobs']}
    if len(jobs) != 1080 or {n[:-5] for n in combined} != set(jobs):
        raise ValueError('Canonical inventory and observations do not match')
    bundles = {}
    for name, checksum in combined.items():
        path = (gemini / 'records' if name in new_checksums else root / 'records') / name
        if digest(path) != checksum:
            raise ValueError('Source observation checksum mismatch: ' + name)
        record = json.loads(path.read_text())
        if record.get('job') != jobs[name[:-5]] or record.get('finished') is not True:
            raise ValueError('Unfinished or mismatched observation: ' + name)
        failure = record.get('failure') or {}
        if failure and failure.get('kind') != 'output_token_limit_no_text':
            raise ValueError('Unresolved observation failure: ' + name)
        is_new = name in new_checksums and (name not in gemini_plan['historical_record_sha256'] or name[:-5] in gemini_plan['historical_failures_to_retry'])
        expected = gemini_plan['continuation_bundle_sha256'] if is_new else original['bundle_sha256']
        if record.get('bundle_sha256') != expected:
            raise ValueError('Observation bundle mismatch: ' + name)
        bundles[name[:-5]] = record['bundle_sha256']
    moves = []
    def add(source, target):
        if target.exists():
            raise ValueError('Archive destination already exists: ' + str(target))
        moves.append({'source':str(source.relative_to(root)), 'target':str(target.relative_to(root)), 'sha256':digest(source)})
    for name in ('task_inventory.json','record_checksums.json','summary.json','README.md'):
        add(root / name, root / 'provenance/five_model' / name)
    for path in sorted(gemini.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(gemini)
        if relative.parts[0] == 'records':
            target = root / relative
        elif relative.parts[0] == 'recovery_history':
            target = root / 'recovery_history/gemini_completion' / Path(*relative.parts[1:])
        else:
            target = root / 'provenance/gemini_completion' / relative
        add(path, target)
    plan = {**original, 'study_id':'fixed-symbolic-tools-six-model-completed',
            'layout_version':LAYOUT, 'collection_complete':True,
            'bundle_sha256_scope':'Legacy original V3 campaign hash; record_bundle_sha256 is authoritative for each observation.',
            'record_bundle_sha256':bundles,
            'provenance_note':'145 Gemini observations were retained; 35 were collected later through Vertex. Collection differences remain in original records and provenance.'}
    return {'layout_version':LAYOUT, 'status':'in_progress',
            'started_at_utc':datetime.now(timezone.utc).isoformat(),
            'moves':moves, 'record_checksums':combined, 'canonical_inventory':plan}


def consolidate(root=RESULTS):
    root = Path(root)
    journal_path = root / 'provenance/consolidation_manifest.json'
    if journal_path.exists():
        journal = json.loads(journal_path.read_text())
        if journal.get('layout_version') != LAYOUT:
            raise ValueError('Unknown consolidation layout')
    else:
        journal = prepare_journal(root)
        write_json(journal_path, journal)
    if journal['status'] == 'in_progress':
        for move in journal['moves']:
            move_checked(root / move['source'], root / move['target'], move['sha256'])
        journal['status'] = 'files_moved'
        write_json(journal_path, journal)
    if journal['status'] == 'files_moved':
        # Only publish the new inventory after all observed bytes are in place.
        write_json(root / 'task_inventory.json', journal['canonical_inventory'])
        write_json(root / 'record_checksums.json', journal['record_checksums'])
        old = root / 'gemini_completion'
        if old.exists():
            for path in sorted(old.rglob('*'), key=lambda p:len(p.parts), reverse=True):
                if path.is_dir():
                    path.rmdir()
            old.rmdir()
        journal['status'] = 'complete'
        journal['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(journal_path, journal)
    actual = {p.name:digest(p) for p in (root / 'records').glob('*.json')}
    if actual != journal['record_checksums']:
        raise ValueError('Post-consolidation observation checks failed')
    if json.loads((root / 'task_inventory.json').read_text()) != journal['canonical_inventory']:
        raise ValueError('Post-consolidation inventory differs')
    for move in journal['moves']:
        if digest(root / move['target']) != move['sha256']:
            raise ValueError('Archived consolidation artifact differs: ' + move['target'])
    previous_analysis = root / 'provenance/gemini_completion/paper_analysis/analysis.json'
    if previous_analysis.exists():
        previous = json.loads(previous_analysis.read_text())['provenance']
        target = root / 'provenance/source_paper.pdf'
        expected = previous['source_paper_sha256']
        if not target.exists():
            source = Path(previous['source_paper'])
            if digest(source) != expected:
                raise ValueError('Source manuscript checksum mismatch')
            shutil.copy2(source, target)
        if digest(target) != expected:
            raise ValueError('Archived source manuscript checksum mismatch')
        journal['source_paper'] = {'path':'provenance/source_paper.pdf','sha256':expected}
        write_json(journal_path, journal)
    print(json.dumps({'status':'complete','records_verified':len(actual),'results':str(root)},indent=2))


if __name__ == '__main__':
    consolidate()

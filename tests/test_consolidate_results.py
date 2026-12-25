import json

import pytest

from scripts.consolidate_results import consolidate, digest, move_checked, write_json, LAYOUT


def test_checked_move_preserves_bytes_and_can_resume(tmp_path):
    source=tmp_path/'source.json';target=tmp_path/'records/task.json'
    original=b'{"answer": "preserve these exact bytes"}\n'
    source.write_bytes(original);checksum=digest(source)
    move_checked(source,target,checksum)
    assert target.read_bytes()==original and not source.exists()
    move_checked(source,target,checksum)
    target.write_bytes(b'changed')
    with pytest.raises(ValueError,match='target differs'):
        move_checked(source,target,checksum)


def test_consolidation_resumes_partial_moves_and_published_inventory(tmp_path):
    (tmp_path/'provenance').mkdir();(tmp_path/'records').mkdir()
    a=tmp_path/'records/a.json';b=tmp_path/'incoming/b.json';b.parent.mkdir()
    a.write_text('{"a":1}');b.write_text('{"b":2}')
    checks={'a.json':digest(a),'b.json':digest(b)}
    journal={'layout_version':LAYOUT,'status':'in_progress',
             'record_checksums':checks,'canonical_inventory':{'layout_version':LAYOUT,'task_count':2},
             'moves':[{'source':'incoming/a.json','target':'records/a.json','sha256':checks['a.json']},
                      {'source':'incoming/b.json','target':'records/b.json','sha256':checks['b.json']}]}
    path=tmp_path/'provenance/consolidation_manifest.json'
    write_json(path,journal)
    consolidate(tmp_path)
    assert json.loads(path.read_text())['status']=='complete'
    assert json.loads((tmp_path/'record_checksums.json').read_text())==checks
    assert (tmp_path/'records/b.json').read_text()=='{"b":2}'
    consolidate(tmp_path)
    # Also support a crash after publishing the inventory but before finalizing.
    saved=json.loads(path.read_text());saved['status']='files_moved';write_json(path,saved)
    consolidate(tmp_path)
    assert json.loads(path.read_text())['status']=='complete'

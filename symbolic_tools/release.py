"""Content snapshots and explicit evidence gates for a reproducible paid run."""
import hashlib
import json
from pathlib import Path
from .benchmark_io import ROOT, validate_benchmark


def snapshot(root=ROOT):
    root=Path(root)
    paths=[]
    for sub in ('benchmark','configs','encodings','env','analysis'):
        paths.extend(p for p in (root/sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths.extend(root.glob('*.py'))
    paths.extend(p for p in (root/'tests').glob('*.py'))
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
    digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    return {'sha256':hashes,'bundle_sha256':digest}


def require_release(config,evidence,root=ROOT):
    validate_benchmark()
    if not config.get('api_execution_enabled') or config.get('freeze_status')!='released':
        raise ValueError('Study API execution is disabled or not released')
    if evidence.get('snapshot')!=snapshot(root):
        raise ValueError('Release snapshot does not match current artifacts')
    for name in config['required_release_gates']:
        gate=evidence.get('gates',{}).get(name,{})
        if gate.get('status')!='passed' or not gate.get('reviewer'):
            raise ValueError(f'Release evidence missing: {name}')
        relative=gate.get('evidence_path','')
        path=(Path(root)/relative).resolve()
        if not relative or not path.is_relative_to(Path(root).resolve()) or not path.is_file():
            raise ValueError(f'Invalid evidence path: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=gate.get('sha256'):
            raise ValueError(f'Evidence hash mismatch: {name}')
    providers=config.get('provider_settings',{})
    for key in config['models']:
        settings=providers.get(key,{})
        if not settings.get('provider') or not settings.get('generation',{}).get('max_tokens'):
            raise ValueError(f'Unfrozen provider/settings: {key}')
    return evidence['snapshot']['bundle_sha256']

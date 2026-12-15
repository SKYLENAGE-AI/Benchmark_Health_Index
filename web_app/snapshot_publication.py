"""Publish a complete, immutable BHI generation via one atomic pointer swap."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import re
from pathlib import Path
import tempfile

POINTER = 'published_latest.json'
INPUT = 'ranking_input.csv'
ARCHIVE_PREFIX = 'run-'
_REQUIRED = ('final_bhi_rankings.csv', 'benchmark_inclusion_report.csv',
             'anti_saturation_results.csv', 'capability_discrimination_final.csv',
             'impact_results.csv', 'run_metadata.json', 'vendor_report_evidence.json', 'score_provenance.json', INPUT)
_ID = re.compile(r'run-[A-Za-z0-9-]+\Z')


@contextmanager
def writer_lock(root: Path):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / '.publication.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def current(root: Path) -> Path | None:
    try:
        generation = json.loads((root / POINTER).read_text(encoding='utf-8'))['generation']
        if isinstance(generation, str) and _ID.fullmatch(generation):
            path = root / generation
            if (path / 'release_manifest.json').is_file():
                return path
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def publish(root: Path, stage: Path, generation: str) -> Path:
    if not _ID.fullmatch(generation) or stage.parent.resolve() != root.resolve() or not stage.name.startswith('.staging-'):
        raise ValueError('invalid snapshot generation path')
    target = root / generation
    if target.exists():
        raise FileExistsError(target)
    missing = [name for name in _REQUIRED if not (stage / name).is_file() or not (stage / name).stat().st_size]
    if missing:
        raise ValueError(f'incomplete release: {missing}')
    for name in ('run_metadata.json', 'vendor_report_evidence.json', 'score_provenance.json'):
        if not isinstance(json.loads((stage / name).read_text(encoding='utf-8')), dict):
            raise ValueError(f'invalid release JSON: {name}')
    artifacts = list(_REQUIRED)
    if (stage / 'recent_main.json').is_file():
        recent = json.loads((stage / 'recent_main.json').read_text(encoding='utf-8'))
        panel = stage / 'recent_score_panel.csv'
        if (not isinstance(recent, dict) or recent.get('snapshot') != generation or not recent.get('items')
                or not panel.is_file() or not panel.stat().st_size):
            raise ValueError('Invalid rolling main ranking payload')
        artifacts.extend(('recent_main.json', 'recent_score_panel.csv'))
    manifest = {'generation': generation, 'sha256': {name: hashlib.sha256((stage / name).read_bytes()).hexdigest()
                                                        for name in artifacts}}
    (stage / 'release_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    stage.rename(target)
    with tempfile.NamedTemporaryFile(dir=root, prefix='.pointer-', mode='w', encoding='utf-8', delete=False) as stream:
        json.dump({'generation': generation}, stream)
        pointer = Path(stream.name)
    pointer.replace(root / POINTER)
    return target

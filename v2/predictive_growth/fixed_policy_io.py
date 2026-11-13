"""B6l input accounting and outputs; contains no word-comparison oracle."""
import csv
import io
import json
from pathlib import Path

from .runtime import atomic, read, sha


LEVELS = tuple(range(24, 40, 2))
SOURCE_SHA = '9D65CA536B3AE7CDD32BB994DC9DB5B1241445510C5DE767CAF5A08EB059FFE4'
REVIEW_SHA = '382CDB11B7DA0617DCAAF8F386F2DCBBCB0F03F81B6F72520FE588DF944F5608'
STATES = ('outside-model-index', 'outside-model-mask', 'model-compatible-identical-word',
          'same-mask-content-mismatch', 'unresolved')


def small(path, expected):
    if path.stat().st_size > 16 << 20 or sha(path) != expected:
        raise ValueError('Input identity/size differs: '+str(path))
    return path.read_bytes()


def inputs(source, guard):
    manifest = small(source/'manifest.json', SOURCE_SHA)
    review = small(source.with_name(source.name+'_review.json'), REVIEW_SHA)
    verified = json.loads(review)
    if verified['status'] != 'verified':
        raise ValueError('B6j independent review is not verified')
    artifacts = json.loads(manifest)['artifacts']
    blobs = dict(parent_manifest=manifest, parent_review=review)
    for ell in LEVELS:
        for name in ('modules.csv', 'classes.json'):
            guard(); relative = f'band-{ell}/{name}'
            blobs[relative] = small(source/relative, artifacts[relative])
    guard()
    if sha(source/'shared.sqlite') != artifacts['shared.sqlite']:
        raise ValueError('B6j source dictionary identity differs')
    return blobs, artifacts['shared.sqlite']


def corpus(folder, levels=LEVELS, expected=(5900, 668)):
    classes, rows, counts = [], [], []
    for ell in levels:
        source_rows = []
        with (folder/f'band-{ell}/modules.csv').open(encoding='utf-8', newline='') as f:
            for raw in csv.DictReader(f):
                parts = json.loads(raw.pop('components'))
                row = {k: int(v) for k, v in raw.items()}
                row.update(ell=ell, components=parts)
                if row['module'] != len(source_rows) or row['stop_char'] <= row['start_char']:
                    raise ValueError('Input module domain differs')
                source_rows.append(row)
        members = set()
        for index, c in enumerate(read(folder/f'band-{ell}/classes.json')):
            if len(c['contents']) != 1 or c['contents'][0]['count'] != len(c['modules']):
                raise ValueError('Identified B6j flat-content class differs')
            key = f'b{ell}-c{index:04d}'
            if not c['modules'] or c['contents'][0]['representative_module'] not in c['modules']:
                raise ValueError('Input class has no valid representative')
            entry = dict(key=key, ell=ell, chars=c['chars'], masks=c['mask_roots'],
                         contents=c['contents'][0]['roots'], modules=c['modules'])
            for j in c['modules']:
                if j in members or not 0 <= j < len(source_rows):
                    raise ValueError('Input class membership differs')
                members.add(j); r = source_rows[j]; parts = r['components']
                if ([p['mask_root'] for p in parts] != entry['masks']
                        or [p['content_root'] for p in parts] != entry['contents']
                        or sum(2**p['level'] for p in parts) != c['chars']
                        or r['stop_char']-r['start_char'] != c['chars']):
                    raise ValueError('Input class forest/length differs')
                r['class_key'] = key
            classes.append(entry)
        if members != set(range(len(source_rows))):
            raise ValueError('Input class partition omitted modules')
        rows.extend(source_rows); counts.append(dict(ell=ell, modules=len(source_rows)))
    if expected is not None and (len(rows), len(classes)) != expected:
        raise ValueError('Identified B6j census counts differ')
    return classes, rows


def readout(classes, rows, answers, levels=LEVELS):
    if set(answers) != {c['key'] for c in classes}:
        raise ValueError('Result class partition differs')
    bands, output = [], []
    for ell in levels:
        group = [c for c in classes if c['ell'] == ell]
        members = [r for r in rows if r['ell'] == ell]
        states = {}
        for state in STATES:
            selected = [r for r in members if answers[r['class_key']]['state'] == state]
            states[state] = dict(classes=sum(answers[c['key']]['state'] == state for c in group),
                occurrences=len(selected), chars=sum(r['stop_char']-r['start_char'] for r in selected),
                observable_bits=sum(r['stop_bit']-r['start_bit'] for r in selected))
        if sum(s['occurrences'] for s in states.values()) != len(members):
            raise ValueError('Unknown or missing result state')
        bands.append(dict(ell=ell, states=states, classes=len(group), occurrences=len(members)))
    for r in rows:
        a = answers[r['class_key']]
        out = {k: v for k, v in r.items() if k != 'components'}
        out.update(a)
        for name in ('mask_difference', 'content_difference'):
            witness = a[name]
            out[name+'_global_char'] = (r['start_char']+witness['offset_char']
                if witness and witness['kind'] == 'symbol' else None)
        output.append(out)
    summary = dict(schema='b6l-readout-v1', outcome='descriptive-fixed-policy-compatibility-completed',
        classes=len(classes), occurrences=len(rows), bands=bands,
        coverage_unit='per-band structural characters / observable bits; never pooled across bands',
        scope='retrospective finite-model compatibility, not ancestry, inference or emergence')
    return summary, output


def csv_bytes(rows):
    out = io.StringIO(newline='')
    fields = sorted(rows[0]) if rows else []
    w = csv.DictWriter(out, fieldnames=fields, lineterminator='\n'); w.writeheader()
    for row in rows:
        w.writerow({k: json.dumps(v, sort_keys=True, separators=(',', ':'))
                    if isinstance(v, (dict, list)) or v is None else v for k, v in row.items()})
    return out.getvalue().encode('utf-8')


def committed(folder, identity, expected=None):
    path = folder/'checkpoint.json'
    if not path.exists():
        return None
    c = read(path)
    if c != dict(identity=identity, result_sha256=sha(folder/'result.json')):
        raise ValueError('Class checkpoint identity differs: '+str(folder))
    result = read(folder/'result.json')
    if expected is not None and result != expected:
        raise ValueError('Independent class replay differs: '+str(folder))
    return result


def save(folder, result, identity):
    atomic(folder/'result.json', result)
    atomic(folder/'checkpoint.json', dict(identity=identity, result_sha256=sha(folder/'result.json')))


def artifacts(run, names, guard):
    out = {}
    for name in sorted(names):
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe manifest path')
        guard(); out[name] = sha(run/name)
    return out

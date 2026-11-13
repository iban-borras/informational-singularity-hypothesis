"""Independent synthetic provenance verifier; standard library plus literal oracle."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

from v2.predictive_growth.ordered_provenance_cases import registry
from v2.predictive_growth.ordered_provenance_oracle import verify


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest().upper()


def checked_manifest(run):
    manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    actual = {p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file() and p != run/'manifest.json'}
    if actual != set(manifest['artifacts']):
        raise ValueError('Immutable inventory differs')
    for name, digest in manifest['artifacts'].items():
        path = (run/name).resolve()
        if run not in path.parents or sha(path) != digest:
            raise ValueError('Immutable artifact differs: '+name)
    return manifest


def verify_run(run, report=None):
    run = run.resolve()
    report = Path(report).resolve() if report else run.with_name(run.name+'_review.json')
    if report == run or run in report.parents:
        raise ValueError('Write the review outside the immutable run')
    manifest = checked_manifest(run)
    identity_path = run/'identity.json'
    identity = json.loads(identity_path.read_text(encoding='utf-8'))
    if manifest['identity'] != sha(identity_path) or identity['stage'] != 'synthetic-only':
        raise ValueError('Bank identity differs')
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    results, limited, summaries = [], [], []
    cases = registry()
    expected_cases = (json.dumps(cases, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if identity['cases_sha256'] != hashlib.sha256(expected_cases).hexdigest().upper():
        raise ValueError('Bank fixed case registry differs')
    for i, expected in enumerate(cases, 1):
        folder = run/expected['name']
        child = checked_manifest(folder)
        if child['identity'] != manifest['identity']:
            raise ValueError('Case identity differs from bank')
        case = json.loads((folder/'case.json').read_text(encoding='utf-8'))
        if case != expected:
            raise ValueError('Fixed synthetic specification differs')
        row = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        summaries.append(row)
        if row['status'] != 'computed':
            if row['status'] != 'prototype-capability-limited' or row['required']:
                raise ValueError('Required capability not established')
            limited.append(expected['name'])
            continue
        certificate = json.loads((folder/'certificate.json').read_text(encoding='utf-8'))
        result = verify(case, (folder/'provenance.json').read_bytes(), certificate)
        for key, actual in [('graph_nodes', result['graph_nodes']), ('provenance_nodes', result['views']),
                            ('input_chars', result['input_chars']), ('input_content_nodes', result['input_content_nodes']),
                            ('codec_bytes', result['codec_bytes']), ('certificate_rows', result['certificate_rows']),
                            ('output_chars', result['output_atoms'])]:
            if row[key] != actual:
                raise ValueError('Case capability accounting differs: '+key)
        if row['top_level_record_counts'] != dict(Counter(r['kind'] for r in certificate['atoms'])):
            raise ValueError('Case class accounting differs')
        results.append(dict(name=case['name'], **result))
        print(f'[independent ordered parents] {i}/{len(cases)} | {case["name"]}', flush=True)
    if (summary['cases'] != sorted(summaries, key=lambda r: r['name'])
            or summary['limited_cases'] != sorted(limited) or not summary['required_cases_completed']):
        raise ValueError('Bank capability accounting differs')
    with (run/'capability_matrix.csv').open(encoding='utf-8', newline='') as f:
        table = list(csv.DictReader(f))
    if len(table) != len(summaries) or any(
            {k: str(r.get(k, '')) if r.get(k) is not None else '' for k in t} != t
            for r, t in zip(sorted(summaries, key=lambda r: r['name']), table)):
        raise ValueError('Complete capability matrix differs')
    result = dict(status='verified', manifest_sha256=sha(run/'manifest.json'), cases=results,
                  limited_profile_cases=limited, required_capabilities_verified=True,
                  producer_identity_sha256=sha(identity_path), python=sys.version,
                  verifier_code_sha256={str(p.name): sha(p) for p in (
                      Path(__file__), Path(__file__).parent/'v2/predictive_growth/ordered_provenance_oracle.py',
                      Path(__file__).parent/'v2/predictive_growth/ordered_provenance_cases.py')},
                  snapshot_payload_reads=0, HSI_source_state_reads=0,
                  claim='Synthetic capability only; no complete-source genealogy claim')
    if report.exists():
        old = json.loads(report.read_text(encoding='utf-8'))
        if old != result:
            raise ValueError('Existing review differs; preserve it and use a new output')
    else:
        report.write_text(json.dumps(result, sort_keys=True, indent=2)+'\n', encoding='utf-8')
    print(f'Independent review: verified; {len(results)} cases; {len(limited)} limited profiles')
    print('Report:', report)
    print('STOP: no HSI stage starts automatically.')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Independent synthetic verification plan; add --execute.')
        return 0
    verify_run(args.run_dir, args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

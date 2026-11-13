"""Independent synthetic interval provenance verification; standard library only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from hsi_v2_ordered_provenance_verify import checked_manifest, sha
from v2.predictive_growth.interval_provenance_oracle import verify
from v2.predictive_growth.ordered_provenance_cases import registry
from v2.predictive_growth.ordered_provenance_oracle import verify as verify_eager


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k not in ('verification_seconds', 'elapsed_seconds')}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


def closure(rows):
    return sum(sum(p['count'] for p in r['parents'])+closure(r['parents']) for r in rows if r['kind'] == 'collapse')


def verify_run(run, report=None):
    run = Path(run).resolve()
    report = Path(report).resolve() if report else run.with_name(run.name+'_review.json')
    if report == run or run in report.parents:
        raise ValueError('Write the independent review outside the immutable run')
    start = time.perf_counter()
    manifest = checked_manifest(run)
    identity = json.loads((run/'identity.json').read_text(encoding='utf-8'))
    cases = registry()
    fixed = (json.dumps(cases, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    if (manifest['identity'] != sha(run/'identity.json') or identity['stage'] != 'synthetic-only'
            or identity['query_policy'] != 'eight-fixed-intervals-v1'
            or identity['cases_sha256'] != hashlib.sha256(fixed).hexdigest().upper()):
        raise ValueError('Independent bank identity or fixed policy differs')
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    results, rows, limited = [], [], []
    for i, case in enumerate(cases, 1):
        clock = time.perf_counter()
        folder = run/case['name']
        child = checked_manifest(folder)
        actual_case = json.loads((folder/'case.json').read_text(encoding='utf-8'))
        row = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        if child['identity'] != manifest['identity'] or actual_case != case or row['name'] != case['name'] or row['required'] != case['required']:
            raise ValueError('Independent case identity differs')
        rows.append(row)
        if row['status'] != 'computed':
            if row['status'] != 'prototype-capability-limited' or row['required']:
                raise ValueError('Required interval capability was not established')
            limited.append(case['name'])
            continue
        bundle = json.loads((folder/'queries.json').read_text(encoding='utf-8'))
        checked = verify(case, (folder/'provenance.json').read_bytes(), bundle)
        eager = verify_eager(case, (folder/'eager_provenance.json').read_bytes(), bundle['eager_reference'][0])
        if row['eager_codec_bytes'] != eager['codec_bytes'] or row['eager_provenance_nodes'] != eager['views']:
            raise ValueError('Independent eager reference cost accounting differs')
        for key in ('input_chars', 'graph_nodes', 'provenance_nodes', 'template_nodes', 'codec_bytes', 'queries', 'certificate_rows'):
            if checked[key] != row[key]:
                raise ValueError('Independent capability accounting differs: '+key)
        metrics = json.loads((folder/'query_metrics.json').read_text(encoding='utf-8'))
        if len(metrics) != len(bundle['queries']):
            raise ValueError('Incomplete query metric table')
        for metric, query in zip(metrics, bundle['queries']):
            cert = query['certificate']
            if (metric['label'] != query['label'] or metric['output_chars'] != cert['query_chars'][1]-cert['query_chars'][0]
                    or metric['certificate_rows'] != cert['emitted_rows']
                    or metric['collapse_parent_chars'] != closure(cert['atoms'])
                    or type(metric['template_fragments']) is not int or metric['template_fragments'] < 0):
                raise ValueError('Independent query/parent accounting differs')
        for key in ('construction_seconds', 'query_seconds', 'serialization_seconds', 'eager_construction_seconds',
                    'eager_query_seconds', 'eager_serialization_seconds', 'restart_seconds', 'elapsed_seconds'):
            if type(row[key]) not in (int, float) or not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError('Invalid measured cost')
        checked['verification_seconds'] = time.perf_counter()-clock
        results.append(checked)
        print(f'[independent templates / literal ancestry] {i}/{len(cases)} | {case["name"]} | '
              f'{checked["verification_seconds"]:.2f}s; eight queries', flush=True)
    if summary['cases'] != sorted(rows, key=lambda r: r['name']) or summary['limited_cases'] != sorted(limited) or not summary['required_cases_completed']:
        raise ValueError('Complete interval summary differs')
    with (run/'capability_matrix.csv').open(encoding='utf-8', newline='') as stream:
        matrix = list(csv.DictReader(stream))
    if len(matrix) != len(rows) or any({k: str(r.get(k, '')) if r.get(k) is not None else '' for k in m} != m
            for r, m in zip(sorted(rows, key=lambda r: r['name']), matrix)):
        raise ValueError('Complete interval cost matrix differs')
    result = dict(status='verified', cases=results, limited_profile_cases=sorted(limited),
        required_capabilities_verified=True, queries=sum(r['queries'] for r in results),
        manifest_sha256=sha(run/'manifest.json'), producer_identity_sha256=sha(run/'identity.json'),
        verifier_code_sha256={p.name: sha(p) for p in (Path(__file__),
            Path(__file__).parent/'hsi_v2_ordered_provenance_verify.py',
            *(Path(__file__).parent/'v2/predictive_growth'/n for n in (
                'interval_provenance_oracle.py', 'ordered_provenance_oracle.py', 'ordered_provenance_cases.py')))},
        elapsed_seconds=time.perf_counter()-start, python=sys.version,
        snapshot_payload_reads=0, HSI_source_state_reads=0,
        claim='Synthetic interval-demand capability only; no HSI-scale feasibility claim')
    if report.exists():
        old = json.loads(report.read_text(encoding='utf-8'))
        if stable(old) != stable(result):
            raise ValueError('Existing independent report differs; preserve it and use a new output')
        result = old  # Preserve the original run's measured verification time.
    else:
        report.write_text(json.dumps(result, sort_keys=True, indent=2)+'\n', encoding='utf-8')
    print(f'Independent review: verified; {len(results)} cases; {result["queries"]} queries; {len(limited)} limited profiles')
    print('Report:', report)
    print('STOP: no HSI stage starts automatically.')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if args.execute:
        verify_run(args.run_dir, args.report)
    else:
        print('Independent synthetic replay only; add --execute; report stays outside the run.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

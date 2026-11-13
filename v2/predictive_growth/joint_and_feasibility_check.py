"""B6et separate finite checker; no producer imports or historical inputs."""
from collections import Counter
from itertools import permutations


def _physical(case, assignment):
    return [case['contents'][assignment[x['origin']]] for x in case['occurrences']]


def _inventory(case, physical):
    return Counter((x['stratum'], word) for x, word in zip(case['occurrences'], physical))


def _aliases(case, physical):
    by_origin = {}
    for slot, word in zip(case['occurrences'], physical):
        previous = by_origin.setdefault(slot['origin'], word)
        if word != previous:
            return False
    return True


def check_case(case, result):
    original = tuple(case['original'])
    target = _inventory(case, _physical(case, original))
    feasible = []
    for assignment in sorted(set(permutations(original))):
        if any(label not in case['allowed'][i] for i, label in enumerate(assignment)):
            continue
        physical = _physical(case, assignment)
        if _inventory(case, physical) == target:
            assert _aliases(case, physical)
            feasible.append(assignment)
    assert original in feasible
    rows = []
    for assignment in feasible:
        values, zeros = [], []
        for output in case['outputs']:
            literal = str(output['constant']) + ''.join(
                case['contents'][assignment[origin]][1:-1][position]
                for origin, position in output['tokens'])
            values.append(int('0' not in literal))
            zeros.append(literal.count('0'))
        assert len(case['output_weights']) == len(values)
        rows.append(dict(assignment=list(assignment), outputs=values, zeros=zeros,
                         total=sum(case['output_weights'][i] * v for i, v in enumerate(values))))
    certificates = []
    for index, output in enumerate(case['outputs']):
        restricted = {}
        for origin in range(len(original)):
            demanded = [p for o, p in output['tokens'] if o == origin]
            restricted[str(origin)] = [label for label in case['allowed'][origin]
                if all(case['contents'][label][1:-1][p] == '1' for p in demanded)]
        activators = [row['assignment'] for row in rows if row['outputs'][index] == 1]
        constrained = [list(a) for a in feasible if output['constant'] == 1
            and all(a[o] in restricted[str(o)] for o in range(len(original)))]
        assert activators == constrained
        fixed = output['constant'] == 0
        for origin, position in output['tokens']:
            if {case['contents'][a[origin]][1:-1][position] for a in feasible} == {'0'}:
                fixed = True
        values = sorted({row['outputs'][index] for row in rows})
        certificates.append(dict(output=index,
            distinct_tokens=[list(t) for t in sorted(set(tuple(x) for x in output['tokens']))],
            allowed_for_activation=restricted, activating_assignments=activators,
            min_zeros=min(row['zeros'][index] for row in rows),
            max_zeros=max(row['zeros'][index] for row in rows), values=values,
            fixed_zero=fixed, status={ (0,):'fixed-zero', (1,):'fixed-one',
                                      (0,1):'mobile'}[tuple(values)]))
    expected = dict(assignments=rows, domain_size=len(feasible), certificates=certificates,
                    total_values=sorted({row['total'] for row in rows}))
    assert result == expected, case['name'] + ': producer/checker discrepancy'
    return dict(name=case['name'], domain_size=len(feasible),
                output_values=[x['values'] for x in certificates], total_values=expected['total_values'])


def verify(cases, results, predictions):
    assert len(cases) == len(results) == len(predictions) == 7
    summaries = [check_case(case, result) for case, result in zip(cases, results)]
    assert summaries == predictions
    # A physical swap preserves every declared stratum margin but splits aliases.
    case = cases[1]
    physical = _physical(case, case['original'])
    changed = physical[:]
    changed[1], changed[3] = changed[3], changed[1]
    assert _inventory(case, physical) == _inventory(case, changed)
    assert _aliases(case, physical) and not _aliases(case, changed)
    # Each separate valid swap leaves the target zero; their combination activates.
    rows = {tuple(r['assignment']): r['outputs'][0] for r in results[0]['assignments']}
    assert rows[(0,0,1,1)] == rows[(1,0,0,1)] == rows[(0,1,1,0)] == 0
    assert rows[(1,1,0,0)] == 1
    # Forced zero with no universally zero position, compensation, and aliased tokens.
    assert results[1]['certificates'][0]['fixed_zero'] is False
    assert results[3]['total_values'] == [1]
    assert results[4]['certificates'][0]['distinct_tokens'] == [[0,0]]
    return dict(status='passed', cases=7, assignments=sum(x['domain_size'] for x in summaries),
                summaries=summaries, alias_margin_counterexample='passed',
                cooperative_joint_activation='passed',
                independence='No producer imports; origin-label permutations and literal bit strings')


def main():
    import argparse
    import datetime
    import hashlib
    import json
    import time
    from pathlib import Path
    import psutil

    parser = argparse.ArgumentParser()
    parser.add_argument('--validation', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    root = Path(__file__).resolve().parents[3]
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest().upper()
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    cfg = read(args.validation)
    assert cfg['status'] == 'approved'
    cutoff = datetime.datetime.fromisoformat(cfg.get('main_cutoff', cfg['checkpoint']))
    process = psutil.Process()
    peak = 0

    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        assert peak < 4 << 30, 'RSS cap'
        assert datetime.datetime.now(datetime.timezone.utc) < cutoff, 'Main cutoff'
        assert sum(p.stat().st_size for p in args.run.parent.rglob('*') if p.is_file()) < 127 << 20

    guard()
    for entry in cfg['inputs']:
        path = root / entry['path']
        assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256']
    manifest = read(args.run / 'manifest.json')
    assert manifest['status'] == 'completed'
    assert manifest['inputs'] == cfg['inputs']
    assert manifest['validation_sha256'] == digest(args.validation)
    assert manifest['workers'] == 1
    assert manifest['rss_peak_bytes'] < 4 << 30
    assert manifest['stage_start'] == cfg['stage_start']
    assert set(manifest['artifacts']) == {
        *(f'case{i:02d}.json' for i in range(7)), 'results.json', 'summary.json', 'events.json'}
    assert {p.name for p in args.run.iterdir() if p.is_file()} == set(manifest['artifacts']) | {'manifest.json'}
    for name, entry in manifest['artifacts'].items():
        path = args.run / name
        assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256']
    cases = read(root / cfg['cases'])
    results = read(args.run / 'results.json')
    predictions = read(root / cfg['predictions'])
    for i, (case, result) in enumerate(zip(cases, results)):
        assert read(args.run / f'case{i:02d}.json') == dict(case=case, result=result)
    report = verify(cases, results, predictions)
    assert read(args.run / 'summary.json') == dict(status='completed', cases=7,
        semantic_assignments=report['assignments'], predictions_match=True,
        historical_runs=0, historical_H_realization_claim=False)
    guard()
    report.update(validation_sha256=digest(args.validation),
        producer_manifest_sha256=digest(args.run / 'manifest.json'),
        checker_sha256=digest(Path(__file__)), elapsed_seconds=time.monotonic()-started,
        rss_peak_bytes=peak, completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    raw = (json.dumps(report, indent=2, ensure_ascii=False) + '\n').encode()
    assert len(raw) < 1 << 20
    with args.output.open('xb') as file:
        file.write(raw)
    print(f'B6et checker passed | 7 cases | {report["assignments"]} assignments | '
          f'{report["elapsed_seconds"]:.3f}s | peak {peak / 2**20:.1f} MiB', flush=True)


if __name__ == '__main__':
    main()

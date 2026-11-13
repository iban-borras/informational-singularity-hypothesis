"""Derive B6n group metrics from the completed compact inventory outputs only."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path


MANIFEST_SHA = '3FE386F5C31BF64B75980C59CBCE3EE8510DB56F65DBE36995F23A4C73A3BEED'
OUTPUTS = {'dependency_gaps.json', 'events.jsonl', 'exception_classes.csv',
           'exception_occurrences.csv', 'summary.json', 'witness_groups.json'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest().upper()


def histogram(values):
    return dict(sorted(Counter(values).items()))


def derive(run):
    raw_manifest = (run / 'manifest.json').read_bytes()
    if sha(raw_manifest) != MANIFEST_SHA:
        raise ValueError('Completed inventory manifest identity differs')
    manifest = json.loads(raw_manifest)
    if manifest['status'] != 'completed' or set(manifest['output_hashes']) != OUTPUTS:
        raise ValueError('Completed inventory output domain differs')
    data, hashes = {}, {'manifest.json': sha(raw_manifest)}
    for name in sorted(OUTPUTS):
        data[name] = (run / name).read_bytes()
        hashes[name] = sha(data[name])
        if hashes[name] != manifest['output_hashes'][name]:
            raise ValueError('Inventory output hash differs: ' + name)
    rows = list(csv.DictReader(io.StringIO(data['exception_occurrences.csv'].decode(), newline='')))
    by_member = {r['member']: r for r in rows}
    if len(by_member) != len(rows):
        raise ValueError('Duplicate occurrence member')
    groups = json.loads(data['witness_groups.json'])['groups']
    class_members = defaultdict(list)
    for row in rows:
        class_members[row['class_key']].append(row['member'])
    class_partition = {tuple(sorted(members)) for members in class_members.values()}
    metrics, class_equivalence = {}, {}
    for kind in sorted({g['kind'] for g in groups}):
        selected = [g for g in groups if g['kind'] == kind]
        members = [m for g in selected for m in g['members']]
        complete = Counter(members) == Counter(by_member.keys())
        if not complete:
            raise ValueError('Group partition loses or duplicates members: ' + kind)
        metrics[kind] = dict(groups=len(selected), rows=len(members),
            multiplicity_histogram=histogram(len(g['members']) for g in selected),
            every_occurrence_exactly_once=complete)
        class_equivalence[kind] = {tuple(sorted(g['members'])) for g in selected} == class_partition
    points = [g for g in groups if g['kind'] == 'point']
    addresses = [g for g in groups if g['kind'] == 'component_address']
    point_addresses = [len({by_member[m]['component_address_group'] for m in g['members']}) for g in points]
    address_points = [len({by_member[m]['point_group'] for m in g['members']}) for g in addresses]
    proof_splits = []
    for key, members in sorted(class_members.items()):
        proof_ids = {by_member[m]['component_proof_group'] for m in members}
        if len(proof_ids) > 1:
            proof_splits.append(dict(class_key=key,
                proof_groups=[g for g in groups if g['id'] in proof_ids]))
    summary = json.loads(data['summary.json'])
    return dict(schema='b6n-derived-inventory-group-metrics-v1',
        input_run=str(run), input_hashes=hashes, script_sha256=sha(Path(__file__).read_bytes()),
        source_queries=0, sqlite_reads=0, original_input_reads=0,
        scope=summary['scope'], counts=summary['counts'], groups=metrics,
        partitions_equal_class_partition=class_equivalence,
        cross=dict(address_distinct_point_histogram=histogram(address_points),
            point_distinct_address_histogram=histogram(point_addresses),
            addresses_repeated_across_distinct_points=sum(v > 1 for v in address_points),
            points_with_multiple_addresses=sum(v > 1 for v in point_addresses),
            point_distinct_band_histogram=histogram(len({by_member[m]['ell'] for m in g['members']}) for g in points),
            point_members_always_distinct_bands=all(len({by_member[m]['ell'] for m in g['members']}) == len(g['members']) for g in points),
            point_members_always_distinct_classes=all(len({by_member[m]['class_key'] for m in g['members']}) == len(g['members']) for g in points)),
        proof_splits=proof_splits, gaps=json.loads(data['dependency_gaps.json']),
        inventory_runtime={k: manifest[k] for k in ('elapsed_seconds', 'peak_rss_bytes', 'workers', 'completed_utc')},
        inventory_input_file_count=len(manifest['input_hashes']),
        inventory_input_bytes=sum(manifest['input_sizes'].values()))


def main():
    results = Path(__file__).resolve().parents[2] / 'results/hsi_v2/minimal_predictive_state'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=results / 'inventory_20261026')
    parser.add_argument('--output', type=Path, default=results / 'readout_20261026/inventory_group_metrics.json')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise ValueError('Output exists; choose a new derived output path')
    result = derive(args.run.resolve(strict=True))
    raw = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    with output.open('xb') as stream:
        stream.write(raw)
    print('Verified six inventory outputs; wrote ' + str(output))
    print('SHA-256: ' + sha(raw))


if __name__ == '__main__':
    main()

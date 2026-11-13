"""Bounded synthetic block probe; no production inputs or snapshot access."""
import argparse
import hashlib
import json
from pathlib import Path

from v2.predictive_growth.block_probe import Blocks


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a new output directory; previous evidence is immutable')
    print('[synthetic] depths 1..8; structural DAG and projected-stage recurrence')
    structural, projected = Blocks(), Blocks()
    snapshots = structural.toy_snapshots()
    stages = projected.toy_stage_words()
    rows = []
    for depth, root in enumerate(snapshots, 1):
        stage = root
        for j, expected in enumerate(stages[depth]):
            observed = ''.join(c for c in structural.expand(stage) if c in '01')
            if observed != projected.expand(expected):
                raise AssertionError(f'Stage mismatch: {depth}/{j}')
            stage = structural.prune(stage)
        n = structural.nodes[root]
        rows.append(dict(depth=depth, bits=n.bits, ones=n.ones, chars=n.chars,
                         stages_compared=depth+1, projection_match=True))
    base = Path(__file__).resolve().parent
    sources = [Path(__file__).name, 'v2/predictive_growth/block_probe.py',
               'tests/test_growth_block_probe.py']
    report = dict(scope='synthetic-feasibility-only; no historical-source validation',
                  rows=rows, structural_nodes=len(structural.nodes),
                  projected_nodes=len(projected.nodes), hsi_payload_reads=0,
                  source_sha256={s: sha(base/s) for s in sources})
    args.output.mkdir(parents=True)
    result = args.output/'report.json'
    result.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    manifest = args.output/'manifest.json'
    manifest.write_text(json.dumps({'artifacts': {'report.json': sha(result)}},
                                   indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print(f'[completed] {sum(r["stages_compared"] for r in rows)} stage projections match')
    print(f'Interned nodes: structural={len(structural.nodes)}, projected={len(projected.nodes)}')
    print('Output:', args.output.resolve())
    print('Manifest SHA-256:', sha(manifest))


if __name__ == '__main__':
    main()

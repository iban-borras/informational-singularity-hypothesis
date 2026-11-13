"""Retrospective one-step whole-frame order ablation for historical B growth."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

from hsi_v2_b_growth_block_reference import checked_json, digest, save
from hsi_v2_b_historical_reconstruction import derive
from v2.growth_forecast.model import metrics
from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth.historical_rope import Rope, legacy_hybrid_pass


def snapshot_before_next_frame(rope, depth):
    graph, next_frame = frame_after_prefix(depth)
    root = rope.import_blocks(graph, next_frame)
    base = rope.sub(root, 1, rope.nodes[root].chars-2)
    return rope.sub(base, 0, rope.nodes[base].chars-1)


def frames_from_parent(rope, parent, depth):
    base = rope.cat(parent, rope.literals['0'])
    frame = rope.join((rope.literals['('], base, rope.literals[')'], rope.literals['1']))
    frames = []
    for _ in range(100):
        rope.guard()
        frames.append(frame)
        if depth <= 21:
            following, changed = rope.prune(frame)
        else:
            following, changed, _ = legacy_hybrid_pass(rope, frame)
        if not changed or rope.nodes[following].chars <= 1:
            return base, frames
        frame = following
    raise RuntimeError('Historical frame chain exceeded 100 passes')


def forecast_counts(rope, base, frames, order, start, k=256):
    root = rope.join([base]+[frames[i] for i in order])
    return root, rope.counts(root, start, rope.nodes[root].bits, k)


def predict(rope):
    roots = {20: snapshot_before_next_frame(rope, 20),
             21: snapshot_before_next_frame(rope, 21)}
    derive(rope, lambda depth, root: roots.__setitem__(depth, root))
    predictions = {}
    for depth in range(21, 25):
        base, frames = frames_from_parent(rope, roots[depth-1], depth)
        parent_bits = rope.nodes[roots[depth-1]].bits
        tail_start = 2*parent_bits+3
        indexed = list(range(len(frames)))
        ordered_root, ordered = forecast_counts(rope, base, frames, indexed, tail_start)
        actual = roots[depth]
        if (rope.nodes[ordered_root].bits != rope.nodes[actual].bits or
                rope.counts(ordered_root, tail_start, rope.nodes[ordered_root].bits, 4096) !=
                rope.counts(actual, tail_start, rope.nodes[actual].bits, 4096)):
            raise RuntimeError(f'B{depth}: ordered frame reconstruction differs from reference')
        rows = [dict(kind='ordered', seed=None, order=indexed, counts=ordered)]
        _, reversed_counts = forecast_counts(rope, base, frames, indexed[::-1], tail_start)
        rows.append(dict(kind='reversed', seed=None, order=indexed[::-1], counts=reversed_counts))
        for seed in range(1, 64):
            order = indexed.copy()
            random.Random(seed).shuffle(order)
            _, counts = forecast_counts(rope, base, frames, order, tail_start)
            rows.append(dict(kind='permuted', seed=seed, order=order, counts=counts))
        predictions[str(depth)] = dict(parent_bits=parent_bits, tail_start=tail_start,
                                       total_bits=rope.nodes[actual].bits,
                                       frames=[dict(chars=rope.nodes[f].chars,
                                                    bits=rope.nodes[f].bits,
                                                    ones=rope.nodes[f].ones) for f in frames],
                                       rows=rows)
        print(f'[B{depth}] {len(frames)} frames; ordered, reverse and 63 permutations', flush=True)
    return predictions


def evaluate(predictions, archive, manifest):
    outcomes = []
    for depth in range(21, 25):
        entry = predictions[str(depth)]
        key = f'B{depth}/result.json'
        path = (archive/key).resolve()
        if archive not in path.parents:
            raise ValueError('Archived result escapes fixed tree')
        target = checked_json(path, manifest['artifacts'][key])
        support = target['profiles']['T']
        if (support['start'] != entry['tail_start'] or
                support['stop'] != entry['total_bits'] or
                len(support['counts']) != 4096):
            raise ValueError(f'B{depth}: incompatible archived tail support')
        length = support['stop']-support['start']
        counts = [sum(support['counts'][i:i+16]) for i in range(0, 4096, 16)]
        widths = [length*(i+1)//256-length*i//256 for i in range(256)]
        observed = [c/w for c, w in zip(counts, widths)]
        for row in entry['rows']:
            predicted = [c/w for c, w in zip(row['counts'], widths)]
            score = metrics(observed, predicted, widths)
            outcomes.append(dict(depth=depth, kind=row['kind'], seed=row['seed'], **score))
        print(f'[score] B{depth}: compared with archived T profile', flush=True)
    return outcomes


def run(args):
    archive, output = args.archive_run.resolve(), args.run_dir.resolve()
    if output.exists() or archive == output or archive in output.parents or output in archive.parents:
        raise ValueError('Use a new, separate output directory')
    output.mkdir(parents=True)
    rope = Rope(max_seconds=120, rss_limit=2*1024**3)
    summary = dict(outcome='stopped', scope='retrospective exact-reference one-step frame-order diagnostic',
                   seeds=list(range(1, 64)), score_support='T', score_k=256,
                   snapshot_payload_reads=0, snapshot_payload_writes=0)
    try:
        print('[predict] Reconstructing and permuting complete frames', flush=True)
        predictions = predict(rope)
        save(output/'predictions_before_archive.json', predictions)
        manifest = checked_json(archive/'manifest.json', args.archive_manifest_sha256)
        scores = evaluate(predictions, archive, manifest)
        save(output/'scores.json', scores)
        reading = []
        for depth in range(21, 25):
            rows = [row for row in scores if row['depth'] == depth]
            errors = [row['error'] for row in rows if row['kind'] == 'permuted']
            reading.append(dict(depth=depth, frames=len(predictions[str(depth)]['frames']),
                                ordered_error=rows[0]['error'], reversed_error=rows[1]['error'],
                                permutation_min=min(errors), permutation_median=statistics.median(errors),
                                permutation_max=max(errors)))
        summary.update(outcome='retrospective-frame-order-scored', readout=reading,
                       archive_manifest_sha256=args.archive_manifest_sha256.upper())
    except Exception as error:
        summary['error'] = repr(error)
    summary.update(elapsed_seconds=time.monotonic()-rope.started, nodes=len(rope.nodes),
                   sampled_peak_rss_bytes=max(rope.peak_rss, rope.process.memory_info().rss))
    save(output/'summary.json', summary)
    repo = Path(__file__).resolve().parent
    code = (Path(__file__), repo/'v2/predictive_growth/historical_rope.py',
            repo/'hsi_v2_b_historical_reconstruction.py')
    save(output/'manifest.json', dict(artifacts={p.name: digest(p.read_bytes()) for p in output.iterdir()},
                                      code_sha256={str(p.relative_to(repo)): digest(p.read_bytes()) for p in code}))
    print('Outcome:', summary['outcome'])
    if 'error' in summary:
        print('STOP:', summary['error'])
    else:
        for item in summary['readout']:
            print(f'B{item["depth"]}: ordered E={item["ordered_error"]:.7f}; '
                  f'reverse={item["reversed_error"]:.7f}; '
                  f'permutation median={item["permutation_median"]:.7f}', flush=True)
    print('Manifest SHA-256:', digest((output/'manifest.json').read_bytes()))
    return 0 if summary['outcome'] == 'retrospective-frame-order-scored' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-run', type=Path, required=True)
    parser.add_argument('--archive-manifest-sha256', required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Explicit --execute required')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())

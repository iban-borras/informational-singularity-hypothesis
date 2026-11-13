"""Retrospective B20-to-B24 stage-density forecast on existing profiles."""
import argparse
import json
from pathlib import Path
import time

from hsi_v2_b_growth_block_reference import checked_json, digest, save
from v2.growth_forecast.model import metrics
from v2.predictive_growth.block_reference import validate_result
from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.stage_transport import from_counts, next_stages, region_densities


SCALES = (16, 64, 256, 1024, 4096)
BUDGETS = (16, 64, 128)


def supports(depth, total, parent, seed):
    result = dict(full=(0, total), P=(0, parent), C=(parent, 2*parent+3),
                  T=(2*parent+3, total), G=(parent, total))
    if depth > 20:
        result['accumulated'] = (seed, total)
    return result


def source_stages(rope, budget):
    graph, next_frame = frame_after_prefix(20)
    root = rope.import_blocks(graph, next_frame)
    base = rope.sub(root, 1, rope.nodes[root].chars-2)
    root = rope.sub(base, 0, rope.nodes[base].chars-1)
    profiles = []
    for j in range(21):
        node = rope.nodes[root]
        if node.bits < 1:
            raise ValueError(f'B20 stage {j} has no observable symbols')
        bins = min(budget, node.bits)
        profiles.append(from_counts(node.bits, rope.counts(root, 0, node.bits, bins)))
        if j < 20:
            root, _ = rope.prune(root)
        rope.guard()
    return tuple(profiles)


def predicted_profiles(rope):
    predictions = {}
    for budget in BUDGETS:
        previous = source_stages(rope, budget)
        seed = previous[0].length
        result = dict(seed_length=seed,
                      seed_stages=[dict(length=p.length, densities=p.densities) for p in previous],
                      horizons={})
        for depth in range(21, 25):
            current = next_stages(previous, budget)
            root, parent = current[0], previous[0]
            regions = supports(depth, root.length, parent.length, seed)
            result['horizons'][str(depth)] = dict(
                stages=[dict(length=p.length, densities=p.densities) for p in current],
                profiles={name: {str(k): region_densities(root, start, stop, k)
                                 for k in SCALES}
                          for name, (start, stop) in regions.items()},
                supports=regions)
            print(f'[forecast] budget {budget}, B{depth}: {root.length:,} predicted bits', flush=True)
            previous = current
        predictions[str(budget)] = result
    return predictions


def evaluate(predictions, archive, manifest):
    records = []
    for depth in range(21, 25):
        key = f'B{depth}/result.json'
        path = (archive/key).resolve()
        if archive not in path.parents:
            raise ValueError('Archived result escapes fixed tree')
        observed = checked_json(path, manifest['artifacts'][key])
        for budget in BUDGETS:
            horizon = predictions[str(budget)]['horizons'][str(depth)]
            for name, scale_profiles in horizon['profiles'].items():
                archived = observed['profiles'][name]
                length = archived['stop']-archived['start']
                for k in SCALES:
                    stride = 4096//k
                    counts = [sum(archived['counts'][i:i+stride]) for i in range(0, 4096, stride)]
                    widths = [length*(i+1)//k-length*i//k for i in range(k)]
                    y = [count/width for count, width in zip(counts, widths)]
                    scores = metrics(y, scale_profiles[str(k)], widths)
                    records.append(dict(depth=depth, budget=budget, support=name, k=k,
                                        predicted_length=horizon['stages'][0]['length'],
                                        observed_length=observed['spec']['observable'], **scores))
        print(f'[score] B{depth}: archived integer profiles compared', flush=True)
    return records


def run(args):
    archive, output = args.archive_run.resolve(), args.run_dir.resolve()
    if output.exists() or archive == output or archive in output.parents or output in archive.parents:
        raise ValueError('Use a new, separate output directory')
    output.mkdir(parents=True)
    rope = Rope(max_seconds=120, rss_limit=2*1024**3)
    summary = dict(outcome='stopped', scope='retrospective reduced stage transport',
                   initial_depth=20, budgets=BUDGETS, scales=SCALES,
                   no_intermediate_observed_refresh=True,
                   snapshot_payload_reads=0, snapshot_payload_writes=0)
    try:
        print('[source] Deriving B20 stage profiles without snapshot I/O', flush=True)
        predictions = predicted_profiles(rope)
        save(output/'predictions_before_archive.json', predictions)
        print('[archive] Reading fixed B21..24 result JSON files', flush=True)
        manifest = checked_json(archive/'manifest.json', args.archive_manifest_sha256)
        results = evaluate(predictions, archive, manifest)
        save(output/'scores.json', results)
        primary = [row for row in results if row['support'] == 'T' and row['k'] == 256]
        summary.update(outcome='retrospective-stage-transport-scored', primary_tail_256=primary,
                       archive_manifest_sha256=args.archive_manifest_sha256.upper())
    except Exception as error:
        summary['error'] = repr(error)
    summary.update(elapsed_seconds=time.monotonic()-rope.started, nodes=len(rope.nodes),
                   sampled_peak_rss_bytes=max(rope.peak_rss, rope.process.memory_info().rss))
    save(output/'summary.json', summary)
    repo = Path(__file__).resolve().parent
    code = (Path(__file__), repo/'v2/predictive_growth/stage_transport.py',
            repo/'v2/predictive_growth/historical_rope.py')
    save(output/'manifest.json', dict(artifacts={p.name: digest(p.read_bytes()) for p in output.iterdir()},
                                      code_sha256={str(p.relative_to(repo)): digest(p.read_bytes()) for p in code}))
    print('Outcome:', summary['outcome'])
    if 'error' in summary:
        print('STOP:', summary['error'])
    else:
        for row in summary['primary_tail_256']:
            print(f'B{row["depth"]} budget {row["budget"]}: '
                  f'E={row["error"]:.7f}, activity={row["activity"]:.7f}, '
                  f'informative={row["informative"]}', flush=True)
    print('Manifest SHA-256:', digest((output/'manifest.json').read_bytes()))
    return 0 if summary['outcome'] == 'retrospective-stage-transport-scored' else 2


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

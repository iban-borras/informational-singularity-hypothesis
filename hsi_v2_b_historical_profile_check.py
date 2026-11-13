"""Retrospective historical-model comparison with archived integer profiles only."""
import argparse
from pathlib import Path
import time

from hsi_v2_b_growth_block_reference import checked_json, save, digest, SCALES
from hsi_v2_b_historical_reconstruction import derive
from v2.predictive_growth.block_reference import comparison, validate_result
from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth.historical_rope import Rope


def supports(lengths, depth):
    total = lengths[depth]
    if depth == 19:
        return {'full': (0, total)}
    parent = lengths[depth-1]
    result = dict(full=(0, total), P=(0, parent), C=(parent, 2*parent+3),
                  T=(2*parent+3, total), G=(parent, total))
    if depth > 20:
        result['accumulated'] = (lengths[20], total)
    return result


def run(args):
    archive, output = args.archive_run.resolve(), args.run_dir.resolve()
    if archive == output or archive in output.parents or output in archive.parents or output.exists():
        raise ValueError('Use a new, separate output directory')
    output.mkdir(parents=True)
    rope, roots = Rope(), {}
    summary = dict(outcome='stopped', scope='retrospective historical-model compatibility, not current-semantics gate A',
                   snapshot_payload_reads=0, snapshot_payload_writes=0, production_bit_identity_claim=False,
                   fitted_observed_parameters=0, consumed_artifacts=[], comparisons=[])
    try:
        derive(rope, lambda depth, root: roots.__setitem__(depth, root))
        for depth in (19, 20, 21):
            graph, frame = frame_after_prefix(depth)
            imported = rope.import_blocks(graph, frame)
            roots[depth] = rope.sub(imported, 1, rope.nodes[imported].chars-3)
        lengths = {d: rope.nodes[root].bits for d, root in roots.items()}
        predictions = []
        for depth in range(19, 25):
            for name, (start, stop) in supports(lengths, depth).items():
                rope.guard()
                predictions.append(dict(depth=depth, support=name, start=start, stop=stop,
                                        counts=rope.counts(roots[depth], start, stop)))
            print(f'[derive profiles] B{depth}: complete; archive values not yet loaded', flush=True)
        save(output/'predicted_profiles_before_comparison.json', predictions)
        manifest = checked_json(archive/'manifest.json', args.archive_manifest_sha256)
        index = {(p['depth'], p['support']): p for p in predictions}
        for depth in range(19, 25):
            key = f'B{depth}/result.json'
            path = (archive/key).resolve()
            if archive not in path.parents:
                raise ValueError('Archived result escapes fixed tree')
            expected_hash = manifest['artifacts'][key]
            observed = checked_json(path, expected_hash)
            summary['consumed_artifacts'].append(dict(path=key, sha256=expected_hash))
            validate_result(observed, depth, supports(lengths, depth))
            for name in supports(lengths, depth):
                predicted = index[depth, name]['counts']
                actual = observed['profiles'][name]['counts']
                for k in SCALES:
                    summary['comparisons'].append(dict(depth=depth, support=name,
                                                       **comparison(predicted, actual, k)))
                if predicted != actual:
                    cell = next(i for i, (a, b) in enumerate(zip(predicted, actual)) if a != b)
                    raise ValueError(f'B{depth}/{name} cell {cell}: predicted {predicted[cell]}, archived {actual[cell]}')
            print(f'[archive] B{depth}: all integer cells MATCH', flush=True)
        summary['outcome'] = 'historical-archived-profiles-exact'
    except Exception as error:
        summary['error'] = repr(error)
    summary.update(elapsed_seconds=time.monotonic()-rope.started,
                   sampled_peak_rss_bytes=max(rope.peak_rss, rope.process.memory_info().rss),
                   nodes=len(rope.nodes), archive_manifest_sha256=args.archive_manifest_sha256.upper(),
                   finest_cells_compared=sum(r['cells'] for r in summary['comparisons'] if r['k'] == 4096),
                   mismatches=sum(r['mismatches'] for r in summary['comparisons']))
    save(output/'summary.json', summary)
    repo = Path(__file__).resolve().parent
    code = [Path(__file__).name, 'hsi_v2_b_historical_reconstruction.py',
            'hsi_v2_b_growth_block_reference.py', 'v2/predictive_growth/historical_rope.py',
            'v2/predictive_growth/historical_first_pass.py', 'v2/predictive_growth/historical_hybrid.py',
            'v2/predictive_growth/block_probe.py', 'v2/predictive_growth/block_reference.py']
    save(output/'manifest.json', dict(artifacts={p.name: digest(p.read_bytes()) for p in output.iterdir()},
                                      code_sha256={p: digest((repo/p).read_bytes()) for p in code}))
    print('Outcome:', summary['outcome'])
    print('Finest cells:', summary['finest_cells_compared'], '| mismatches:', summary['mismatches'])
    if 'error' in summary:
        print('STOP:', summary['error'])
    print('Manifest SHA-256:', digest((output/'manifest.json').read_bytes()))
    return 0 if summary['outcome'] == 'historical-archived-profiles-exact' else 2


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
